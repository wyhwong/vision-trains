"""Model exporter supporting ONNX, torch.export (.pt2), and dynamic INT8 quantization."""

import os
import warnings

import torch
from torch import nn

from vision_trains import constants as C
from vision_trains import registry
from vision_trains.core.model.facade import ModelFacade
from vision_trains.data_structures.configs.export import ExportConfig, ExportResult
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)


class ModelExporter:
    """Export trained or initialized classifiers and detectors to deployment-ready formats."""

    @staticmethod
    def export(export_config: ExportConfig) -> ExportResult:
        """Export a model according to ``export_config`` and return an ``ExportResult``."""

        out_dir = os.path.dirname(os.path.abspath(export_config.output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        is_detector = registry.is_detector_backbone(export_config.model.backbone)
        lightning_model = ModelFacade._build_model(  # pylint: disable=protected-access
            model_config=export_config.model,
            image_mean=export_config.image_mean,
            image_std=export_config.image_std,
        )
        lightning_model.eval()

        # Use CPU for quantized dynamic export regardless of requested device
        target_device = (
            torch.device("cpu")
            if export_config.export_format is C.ExportFormat.QUANTIZED_DYNAMIC
            else torch.device(export_config.device)
        )
        lightning_model = lightning_model.to(target_device)

        input_shape = [export_config.batch_size, 3, export_config.input_height, export_config.input_width]
        sample = torch.rand(*input_shape, device=target_device)

        if export_config.half and export_config.export_format is not C.ExportFormat.QUANTIZED_DYNAMIC:
            lightning_model = lightning_model.half()
            sample = sample.half()

        validated = False
        if export_config.export_format is C.ExportFormat.ONNX:
            validated = ModelExporter._export_onnx(
                model=lightning_model,
                sample=sample,
                export_config=export_config,
                is_detector=is_detector,
            )
        elif export_config.export_format is C.ExportFormat.TORCH_EXPORT:
            validated = ModelExporter._export_torch_export(
                model=lightning_model,
                sample=sample,
                export_config=export_config,
                is_detector=is_detector,
            )
        elif export_config.export_format is C.ExportFormat.QUANTIZED_DYNAMIC:
            validated = ModelExporter._export_quantized_dynamic(
                model=lightning_model,
                output_path=export_config.output_path,
                is_detector=is_detector,
            )
        else:
            raise ValueError(f"Unsupported export format: {export_config.export_format}")

        file_size = os.path.getsize(export_config.output_path)
        local_logger.info(
            "Exported %s (%s) to %s (%.2f KB, validated=%s)",
            export_config.model.backbone,
            export_config.export_format.value,
            export_config.output_path,
            file_size / 1024.0,
            validated,
        )
        return ExportResult(
            output_path=export_config.output_path,
            export_format=export_config.export_format,
            backbone=str(export_config.model.backbone),
            is_detector=is_detector,
            input_shape=input_shape,
            file_size_bytes=file_size,
            validated=validated,
        )

    @staticmethod
    def _prepare_dynamic_batch(
        sample: torch.Tensor,
        dynamic_batch: bool,
        is_detector: bool,
    ) -> tuple[torch.Tensor, tuple[dict[int, object]] | None]:
        """Prepare sample tensor and dynamic_shapes tuple for torch.export-based exporters.

        Uses batch size >= 2 when ``dynamic_batch`` is enabled to avoid PyTorch's 0/1
        dimension specialization when tracing with a single-item batch.
        """

        if is_detector or not dynamic_batch:
            return sample, None
        export_sample = sample if sample.shape[0] >= 2 else sample.expand(2, *sample.shape[1:]).clone()
        return export_sample, ({0: torch.export.Dim.DYNAMIC},)

    @staticmethod
    def _export_onnx(
        model: nn.Module,
        sample: torch.Tensor,
        export_config: ExportConfig,
        is_detector: bool,
    ) -> bool:
        """Export model to ONNX via the torch.export-based exporter and verify with onnx.checker."""

        export_sample, dynamic_shapes = ModelExporter._prepare_dynamic_batch(
            sample=sample,
            dynamic_batch=export_config.dynamic_batch,
            is_detector=is_detector,
        )

        with torch.no_grad():
            torch.onnx.export(
                model,
                (export_sample,),
                export_config.output_path,
                input_names=["input"],
                output_names=None if is_detector else ["output"],
                dynamic_shapes=dynamic_shapes,
                opset_version=export_config.opset_version,
                dynamo=True,
            )

        try:
            import onnx  # pylint: disable=import-outside-toplevel

            onnx_model = onnx.load(export_config.output_path)
            onnx.checker.check_model(onnx_model)
            return True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            local_logger.warning("ONNX graph validation skipped/warned: %s", exc)
            return False

    @staticmethod
    def _export_torch_export(
        model: nn.Module,
        sample: torch.Tensor,
        export_config: ExportConfig,
        is_detector: bool,
    ) -> bool:
        """Export model to a serialized torch.export ExportedProgram (.pt2)."""

        raw_module: nn.Module = getattr(model, "_detector" if is_detector else "_classifier", model)
        export_sample, dynamic_shapes = ModelExporter._prepare_dynamic_batch(
            sample=sample,
            dynamic_batch=export_config.dynamic_batch,
            is_detector=is_detector,
        )

        with torch.no_grad():
            exported = torch.export.export(
                raw_module,
                (export_sample,),
                dynamic_shapes=dynamic_shapes,
                strict=False,
            )
            torch.export.save(exported, export_config.output_path)

        # Quick round-trip load and inference verification
        loaded = torch.export.load(export_config.output_path)
        with torch.no_grad():
            loaded.module()(sample)
        return True

    @staticmethod
    def _export_quantized_dynamic(
        model: nn.Module,
        output_path: str,
        is_detector: bool,
    ) -> bool:
        """Apply CPU dynamic INT8 quantization to linear layers and save the quantized module."""

        if torch.backends.quantized.engine == "none":
            candidates = [e for e in torch.backends.quantized.supported_engines if e != "none"]
            if not candidates:
                raise RuntimeError("No quantized CPU backend engine is available in this PyTorch build.")
            torch.backends.quantized.engine = candidates[0]

        inner_module: nn.Module = getattr(model, "_detector" if is_detector else "_classifier", model)
        inner_module = inner_module.cpu().eval()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            quantized = torch.ao.quantization.quantize_dynamic(
                inner_module,
                {nn.Linear},
                dtype=torch.qint8,
            )
        torch.save(quantized, output_path)
        return os.path.isfile(output_path)
