"""Model exporter supporting ONNX, TorchScript, and dynamic INT8 quantization."""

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
        elif export_config.export_format is C.ExportFormat.TORCHSCRIPT:
            validated = ModelExporter._export_torchscript(
                model=lightning_model,
                sample=sample,
                output_path=export_config.output_path,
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
    def _export_onnx(
        model: nn.Module,
        sample: torch.Tensor,
        export_config: ExportConfig,
        is_detector: bool,
    ) -> bool:
        """Export model to ONNX and verify the graph with onnx.checker when available."""

        dynamic_axes = None
        if not is_detector and export_config.dynamic_batch:
            dynamic_axes = {"input": {0: "batch_size"}, "output": {0: "batch_size"}}

        with torch.no_grad():
            torch.onnx.export(
                model,
                (sample,),
                export_config.output_path,
                input_names=["input"],
                output_names=None if is_detector else ["output"],
                dynamic_axes=dynamic_axes,
                opset_version=export_config.opset_version,
                dynamo=False,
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
    def _export_torchscript(
        model: nn.Module,
        sample: torch.Tensor,
        output_path: str,
        is_detector: bool,
    ) -> bool:
        """Export model to TorchScript (.pt) via tracing (classifiers) or scripting (detectors)."""

        with torch.no_grad():
            if is_detector:
                raw_detector = getattr(model, "_detector", model)
                scripted = torch.jit.script(raw_detector)
            else:
                raw_classifier = getattr(model, "_classifier", model)
                scripted = torch.jit.trace(raw_classifier, sample)
            scripted.save(output_path)

        # Quick round-trip load verification
        loaded = torch.jit.load(output_path, map_location=sample.device)
        loaded.eval()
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
