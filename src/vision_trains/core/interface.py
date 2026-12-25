import os

from vision_trains import constants
from vision_trains.core.loading import DetectionDataloader, ImageDataloader
from vision_trains.core.model import ModelExporter, ModelFacade
from vision_trains.core.preprocessing import Preprocessor
from vision_trains.data_structures import (
    DataloaderConfig,
    EvaluationConfig,
    ExportConfig,
    ExportResult,
    InferenceConfig,
    ModelConfig,
    PreprocessingConfig,
    TrainingConfig,
)
from vision_trains.utils import file, logger

local_logger = logger.get_logger(__name__)


class ModelInterface:
    """High-level interface to handle classification and object detection training, evaluation, and deployment."""

    def __init__(
        self,
        preprocessing_config: PreprocessingConfig,
        task: constants.TaskType = constants.TaskType.CLASSIFICATION,
    ) -> None:
        """Initialize the model interface.

        Args:
            preprocessing_config (PreprocessingConfig): The preprocessing configuration.
            task (constants.TaskType): Task type (``classification`` or ``detection``).
        """

        self._task = task
        self._preprocessor = Preprocessor(preprocessing_config=preprocessing_config, task=task)
        self._model_facade = ModelFacade(
            denorm_fn=self._preprocessor.denormalize,
            image_mean=self._preprocessor.mean,
            image_std=self._preprocessor.std,
        )
        self._transforms = {
            constants.Phase.TRAINING: self._preprocessor.get_training_transforms(),
            constants.Phase.VALIDATION: self._preprocessor.get_validation_transforms(),
            constants.Phase.TESTING: self._preprocessor.get_validation_transforms(),
        }

    def _create_datamodule(self, dataloader_config: DataloaderConfig) -> ImageDataloader | DetectionDataloader:
        """Create the appropriate datamodule for the configured task."""

        if self._task is constants.TaskType.DETECTION:
            return DetectionDataloader(
                dataloader_config=dataloader_config,
                transforms=self._transforms,
            )

        return ImageDataloader(
            dataloader_config=dataloader_config,
            transforms=self._transforms,
        )

    def train(
        self,
        training_config: TrainingConfig,
        model_config: ModelConfig,
        dataloader_config: DataloaderConfig,
        output_dir: str,
    ) -> None:
        """Train the model."""

        if output_dir:
            file.check_and_create_dir(output_dir)

        datamodule = self._create_datamodule(dataloader_config=dataloader_config)
        datamodule.setup_for_training(
            trainset_dir=training_config.trainset_dir,
            valset_dir=training_config.valset_dir,
            test_dir=training_config.testset_dir,
        )

        self._model_facade.train(
            model_config=model_config,
            training_config=training_config,
            datamodule=datamodule,
            output_dir=output_dir,
            input_sample=self._preprocessor.get_example_array(),
        )

    def evaluate(
        self,
        evaluation_config: EvaluationConfig,
        dataloader_config: DataloaderConfig,
        output_dir: str,
    ) -> None:
        """Evaluate the model."""

        if output_dir:
            file.check_and_create_dir(output_dir)

        local_logger.info("Evaluation config: %s", evaluation_config)

        datamodule = self._create_datamodule(dataloader_config=dataloader_config)
        dataloader = datamodule.get_dataloader(
            dirpath=evaluation_config.evalset_dir,
            is_augmented=False,
        )
        ModelFacade.evaluate(
            evaluation_config=evaluation_config,
            dataloader=dataloader,
            output_dir=output_dir,
            image_mean=self._preprocessor.mean,
            image_std=self._preprocessor.std,
            denorm_fn=self._preprocessor.denormalize,
        )

    @staticmethod
    def compute_mean_and_std(dirpath: str) -> dict[str, list[float]]:
        """Compute the mean and standard deviation of a classification or detection dataset."""

        return Preprocessor.compute_mean_and_std(dirpath=dirpath)

    @staticmethod
    def get_output_mapping(dirpath: str) -> dict[str, int]:
        """Get the class-to-index output mapping for a classification or detection dataset."""

        if os.path.isfile(os.path.join(dirpath, "annotations.json")):
            return DetectionDataloader.get_output_mapping(dirpath=dirpath)

        return ImageDataloader.get_output_mapping(dirpath=dirpath)

    @staticmethod
    def deploy(inference_config: InferenceConfig, max_frames: int | None = None) -> None:
        """Deploy real-time inference in a native OpenCV window or streamed to a web browser.

        When ``inference_config.stream_to_browser`` is ``True`` (``--stream-to-browser``),
        launches a FastAPI MJPEG browser viewer at ``http://<host>:<port>/``. Otherwise,
        displays the live annotated video directly via OpenCV (starting FastAPI on a background
        thread only when ``inference_config.enable_query_endpoints`` is ``True``).
        Requires the optional ``inference`` dependency group.
        """

        from vision_trains.core.inference.server import (  # pylint: disable=import-outside-toplevel
            run_deploy_with_browser,
            run_deploy_with_viewer,
        )

        if inference_config.stream_to_browser:
            run_deploy_with_browser(inference_config=inference_config)
            return

        run_deploy_with_viewer(inference_config=inference_config, max_frames=max_frames)

    @staticmethod
    def deploy_headless(inference_config: InferenceConfig, max_frames: int | None = None) -> None:
        """Deploy real-time detection + classification in headless mode (no GUI window).

        When ``inference_config.enable_query_endpoints`` is ``True``, launches a headless
        JSON-only FastAPI server; otherwise streams tracked JSON detections to stdout.
        Requires the optional ``inference`` dependency group.
        """

        from vision_trains.core.inference.server import (  # pylint: disable=import-outside-toplevel
            run_headless_inference,
        )

        run_headless_inference(inference_config=inference_config, max_frames=max_frames)

    @staticmethod
    def export(export_config: ExportConfig) -> ExportResult:
        """Export a classifier or detector checkpoint/model to ONNX, torch.export (.pt2), or quantized INT8."""

        return ModelExporter.export(export_config=export_config)
