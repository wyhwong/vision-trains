# Architecture & UML

`vision-trains` follows a modular layered layout under `vision_trains/`:

- **`constants/`** — `StrEnum` definitions (`TaskType`, `ModelBackbone`, `LossType`, `Criterion`, `ExportFormat`, `FilterType`) and training/inference constants.
- **`registry.py`** — Extensible plugin registry (`@register_backbone`, `@register_classifier`, `@register_detector`, `@register_filter`) for custom PyTorch models and OpenCV filters.
- **`data_structures/`** — Pure Pydantic v2 models (`base.py`, `metrics.py`, `inference.py`, `type_alias.py`) and split config modules under `data_structures/configs/`.
- **`preset/`** — Quick-start configuration factories for `classification`, `detection`, and `deployment`.
- **`routers/`** — Isolated FastAPI application factory (`app.py`) and modular `APIRouter` modules (`health.py`, `control.py`, `query.py`, `stream.py`), mounted on demand for `--stream-to-browser` and `--with-fastapi-endpoint`.
- **`core/`** — Modular training, evaluation, export, and real-time deployment components (`interface.py`, `preprocessing/`, `loading/`, `model/`, `inference/`).
- **`utils/`** — Logging (`logger.py`), YAML/filesystem helpers (`file.py`), and environment settings (`env.py`).

---

## 1. Package Dependency Overview

```mermaid
flowchart TD
    CLI["__main__.py (Click CLI)"] --> CORE["core/ (ModelInterface)"]
    CLI --> PRESET["preset/ (Starter Templates)"]
    CLI --> DS["data_structures/ (Pydantic v2)"]

    CORE --> MODEL["core/model/ (Lightning, Losses, Grad-CAM, Exporter)"]
    CORE --> LOAD["core/loading/ (Dataloaders & Datasets)"]
    CORE --> PREP["core/preprocessing/ (transforms.v2)"]
    CORE --> INF["core/inference/ (Pipeline, Tracker, Streams, Viewer)"]

    INF -. "on-demand HTTP" .-> ROUTERS["routers/ (FastAPI App & Routers)"]
    ROUTERS --> INF

    MODEL --> REG["registry.py (Backbone & Filter Plugins)"]
    INF --> REG
    DS --> REG

    MODEL --> CONST["constants/ & utils/"]
    LOAD --> CONST
    PREP --> CONST
    INF --> CONST
    DS --> CONST
    PRESET --> DS
```

---

## 2. Training, Evaluation & Export UML

```mermaid
classDiagram
    class ModelInterface {
        +train(training_config, model_config, dataloader_config, output_dir)
        +evaluate(evaluation_config, dataloader_config, output_dir)
        +export(export_config) ExportResult
        +compute_mean_and_std(dirpath)
        +get_output_mapping(dirpath)
    }

    class Preprocessor {
        +get_training_transforms()
        +get_validation_transforms()
        +get_inference_transforms()
        +denormalize(image)
    }

    class BaseVisionDataloader {
        <<abstract>>
        +setup_for_training(trainset_dir, valset_dir, test_dir)
        +train_dataloader()
        +val_dataloader()
        +test_dataloader()
        +get_dataloader(dirpath)
    }
    class ImageDataloader {
        +compute_class_weights()
    }
    class DetectionDataloader
    class CocoDetectionDataset

    class ModelFacade {
        +train(model_config, training_config, datamodule, output_dir)
        +evaluate(evaluation_config, dataloader, output_dir)
    }
    class BaseVisionLightningModule {
        <<abstract>>
        +training_setup(num_epochs, optimizer_config, scheduler_config)
        +configure_optimizers()
    }
    class ClassifierModel {
        +training_step()
        +validation_step()
        +test_step()
    }
    class DetectorModel {
        +training_step()
        +validation_step()
        +test_step()
    }
    class GradCAM {
        +generate(input_tensor, target_class)
    }
    class ModelExporter {
        +export(export_config) ExportResult
    }

    ModelInterface --> Preprocessor
    ModelInterface --> BaseVisionDataloader
    ModelInterface --> ModelFacade
    ModelInterface --> ModelExporter

    BaseVisionDataloader <|-- ImageDataloader
    BaseVisionDataloader <|-- DetectionDataloader
    DetectionDataloader ..> CocoDetectionDataset : builds

    ModelFacade --> BaseVisionLightningModule
    ModelFacade ..> ModelExporter : ONNX export
    BaseVisionLightningModule <|-- ClassifierModel
    BaseVisionLightningModule <|-- DetectorModel
    ClassifierModel ..> GradCAM : explainability
```

---

## 3. Real-Time Deployment & FastAPI Routers UML

```mermaid
classDiagram
    class ModelInterface {
        +deploy(inference_config, max_frames)
        +deploy_headless(inference_config, max_frames)
    }

    class InferenceRuntime {
        +start(run_background_worker)
        +stop()
        +step_headless(source_id)
        +step_all_sources()
        +build_query_response(...)
        +build_multi_source_query_response(...)
        +switch_source(new_source, source_id)
    }

    class InferencePipeline {
        +deployment_mode str
        +process_frame(frame_bgr, tracker) InferenceResult
        +update_settings(...)
        +get_settings()
    }

    class LightweightObjectTracker {
        +update(detections, now_monotonic, now_utc)
        +reset()
    }

    class VideoStreamReader {
        +start()
        +read() ndarray
        +switch_source(new_source)
        +stop()
    }

    class ImageDirectoryStreamReader {
        +start()
        +read() ndarray
        +stop()
    }

    class OpenCVViewer {
        <<module viewer.py>>
        +run_opencv_viewer(runtime, config)
        +compose_multi_source_grid(frames)
        +handle_viewer_key(key, runtime)
    }

    class FastAPIApp {
        <<module routers/app.py>>
        +create_inference_app(config, runtime)
        +health_router (/health)
        +control_router (/api/state, /settings, /source)
        +query_router (/api/v1/inference, /sources, /tracks)
        +stream_router (/, /video_feed)
    }

    ModelInterface ..> InferenceRuntime : launches
    ModelInterface ..> OpenCVViewer : default deploy
    ModelInterface ..> FastAPIApp : --stream-to-browser / --with-fastapi-endpoint
    InferenceRuntime --> InferencePipeline
    InferenceRuntime --> LightweightObjectTracker : per source
    InferenceRuntime --> VideoStreamReader
    InferenceRuntime --> ImageDirectoryStreamReader
    OpenCVViewer --> InferenceRuntime
    FastAPIApp --> InferenceRuntime
```

---

## 4. Configuration Schema & Plugin Registry UML

```mermaid
classDiagram
    class BaseDataModel {
        <<Pydantic BaseModel>>
    }
    class PipelineConfig {
        +task TaskType
        +enable_training bool
        +enable_evaluation bool
    }
    class InferenceConfig {
        +deployment_mode str
        +resolved_sources list
        +stream_to_browser bool
        +enable_query_endpoints bool
    }
    class ExportConfig {
        +export_format ExportFormat
        +output_path str
        +input_height int
        +input_width int
    }
    class ModelConfig {
        +backbone ModelBackbone | str
        +num_classes int
        +weights str | None
        +checkpoint_path str | None
    }
    class PreprocessingConfig
    class DataloaderConfig
    class TrainingConfig
    class EvaluationConfig

    class PluginRegistry {
        <<module registry.py>>
        +register_backbone(name, task)
        +register_classifier(name)
        +register_detector(name)
        +register_filter(name)
    }

    BaseDataModel <|-- PipelineConfig
    BaseDataModel <|-- InferenceConfig
    BaseDataModel <|-- ExportConfig
    BaseDataModel <|-- ModelConfig
    BaseDataModel <|-- PreprocessingConfig
    BaseDataModel <|-- DataloaderConfig
    BaseDataModel <|-- TrainingConfig
    BaseDataModel <|-- EvaluationConfig

    PipelineConfig *-- PreprocessingConfig
    PipelineConfig *-- DataloaderConfig
    PipelineConfig o-- ModelConfig
    PipelineConfig o-- TrainingConfig
    PipelineConfig o-- EvaluationConfig

    InferenceConfig o-- ModelConfig : detector / classifier
    InferenceConfig o-- PreprocessingConfig
    ExportConfig *-- ModelConfig

    ModelConfig ..> PluginRegistry : validates custom backbones
    InferenceConfig ..> PluginRegistry : validates custom filters
```

---

## Related References

- For all public Python classes, functions, presets, and FastAPI routers, see the [Python API Reference](python-api.md).
- For every YAML configuration parameter and validation rule, see the [Configuration Schema](configuration.md).
- For all CLI commands and options, see the [CLI Reference](cli.md).
