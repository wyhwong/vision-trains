# Model Export

Export any trained classifier, object detector, or custom-registered backbone to production artifacts via **`vision-trains export`** or **`ModelInterface.export()`**.

---

## Supported Export Formats

| Format (`--format`) | Artifact | Best For | Validation Performed |
| --- | --- | --- | --- |
| `onnx` (default) | `.onnx` | Cross-platform inference (ONNX Runtime, TensorRT, OpenVINO) | `onnx.checker.check_model` |
| `torch_export` | `.pt2` | Pure PyTorch deployment (`ExportedProgram`) without model source code | Round-trip `torch.export.load` + forward pass |
| `quantized_dynamic` | `.pt` | Lightweight CPU deployment with INT8 dynamically quantized `nn.Linear` layers | Artifact verification |

---

## Export via CLI

```bash
# Export from a pipeline YAML + trained checkpoint (reuses YAML resize & normalization stats)
vision-trains export -c pipeline.yml --checkpoint best.ckpt --format onnx -o model.onnx

# Export directly by backbone and class count to torch.export (.pt2)
vision-trains export -b mobilenet_v3_small -n 7 --checkpoint best.ckpt --format torch_export --height 128 --width 128 -o model.pt2

# Export a dynamically INT8-quantized CPU artifact
vision-trains export -b resnet18 -n 7 --checkpoint best.ckpt --format quantized_dynamic -o model_int8.pt
```

You can also export automatically at the end of training by setting `training.export_best_as_onnx: true` or `training.export_last_as_onnx: true` in your pipeline YAML.

---

## Programmatic Export

```python
from vision_trains import constants
from vision_trains.core import ModelInterface
from vision_trains.data_structures import ExportConfig, ModelConfig

result = ModelInterface.export(
    ExportConfig(
        model=ModelConfig(
            backbone="mobilenet_v3_small",
            num_classes=7,
            weights=None,
            checkpoint_path="best.ckpt",
        ),
        output_path="bedroom_cls.onnx",
        export_format=constants.ExportFormat.ONNX,
        input_height=128,
        input_width=128,
    )
)
print(result.output_path, result.file_size_bytes, result.validated)
```

For all CLI flags, see the [CLI Reference](../reference/cli.md#export-export-trained-models).
