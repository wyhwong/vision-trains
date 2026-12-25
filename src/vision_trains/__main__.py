from typing import Any, Callable

import click

from vision_trains import constants
from vision_trains import preset as preset_lib
from vision_trains.core import ModelInterface
from vision_trains.data_structures import ExportConfig, InferenceConfig, ModelConfig, PipelineConfig
from vision_trains.utils.file import load_yml


def _run_pipeline(pipeline_config: PipelineConfig, output_dir: str) -> None:
    """Run the pipeline based on the configuration file."""

    model_interface = ModelInterface(
        preprocessing_config=pipeline_config.preprocessing,
        task=pipeline_config.task,
    )

    if pipeline_config.enable_training:
        model_interface.train(
            model_config=pipeline_config.model,  # type: ignore[arg-type]
            training_config=pipeline_config.training,  # type: ignore[arg-type]
            dataloader_config=pipeline_config.dataloader,
            output_dir=output_dir,
        )

    if pipeline_config.enable_evaluation:
        model_interface.evaluate(
            evaluation_config=pipeline_config.evaluation,  # type: ignore[arg-type]
            dataloader_config=pipeline_config.dataloader,
            output_dir=output_dir,
        )


def _load_deploy_config(
    config_path: str | None,
    preset_name: str | None,
    overrides: dict[str, Any],
    sources: tuple[str, ...],
    filters: tuple[str, ...],
) -> InferenceConfig:
    """Load an InferenceConfig from a YAML file or deployment preset and apply CLI overrides."""

    if config_path is None and preset_name is None:
        raise click.UsageError("Provide either --config-path (-c) or --preset.")
    if config_path is not None and preset_name is not None:
        raise click.UsageError("Provide only one of --config-path (-c) or --preset, not both.")

    content = load_yml(config_path) if config_path is not None else preset_lib.get_preset(preset_name or "")
    for key, val in overrides.items():
        if val is not None:
            content[key] = val
    if len(sources) == 1:
        content["source"] = sources[0]
        content.pop("sources", None)
    elif len(sources) > 1:
        content["sources"] = list(sources)
    if filters:
        content["active_filters"] = list(filters)

    return InferenceConfig(**content)


@click.group()
def cli() -> None:
    """CLI entrypoint for vision-trains."""


@cli.command("run")
@click.option("--config-path", "-c", required=True, type=str, help="Path to the configuration file.")
@click.option("--output-dir", "-o", required=True, type=str, help="Path to the output directory.")
def run(config_path: str, output_dir: str) -> None:
    """Run Classification or Detection Pipeline based on the configuration file.

    Example:
        >>> vision-trains run -c config.yml -o output
    """

    content = load_yml(config_path)
    pipeline_config = PipelineConfig(**content)
    _run_pipeline(pipeline_config=pipeline_config, output_dir=output_dir)


@cli.command("compute-mean-and-std")
@click.option("--dir-path", "-d", required=True, type=str, help="Path to the trainset directory.")
def compute_mean_and_std(dir_path: str) -> None:
    """Compute the mean and standard deviation of the dataset."""

    mean_and_std = ModelInterface.compute_mean_and_std(dirpath=dir_path)
    mean = mean_and_std["mean"]
    std = mean_and_std["std"]
    click.echo(f"Mean: {mean}")
    click.echo(f"Std: {std}")


@cli.command("get-output-mapping")
@click.option("--dir-path", "-d", required=True, type=str, help="Path to the dataset directory.")
def get_output_mapping(dir_path: str) -> None:
    """Get the output mapping for the dataset."""

    output_mapping = ModelInterface.get_output_mapping(dirpath=dir_path)
    click.echo(output_mapping)


@cli.command("profile")
@click.option("--config-path", "-c", required=True, type=str, help="Path to the configuration file.")
@click.option("--output-dir", "-o", required=True, type=str, help="Path to the output directory.")
@click.option("--interval", "-i", default=0.001, type=float, help="Interval for the profiler.")
@click.option("--show-all", "-s", is_flag=True, help="Show all the functions in the profiler.")
@click.option("--timeline", "-t", is_flag=True, help="Show the timeline in the profiler.")
def profile(config_path: str, output_dir: str, interval: float, show_all: bool, timeline: bool) -> None:
    """Profile Classification or Detection Pipeline based on the configuration file."""

    try:
        from pyinstrument import Profiler  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise ImportError("Please install the dev-group package `pyinstrument` to use the profiler.") from exc

    profiler = Profiler(interval=interval)
    profiler.start()

    content = load_yml(config_path)
    pipeline_config = PipelineConfig(**content)
    _run_pipeline(pipeline_config=pipeline_config, output_dir=output_dir)

    profiler.stop()
    profiler.write_html(f"{output_dir}/profile.html", show_all=show_all, timeline=timeline)
    click.echo(profiler.output_text(unicode=True, color=True))


@cli.command("export")
@click.option(
    "--config-path",
    "-c",
    default=None,
    type=str,
    help="Optional pipeline YAML file from which model and input dimensions are loaded.",
)
@click.option("--backbone", "-b", default=None, type=str, help="Backbone name (built-in or custom-registered).")
@click.option("--num-classes", "-n", default=None, type=int, help="Number of foreground classes.")
@click.option(
    "--checkpoint", "--checkpoint-path", "checkpoint_path", default=None, type=str, help="Path to .ckpt file."
)
@click.option("--weights", default=None, type=str, help="Optional pretrained weights tag (defaults to null/None).")
@click.option(
    "--format",
    "export_format",
    default=constants.ExportFormat.ONNX.value,
    type=click.Choice([fmt.value for fmt in constants.ExportFormat]),
    show_default=True,
    help="Target export format.",
)
@click.option(
    "--output-path", "-o", required=True, type=str, help="Destination artifact file path (.onnx / .pt2 / .pt)."
)
@click.option("--height", default=None, type=int, help="Input tensor height (defaults to config resize or 224).")
@click.option("--width", default=None, type=int, help="Input tensor width (defaults to config resize or 224).")
@click.option("--batch-size", default=1, type=int, show_default=True, help="Dummy export batch size.")
@click.option("--opset", "opset_version", default=18, type=int, show_default=True, help="ONNX opset version.")
@click.option(
    "--dynamic-batch/--no-dynamic-batch",
    default=True,
    show_default=True,
    help="Enable dynamic batch axis for ONNX classification exports.",
)
@click.option("--half", is_flag=True, default=False, help="Cast model & sample tensor to FP16 before export.")
@click.option("--device", "-d", default="cpu", type=str, show_default=True, help="Export device (cpu, cuda, mps).")
def export_model(
    config_path: str | None,
    backbone: str | None,
    num_classes: int | None,
    checkpoint_path: str | None,
    weights: str | None,
    export_format: str,
    output_path: str,
    height: int | None,
    width: int | None,
    batch_size: int,
    opset_version: int,
    dynamic_batch: bool,
    half: bool,
    device: str,
) -> None:
    """Export a classifier or detector checkpoint/model to ONNX, torch.export (.pt2), or quantized INT8.

    Examples:
        >>> vision-trains export -c pipeline.yml --checkpoint best.ckpt -o model.onnx
        >>> vision-trains export -b mobilenet_v3_small -n 5 --checkpoint best.ckpt --format torch_export -o model.pt2
        >>> vision-trains export -b resnet18 -n 10 --format quantized_dynamic -o model_int8.pt
    """

    image_mean: list[float] | None = None
    image_std: list[float] | None = None
    inferred_height = 224
    inferred_width = 224

    if config_path is not None:
        raw_cfg = load_yml(config_path)
        pipeline_cfg = PipelineConfig(**raw_cfg)
        resize_cfg = pipeline_cfg.preprocessing.resize_config
        inferred_height = resize_cfg.height
        inferred_width = resize_cfg.width
        image_mean = list(pipeline_cfg.preprocessing.mean)
        image_std = list(pipeline_cfg.preprocessing.std)

        base_model = pipeline_cfg.model
        if base_model is None and pipeline_cfg.evaluation is not None and pipeline_cfg.evaluation.models:
            base_model = pipeline_cfg.evaluation.models[0]

        if base_model is None and (backbone is None or num_classes is None):
            raise click.UsageError("Config file has no model section; specify --backbone and --num-classes.")

        model_dict = base_model.model_dump() if base_model is not None else {}
        if backbone is not None:
            model_dict["backbone"] = backbone
        if num_classes is not None:
            model_dict["num_classes"] = num_classes
        if checkpoint_path is not None:
            model_dict["checkpoint_path"] = checkpoint_path
        if weights is not None:
            model_dict["weights"] = weights
        elif base_model is None:
            model_dict["weights"] = None
        model_cfg = ModelConfig(**model_dict)
    else:
        if backbone is None or num_classes is None:
            raise click.UsageError("Provide either --config-path (-c) or both --backbone (-b) and --num-classes (-n).")
        model_cfg = ModelConfig(
            backbone=backbone,
            num_classes=num_classes,
            weights=weights,
            checkpoint_path=checkpoint_path,
        )

    export_cfg = ExportConfig(
        model=model_cfg,
        output_path=output_path,
        export_format=constants.ExportFormat(export_format),
        input_height=height or inferred_height,
        input_width=width or inferred_width,
        batch_size=batch_size,
        opset_version=opset_version,
        dynamic_batch=dynamic_batch,
        half=half,
        device=device,
        image_mean=image_mean,
        image_std=image_std,
    )
    result = ModelInterface.export(export_config=export_cfg)
    click.echo(
        f"Exported '{result.backbone}' as {result.export_format.value} -> {result.output_path} "
        f"({result.file_size_bytes} bytes, validated={result.validated})"
    )


def _common_deploy_options(func: Callable[..., Any]) -> Callable[..., Any]:
    """Attach shared CLI options to ``deploy`` and ``deploy-headless``."""

    options = [
        click.option("--config-path", "-c", default=None, type=str, help="Path to the deployment YAML config file."),
        click.option(
            "--preset",
            "preset_name",
            default=None,
            type=str,
            help="Use a built-in deployment preset instead of a YAML file (e.g. deploy_realtime_fast).",
        ),
        click.option(
            "--source",
            "-s",
            "sources",
            multiple=True,
            type=str,
            help="Override video source(s): camera index, stream URL, video file, or image folder (repeatable).",
        ),
        click.option("--loop-media", is_flag=True, default=False, help="Loop finite video files or image folders."),
        click.option("--host", default=None, type=str, help="Override FastAPI server host."),
        click.option("--port", "-p", default=None, type=int, help="Override FastAPI server port."),
        click.option(
            "--device", "-d", default=None, type=str, help="Override inference device (auto, cpu, cuda, mps)."
        ),
        click.option("--score-threshold", default=None, type=float, help="Override detection confidence threshold."),
        click.option(
            "--filter",
            "-f",
            "filters",
            multiple=True,
            type=str,
            help="Initial frame filter(s) to enable (repeatable, e.g. -f grayscale).",
        ),
        click.option(
            "--with-fastapi-endpoint",
            is_flag=True,
            default=False,
            help="Enable optional FastAPI JSON endpoints (/api/v1/inference).",
        ),
        click.option(
            "--max-frames",
            default=None,
            type=int,
            help="Optional maximum number of frames to process before exiting.",
        ),
    ]
    for opt in reversed(options):
        func = opt(func)
    return func


@cli.command("deploy")
@_common_deploy_options
@click.option(
    "--stream-to-browser",
    is_flag=True,
    default=False,
    help="Stream live annotated video to a web browser (MJPEG at http://<host>:<port>/) instead of an OpenCV window.",
)
def deploy(
    config_path: str | None,
    preset_name: str | None,
    sources: tuple[str, ...],
    loop_media: bool,
    host: str | None,
    port: int | None,
    device: str | None,
    score_threshold: float | None,
    filters: tuple[str, ...],
    with_fastapi_endpoint: bool,
    max_frames: int | None,
    stream_to_browser: bool,
) -> None:
    """Deploy real-time single-stage or two-stage inference with an OpenCV window or browser stream.

    By default opens a lightweight native OpenCV window. Pass ``--stream-to-browser`` to stream
    the live annotated video (MJPEG + interactive filter controls) to a web browser instead.
    Pass ``--source`` multiple times for a tiled multi-source view.

    Examples:
        >>> vision-trains deploy -c inference.yml --source 0
        >>> vision-trains deploy -c inference.yml --source 0 --stream-to-browser --port 8000
        >>> vision-trains deploy --preset deploy_detector_only -s cam0.mp4 -s cam1.mp4
    """

    overrides: dict[str, Any] = {
        "loop_media": True if loop_media else None,
        "host": host,
        "port": port,
        "device": device,
        "score_threshold": score_threshold,
        "headless": False,
        "stream_to_browser": True if stream_to_browser else None,
        "enable_query_endpoints": True if with_fastapi_endpoint else None,
    }
    inference_config = _load_deploy_config(config_path, preset_name, overrides, sources, filters)
    ModelInterface.deploy(inference_config=inference_config, max_frames=max_frames)


@cli.command("deploy-headless")
@_common_deploy_options
def deploy_headless(
    config_path: str | None,
    preset_name: str | None,
    sources: tuple[str, ...],
    loop_media: bool,
    host: str | None,
    port: int | None,
    device: str | None,
    score_threshold: float | None,
    filters: tuple[str, ...],
    with_fastapi_endpoint: bool,
    max_frames: int | None,
) -> None:
    """Deploy real-time single-stage or two-stage inference headlessly (no OpenCV GUI window).

    With ``--with-fastapi-endpoint``, serves JSON-only query endpoints at ``/api/v1/inference``
    and ``/api/v1/inference/sources`` backed by a continuous headless worker. Without it, runs a
    direct headless inference loop printing tracked detection snapshots as JSON lines.

    Example:
        >>> vision-trains deploy-headless -c inference.yml --source 0 --with-fastapi-endpoint
    """

    overrides: dict[str, Any] = {
        "loop_media": True if loop_media else None,
        "host": host,
        "port": port,
        "device": device,
        "score_threshold": score_threshold,
        "headless": True,
        "enable_query_endpoints": True if with_fastapi_endpoint else None,
    }
    inference_config = _load_deploy_config(config_path, preset_name, overrides, sources, filters)
    ModelInterface.deploy_headless(inference_config=inference_config, max_frames=max_frames)


@cli.group("preset")
def preset_cli() -> None:
    """Browse and export built-in quick-start configuration presets."""


@preset_cli.command("list")
@click.option(
    "--category",
    default=None,
    type=click.Choice(["classification", "detection", "deployment"]),
    help="Filter presets by category.",
)
def preset_list(category: str | None) -> None:
    """List available quick-start configuration presets."""

    for name in preset_lib.list_presets(category=category):
        click.echo(name)


@preset_cli.command("export")
@click.option("--name", "-n", required=True, type=str, help="Preset name to export.")
@click.option("--output-path", "-o", required=True, type=str, help="Destination YAML file path.")
def preset_export(name: str, output_path: str) -> None:
    """Export a quick-start preset configuration to a YAML file."""

    saved_path = preset_lib.export_preset_yml(name=name, output_path=output_path)
    click.echo(f"Exported preset '{name}' to {saved_path}")


if __name__ == "__main__":
    cli()
