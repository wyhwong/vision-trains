"""Fast unit tests for CLI commands, ModelInterface wrappers, InferenceRuntime worker, and FastAPI errors."""

import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from vision_trains import constants
from vision_trains.__main__ import cli
from vision_trains.core import ModelInterface
from vision_trains.core.inference.server import (
    InferenceRuntime,
    _start_fastapi_background,
    run_deploy_with_browser,
    run_headless_inference,
    run_inference_server,
)
from vision_trains.data_structures import DetectionClassificationItem, InferenceResult
from vision_trains.data_structures import configs as config
from vision_trains.routers import create_inference_app
from vision_trains.routers.stream import encode_frame_jpeg, get_browser_display_frame


def _minimal_inf_cfg() -> config.InferenceConfig:
    preproc = config.PreprocessingConfig(
        mean=[0.5, 0.5, 0.5],
        std=[0.25, 0.25, 0.25],
        resize_config=config.ResizeConfig(width=32, height=32),
    )
    return config.InferenceConfig(
        classifier=config.ModelConfig(backbone=constants.ModelBackbone.MOBILENET_V3_SMALL, num_classes=2, weights=None),
        classifier_preprocessing=preproc,
        device="cpu",
        enable_query_endpoints=True,
    )


class _DummyPipe:
    def __init__(self) -> None:
        self._tracker = SimpleNamespace(reset=lambda: None)

    def create_tracker(self):
        return SimpleNamespace(reset=lambda: None)

    def process_frame(self, frame, tracker=None):  # pylint: disable=unused-argument
        return InferenceResult(
            annotated_frame=frame,
            detections=[
                DetectionClassificationItem(bbox=[0, 0, 16, 16], cls_class_id=0, cls_label="ok", cls_score=0.9)
            ],
            latency_ms=1.5,
        )

    def get_settings(self):
        return {"active_filters": [], "score_threshold": 0.5}

    def update_settings(self, **kwargs):
        if kwargs.get("active_filters") == ["bad_filter"]:
            raise ValueError("Unknown filter")
        return {"active_filters": kwargs.get("active_filters") or []}


class _DummyReader:
    def __init__(self, source: int | str = 0, max_reads: int | None = None) -> None:
        self.source = source
        self.connected = True
        self.error = None
        self.exhausted = False
        self._reads = 0
        self._max_reads = max_reads

    def start(self):
        return self

    def stop(self):
        self.connected = False

    def switch_source(self, new_source):
        self.source = new_source

    def read(self):
        if self._max_reads is not None and self._reads >= self._max_reads:
            self.exhausted = True
            return None
        self._reads += 1
        return np.zeros((16, 16, 3), dtype=np.uint8)


def test_cli_run_profile_deploy_and_error_paths(
    tmp_path: Path, tests_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise CLI run, profile, deploy, deploy-headless, and validation UsageErrors with fast mocks."""

    runner = CliRunner()
    calls: list[str] = []

    monkeypatch.setattr(ModelInterface, "train", lambda self, **_: calls.append("train"))
    monkeypatch.setattr(ModelInterface, "evaluate", lambda self, **_: calls.append("evaluate"))
    monkeypatch.setattr(
        ModelInterface,
        "deploy",
        staticmethod(lambda **kw: calls.append(f"deploy:{kw['inference_config'].resolved_sources}")),
    )
    monkeypatch.setattr(
        ModelInterface,
        "deploy_headless",
        staticmethod(lambda **kw: calls.append(f"headless:{kw['inference_config'].resolved_sources}")),
    )

    # 1. run (train + eval YAML written with valid dirs in tmp_path)
    from vision_trains.utils.file import load_yml, save_as_yml  # pylint: disable=import-outside-toplevel

    ds_dir = str(tests_dir / "test_dataset")
    cfg_dict = load_yml(str(tests_dir / "test_data" / "pipeline_config_only_train.yml"))
    cfg_dict["training"]["trainset_dir"] = ds_dir
    cfg_dict["training"]["valset_dir"] = ds_dir
    cfg_dict["enable_evaluation"] = True
    cfg_dict["evaluation"] = {
        "name": "eval_test",
        "evalset_dir": ds_dir,
        "device": "cpu",
        "random_seed": cfg_dict["training"].get("random_seed", 42),
        "models": [dict(cfg_dict["model"])],
    }
    cfg_yml = tmp_path / "run.yml"
    save_as_yml(str(cfg_yml), cfg_dict)

    res_run = runner.invoke(cli, ["run", "-c", str(cfg_yml), "-o", str(tmp_path / "out")])
    assert res_run.exit_code == 0, res_run.output
    assert "train" in calls and "evaluate" in calls

    # 2. profile with stubbed Profiler
    out_prof = tmp_path / "prof_out"
    out_prof.mkdir()

    class _StubProfiler:
        def __init__(self, interval=0.001):
            self.interval = interval

        def start(self):
            pass

        def stop(self):
            pass

        def write_html(self, path, **_):
            Path(path).write_text("<html>ok</html>", encoding="utf-8")

        def output_text(self, **_):
            return "profile summary"

    monkeypatch.setitem(sys.modules, "pyinstrument", types.SimpleNamespace(Profiler=_StubProfiler))
    res_prof = runner.invoke(cli, ["profile", "-c", str(cfg_yml), "-o", str(out_prof)])
    assert res_prof.exit_code == 0, res_prof.output
    assert (out_prof / "profile.html").is_file()

    # 3. deploy & deploy-headless with single source, multi-source, filters, and UsageErrors
    res_dep1 = runner.invoke(cli, ["deploy", "--preset", "deploy_classifier_only", "-s", "0", "-f", "grayscale"])
    assert res_dep1.exit_code == 0, res_dep1.output
    assert "deploy:[0]" in calls

    # --stream-to-browser flag toggles browser mode cleanly
    browser_flags: list[bool] = []
    monkeypatch.setattr(
        ModelInterface,
        "deploy",
        staticmethod(lambda **kw: browser_flags.append(kw["inference_config"].stream_to_browser)),
    )
    res_browser = runner.invoke(
        cli, ["deploy", "--preset", "deploy_classifier_only", "-s", "0", "--stream-to-browser", "--port", "8080"]
    )
    assert res_browser.exit_code == 0, res_browser.output
    assert browser_flags == [True]

    res_dep2 = runner.invoke(
        cli, ["deploy-headless", "--preset", "deploy_detector_only", "-s", "0", "-s", "1", "--loop-media"]
    )
    assert res_dep2.exit_code == 0, res_dep2.output
    assert "headless:[0, 1]" in calls

    # Missing both -c and --preset, or providing both -> UsageError
    assert runner.invoke(cli, ["deploy"]).exit_code != 0
    assert runner.invoke(cli, ["deploy", "-c", "a.yml", "--preset", "deploy_detector_only"]).exit_code != 0


def test_model_interface_deploy_delegation(monkeypatch: pytest.MonkeyPatch) -> None:
    """ModelInterface.deploy switches between OpenCV viewer and browser streaming via stream_to_browser."""

    called: list[str] = []
    monkeypatch.setattr("vision_trains.core.inference.server.run_deploy_with_viewer", lambda **_: called.append("view"))
    monkeypatch.setattr(
        "vision_trains.core.inference.server.run_deploy_with_browser", lambda **_: called.append("browser")
    )
    monkeypatch.setattr(
        "vision_trains.core.inference.server.run_headless_inference", lambda **_: called.append("headless")
    )
    cfg = _minimal_inf_cfg()
    ModelInterface.deploy(cfg, max_frames=1)
    ModelInterface.deploy(cfg.model_copy(update={"stream_to_browser": True}))
    ModelInterface.deploy_headless(cfg, max_frames=1)
    assert called == ["view", "browser", "headless"]


def test_stream_to_browser_router_mjpeg_and_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify --stream-to-browser serves HTML viewer, multipart MJPEG stream, multi-source grid, and jpeg validation."""

    base_cfg = _minimal_inf_cfg()
    with pytest.raises(ValueError, match="jpeg_quality"):
        base_cfg.model_copy(update={"jpeg_quality": 101})
        config.InferenceConfig(
            classifier=base_cfg.classifier,
            classifier_preprocessing=base_cfg.classifier_preprocessing,
            jpeg_quality=101,
        )

    browser_cfg = base_cfg.model_copy(update={"stream_to_browser": True, "headless": False, "max_fps": 1000.0})

    # 1. Single-source browser viewer + MJPEG stream
    rt_single = InferenceRuntime(
        inference_config=browser_cfg,
        pipeline=_DummyPipe(),  # type: ignore[arg-type]
        stream_reader=_DummyReader(source="cam0"),
    )
    app = create_inference_app(inference_config=browser_cfg, runtime=rt_single)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["stream_to_browser"] is True

        page = client.get("/")
        assert page.status_code == 200
        assert "/video_feed" in page.text

        feed = client.get("/video_feed?max_frames=2")
        assert feed.status_code == 200
        assert "multipart/x-mixed-replace" in feed.headers["content-type"]
        assert feed.content.count(b"--frame\r\n") == 2
        assert b"\xff\xd8" in feed.content  # valid JPEG SOI marker

    # 2. Multi-source display frame (active & waiting) + single-source waiting & no-HUD
    rt_multi = InferenceRuntime(
        inference_config=browser_cfg,
        pipeline=_DummyPipe(),  # type: ignore[arg-type]
        stream_readers={"a": _DummyReader(source="a"), "b": _DummyReader(source="b")},
    )
    grid_frame = get_browser_display_frame(rt_multi, show_hud=True)
    assert grid_frame.ndim == 3 and grid_frame.shape[2] == 3
    no_hud = get_browser_display_frame(rt_single, show_hud=False)
    assert no_hud.shape == (16, 16, 3)

    rt_empty_multi = InferenceRuntime(
        inference_config=browser_cfg,
        pipeline=_DummyPipe(),  # type: ignore[arg-type]
        stream_readers={"a": _DummyReader(source="a", max_reads=0), "b": _DummyReader(source="b", max_reads=0)},
    )
    assert get_browser_display_frame(rt_empty_multi, show_hud=False).shape == (400, 640, 3)

    rt_empty_single = InferenceRuntime(
        inference_config=browser_cfg,
        pipeline=_DummyPipe(),  # type: ignore[arg-type]
        stream_reader=_DummyReader(source="a", max_reads=0),
    )
    assert get_browser_display_frame(rt_empty_single, show_hud=False).shape == (400, 640, 3)

    # 3. encode_frame_jpeg failure raises RuntimeError
    fake_cv2 = SimpleNamespace(IMWRITE_JPEG_QUALITY=1, imencode=lambda *_: (False, None))
    monkeypatch.setattr("vision_trains.routers.stream.require_cv2", lambda: fake_cv2)
    with pytest.raises(RuntimeError, match="Failed to JPEG-encode"):
        encode_frame_jpeg(np.zeros((8, 8, 3), dtype=np.uint8))

    # 4. run_deploy_with_browser delegates to uvicorn.run
    ran: list[str] = []
    monkeypatch.setattr(
        "vision_trains.core.inference.server.require_uvicorn",
        lambda: SimpleNamespace(run=lambda app, host, port: ran.append(f"{host}:{port}")),
    )
    run_deploy_with_browser(
        inference_config=browser_cfg,
        pipeline=_DummyPipe(),  # type: ignore[arg-type]
        stream_reader=_DummyReader(source="cam0"),
    )
    assert ran == [f"{browser_cfg.host}:{browser_cfg.port}"]


def test_runtime_worker_server_helpers_and_router_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise InferenceRuntime background worker, stream_readers, uvicorn wrappers, and FastAPI 400/404 paths."""

    cfg = _minimal_inf_cfg()

    with pytest.raises(ValueError, match="stream_readers must not be empty"):
        InferenceRuntime(inference_config=cfg, pipeline=_DummyPipe(), stream_readers={})  # type: ignore[arg-type]

    # Background worker processes frames and stops cleanly on exhausted finite stream
    rt = InferenceRuntime(
        inference_config=cfg.model_copy(update={"max_fps": 100.0}),
        pipeline=_DummyPipe(),  # type: ignore[arg-type]
        stream_readers={"cam0": _DummyReader(source="cam0", max_reads=2)},
    )
    rt.start(run_background_worker=True)
    time.sleep(0.08)
    rt.stop()
    assert rt.all_exhausted is True

    # Mocked uvicorn for _start_fastapi_background, run_inference_server, and run_headless_inference(api=True)
    uvicorn_calls: list[str] = []

    class _FakeServer:
        def __init__(self, config_obj):
            self.config = config_obj
            self.should_exit = False

        def run(self):
            uvicorn_calls.append("server.run")

    fake_uvicorn = SimpleNamespace(
        Config=lambda **kw: kw,
        Server=_FakeServer,
        run=lambda app, host, port: uvicorn_calls.append(f"uvicorn.run:{host}:{port}"),
    )
    monkeypatch.setattr("vision_trains.core.inference.server.require_uvicorn", lambda: fake_uvicorn)

    srv, thread = _start_fastapi_background(runtime=rt, inference_config=cfg)
    thread.join(timeout=1.0)
    assert srv is not None and "server.run" in uvicorn_calls

    monkeypatch.setattr("vision_trains.routers.create_inference_app", lambda **_: "fake_app")
    run_inference_server(cfg)
    assert run_headless_inference(cfg) == []
    assert any(c.startswith("uvicorn.run:") for c in uvicorn_calls)

    # Direct headless loop with KeyboardInterrupt + max_fps
    interrupt_reader = _DummyReader(source=0)
    orig_read = interrupt_reader.read

    def _interrupt_after_one():
        if interrupt_reader._reads >= 1:
            raise KeyboardInterrupt
        return orig_read()

    interrupt_reader.read = _interrupt_after_one  # type: ignore[method-assign]
    snaps = run_headless_inference(
        inference_config=cfg.model_copy(update={"enable_query_endpoints": False, "max_fps": 1000.0}),
        pipeline=_DummyPipe(),  # type: ignore[arg-type]
        stream_reader=interrupt_reader,
    )
    assert len(snaps) == 1

    # FastAPI control & query error responses (400 / 404)
    rt_api = InferenceRuntime(
        inference_config=cfg,
        pipeline=_DummyPipe(),  # type: ignore[arg-type]
        stream_reader=_DummyReader(source="cam0"),
    )
    app = create_inference_app(inference_config=cfg, runtime=rt_api)
    with TestClient(app) as client:
        assert client.get("/api/state").status_code == 200
        assert client.post("/api/settings", json={"active_filters": ["bad_filter"]}).status_code == 400
        assert client.post("/api/source", json={"source": "   "}).status_code == 400
        assert client.get("/api/v1/inference/tracks?source=unknown").status_code == 404
        assert client.get("/api/v1/inference/tracks/99?source=unknown").status_code == 404
