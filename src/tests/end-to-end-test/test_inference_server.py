import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from click.testing import CliRunner
from fastapi.testclient import TestClient
from PIL import Image

from vision_trains.__main__ import cli
from vision_trains.core.inference.pipeline import InferencePipeline
from vision_trains.core.inference.server import (
    InferenceRuntime,
    run_deploy_with_viewer,
    run_headless_inference,
)
from vision_trains.core.inference.viewer import draw_viewer_hud, handle_viewer_key
from vision_trains.core.interface import ModelInterface
from vision_trains.data_structures import configs as config
from vision_trains.routers import create_inference_app
from vision_trains.utils.file import load_yml


class FakeVideoStreamReader:
    """In-memory VideoStreamReader substitute returning a real BGR frame for testing."""

    def __init__(self, frame_bgr: np.ndarray, source: int | str = 0) -> None:
        self._frame = frame_bgr
        self.source: int | str = source
        self.connected = True
        self.error: str | None = None

    def read(self) -> np.ndarray | None:
        return self._frame.copy()

    def switch_source(self, new_source: int | str) -> None:
        self.source = new_source
        self.connected = True

    def start(self) -> "FakeVideoStreamReader":
        return self

    def stop(self) -> None:
        self.connected = False


@pytest.fixture(name="inference_cfg")
def inference_cfg_fixture() -> config.InferenceConfig:
    """Load the test inference YAML config."""

    tests_dir = os.path.dirname(os.path.dirname(__file__))
    content = load_yml(f"{tests_dir}/test_data/inference_config.yml")
    return config.InferenceConfig(**content)


@pytest.fixture(name="sample_bgr_frame")
def sample_bgr_frame_fixture() -> np.ndarray:
    """Load a real BGR test frame from the detection dataset."""

    tests_dir = os.path.dirname(os.path.dirname(__file__))
    rgb = np.array(Image.open(f"{tests_dir}/test_detection_dataset/images/sample_01.jpg").convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1])


def test_native_opencv_viewer_hotkeys_and_hud(
    inference_cfg: config.InferenceConfig,
    sample_bgr_frame: np.ndarray,
) -> None:
    """Test native OpenCV viewer filter hotkeys (including grayscale) and HUD rendering."""

    pipeline = InferencePipeline(inference_config=inference_cfg)
    fake_stream = FakeVideoStreamReader(frame_bgr=sample_bgr_frame, source=0)
    runtime = InferenceRuntime(
        inference_config=inference_cfg,
        pipeline=pipeline,
        stream_reader=fake_stream,  # type: ignore[arg-type]
    )

    # Toggle grayscale ON with 'g'
    keep_running, show_hud = handle_viewer_key(ord("g"), runtime=runtime, show_hud=True)
    assert keep_running is True
    assert show_hud is True
    assert runtime.pipeline.get_settings()["active_filters"] == ["grayscale"]

    # Toggle overlay with 'o', filter-to-model with 'f', HUD with 'h'
    _, show_hud = handle_viewer_key(ord("o"), runtime=runtime, show_hud=show_hud)
    assert runtime.pipeline.get_settings()["show_overlays"] is False
    _, show_hud = handle_viewer_key(ord("f"), runtime=runtime, show_hud=show_hud)
    assert runtime.pipeline.get_settings()["apply_filters_to_model"] is True
    _, show_hud = handle_viewer_key(ord("h"), runtime=runtime, show_hud=show_hud)
    assert show_hud is False

    # Reset filters with 'r'
    handle_viewer_key(ord("r"), runtime=runtime, show_hud=show_hud)
    assert runtime.pipeline.get_settings()["active_filters"] == []

    # Quit with 'q' or ESC
    assert handle_viewer_key(ord("q"), runtime=runtime, show_hud=True)[0] is False
    assert handle_viewer_key(27, runtime=runtime, show_hud=True)[0] is False

    # HUD renders cleanly onto BGR frame
    hud_frame = draw_viewer_hud(
        frame_bgr=sample_bgr_frame,
        fps=30.0,
        latency_ms=12.5,
        num_detections=2,
        settings=runtime.pipeline.get_settings(),
    )
    assert hud_frame.shape == sample_bgr_frame.shape
    assert hud_frame.dtype == np.uint8


def test_deploy_with_native_viewer_displays_video_without_fastapi(
    inference_cfg: config.InferenceConfig,
    sample_bgr_frame: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test `deploy` shows native OpenCV video frames directly without starting FastAPI by default."""

    shown_frames: list[tuple[str, np.ndarray]] = []
    destroyed: list[bool] = []

    fake_cv2 = SimpleNamespace(
        WINDOW_NORMAL=0,
        WND_PROP_VISIBLE=1,
        FONT_HERSHEY_SIMPLEX=0,
        LINE_AA=16,
        namedWindow=lambda name, flag: None,
        imshow=lambda name, frame: shown_frames.append((name, frame)),
        waitKey=lambda _ms: 255,
        getWindowProperty=lambda name, prop: 1.0,
        destroyAllWindows=lambda: destroyed.append(True),
        rectangle=lambda img, *args, **kwargs: img,
        addWeighted=lambda src1, a, src2, b, g, dst: dst,
        putText=lambda img, *args, **kwargs: img,
        getTextSize=lambda text, *args: ((50, 12), 4),
    )
    monkeypatch.setattr("vision_trains.core.inference.viewer.require_cv2", lambda: fake_cv2)

    pipeline = InferencePipeline(inference_config=inference_cfg)
    monkeypatch.setattr(
        pipeline,
        "_detector",
        lambda _imgs: [
            {
                "boxes": torch.tensor([[12.0, 16.0, 60.0, 64.0]]),
                "labels": torch.tensor([1]),
                "scores": torch.tensor([0.92]),
            }
        ],
    )
    fake_stream = FakeVideoStreamReader(frame_bgr=sample_bgr_frame, source=0)

    count = run_deploy_with_viewer(
        inference_config=inference_cfg,
        max_frames=2,
        pipeline=pipeline,
        stream_reader=fake_stream,  # type: ignore[arg-type]
    )
    assert count == 2
    assert len(shown_frames) == 2
    assert shown_frames[0][0] == "vision-trains"
    assert shown_frames[0][1].shape == sample_bgr_frame.shape
    assert destroyed == [True]


def test_optional_fastapi_json_endpoints_with_tracking(
    inference_cfg: config.InferenceConfig,
    sample_bgr_frame: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test pure FastAPI JSON endpoints (/health, /api/*, /api/v1/inference) with tracking & duration."""

    inference_cfg.headless = True
    inference_cfg.enable_query_endpoints = True
    pipeline = InferencePipeline(inference_config=inference_cfg)

    def fake_detector(_images):
        return [
            {
                "boxes": torch.tensor([[12.0, 16.0, 60.0, 64.0], [68.0, 60.0, 116.0, 108.0]]),
                "labels": torch.tensor([1, 2]),
                "scores": torch.tensor([0.93, 0.88]),
            }
        ]

    monkeypatch.setattr(pipeline, "_detector", fake_detector)
    fake_stream = FakeVideoStreamReader(frame_bgr=sample_bgr_frame, source=0)
    app = create_inference_app(
        inference_config=inference_cfg,
        pipeline=pipeline,
        stream_reader=fake_stream,  # type: ignore[arg-type]
    )

    with TestClient(app) as client:
        # No browser HTML page served by FastAPI
        assert client.get("/").status_code == 404

        # Health & control endpoints
        res_health = client.get("/health")
        assert res_health.status_code == 200
        assert res_health.json()["status"] == "ok"
        assert res_health.json()["query_endpoints_enabled"] is True

        res_settings = client.post(
            "/api/settings",
            json={"active_filters": ["grayscale"], "score_threshold": 0.25},
        )
        assert res_settings.status_code == 200
        assert res_settings.json()["settings"]["active_filters"] == ["grayscale"]

        # First query runs on-demand inference and assigns track IDs
        res1 = client.get("/api/v1/inference?fresh=true")
        assert res1.status_code == 200
        body1 = res1.json()
        assert body1["camera_source"] == 0
        assert "timestamp" in body1
        assert body1["num_detections"] == 2
        assert [r["track_id"] for r in body1["results"]] == [1, 2]
        assert body1["results"][0]["det_label"] == "cat"
        assert body1["results"][0]["cls_label"] in {"cats", "dogs"}

        # Subsequent query preserves track IDs and advances duration_seconds
        time.sleep(0.05)
        res2 = client.get("/api/v1/inference?fresh=true")
        assert res2.status_code == 200
        body2 = res2.json()
        assert [r["track_id"] for r in body2["results"]] == [1, 2]
        assert body2["results"][0]["frames_seen"] >= 2
        assert body2["results"][0]["duration_seconds"] >= 0.04

        # Filter tracks by detector label & minimum duration
        res_filtered = client.get("/api/v1/inference/tracks?det_label=cat&min_duration=0.01")
        assert res_filtered.status_code == 200
        assert res_filtered.json()["num_detections"] == 1

        # Query single track by ID + 404 for unknown
        res_track = client.get("/api/v1/inference/tracks/1")
        assert res_track.status_code == 200
        assert res_track.json()["track_id"] == 1
        assert client.get("/api/v1/inference/tracks/999").status_code == 404

        # Switch video source dynamically
        res_src = client.post("/api/source", json={"source": "rtsp://example.com/live"})
        assert res_src.status_code == 200
        assert res_src.json()["source"] == "rtsp://example.com/live"


def test_direct_headless_loop_runs_and_tracks(
    inference_cfg: config.InferenceConfig,
    sample_bgr_frame: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test run_headless_inference without HTTP server or GUI window streams tracked snapshots cleanly."""

    inference_cfg.headless = True
    inference_cfg.enable_query_endpoints = False
    pipeline = InferencePipeline(inference_config=inference_cfg)
    monkeypatch.setattr(
        pipeline,
        "_detector",
        lambda _imgs: [
            {
                "boxes": torch.tensor([[12.0, 16.0, 60.0, 64.0]]),
                "labels": torch.tensor([1]),
                "scores": torch.tensor([0.91]),
            }
        ],
    )
    fake_stream = FakeVideoStreamReader(frame_bgr=sample_bgr_frame, source=0)

    snapshots = run_headless_inference(
        inference_config=inference_cfg,
        max_frames=2,
        pipeline=pipeline,
        stream_reader=fake_stream,  # type: ignore[arg-type]
    )
    assert len(snapshots) == 2
    assert snapshots[0].results[0].track_id == 1
    assert snapshots[1].results[0].track_id == 1
    assert snapshots[1].results[0].frames_seen == 2


def test_cli_deploy_and_deploy_headless_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test `deploy` (native OpenCV window) and `deploy-headless` CLI endpoints with YAML, presets, and flags."""

    deployed: list[tuple[config.InferenceConfig, int | None]] = []
    deployed_headless: list[tuple[config.InferenceConfig, int | None]] = []

    monkeypatch.setattr(
        ModelInterface,
        "deploy",
        staticmethod(lambda inference_config, max_frames=None: deployed.append((inference_config, max_frames))),
    )
    monkeypatch.setattr(
        ModelInterface,
        "deploy_headless",
        staticmethod(
            lambda inference_config, max_frames=None: deployed_headless.append((inference_config, max_frames))
        ),
    )

    tests_dir = os.path.dirname(os.path.dirname(__file__))
    config_path = f"{tests_dir}/test_data/inference_config.yml"
    runner = CliRunner()

    # 1. deploy (native video window + --with-fastapi-endpoint)
    res_viewer = runner.invoke(
        cli,
        [
            "deploy",
            "-c",
            config_path,
            "--source",
            "http://example.com/stream.mjpg",
            "--port",
            "9090",
            "--filter",
            "grayscale",
            "--filter",
            "mirror",
            "--with-fastapi-endpoint",
            "--max-frames",
            "10",
        ],
    )
    assert res_viewer.exit_code == 0, res_viewer.output
    assert len(deployed) == 1
    cfg_v, max_v = deployed[0]
    assert cfg_v.headless is False
    assert cfg_v.source == "http://example.com/stream.mjpg"
    assert cfg_v.port == 9090
    assert [f.value for f in cfg_v.active_filters] == ["grayscale", "mirror"]
    assert cfg_v.enable_query_endpoints is True
    assert max_v == 10

    # 2. deploy-headless using a built-in quick-start preset
    res_headless = runner.invoke(
        cli,
        [
            "deploy-headless",
            "--preset",
            "deploy_realtime_fast",
            "--source",
            "0",
            "--with-fastapi-endpoint",
            "--max-frames",
            "5",
        ],
    )
    assert res_headless.exit_code == 0, res_headless.output
    assert len(deployed_headless) == 1
    cfg_h, max_f = deployed_headless[0]
    assert cfg_h.headless is True
    assert cfg_h.enable_query_endpoints is True
    assert max_f == 5
