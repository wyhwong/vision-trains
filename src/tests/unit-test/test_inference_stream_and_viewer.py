"""Fast unit tests for VideoStreamReader, ImageDirectoryStreamReader, _deps, and OpenCV viewer helpers."""

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from vision_trains import constants
from vision_trains.core.inference import _deps
from vision_trains.core.inference.stream import ImageDirectoryStreamReader, VideoStreamReader
from vision_trains.core.inference.viewer import (
    _render_next_viewer_frame,
    _throttle_loop,
    _window_is_closed,
    compose_multi_source_grid,
    handle_viewer_key,
    render_status_frame,
    run_opencv_viewer,
)
from vision_trains.data_structures import DetectionClassificationItem, InferenceResult
from vision_trains.data_structures import configs as config


class _FakeVideoCapture:
    """In-memory mock of cv2.VideoCapture for live camera and finite video file testing."""

    def __init__(self, frames: list[np.ndarray], opened: bool = True) -> None:
        self._frames = list(frames)
        self._idx = 0
        self._opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened or self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame

    def set(self, prop: int, val: float) -> bool:  # pylint: disable=unused-argument
        self._idx = int(val)
        return True

    def release(self) -> None:
        self._opened = False
        self.released = True


def test_optional_dependency_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """_deps helpers import installed extras and raise clear ImportErrors when missing."""

    assert _deps.require_uvicorn() is not None

    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(ImportError, match="opencv-python"):
        _deps.require_cv2()

    monkeypatch.setitem(sys.modules, "fastapi", None)
    with pytest.raises(ImportError, match="fastapi"):
        _deps.require_fastapi()

    monkeypatch.setitem(sys.modules, "uvicorn", None)
    with pytest.raises(ImportError, match="uvicorn"):
        _deps.require_uvicorn()


def test_video_stream_reader_live_and_file_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """VideoStreamReader handles live threaded capture, reconnect, source switching, and finite/looping files."""

    frame_a = np.full((16, 16, 3), 80, dtype=np.uint8)
    frame_b = np.full((16, 16, 3), 160, dtype=np.uint8)

    # 1. Local video file mode (finite -> exhausted, and loop_media=True -> rewind)
    fake_video = tmp_path / "clip.mp4"
    fake_video.write_bytes(b"fake")

    captures: list[_FakeVideoCapture] = []

    def _make_cap(_src):
        cap = _FakeVideoCapture([frame_a, frame_b], opened=True)
        captures.append(cap)
        return cap

    fake_cv2 = SimpleNamespace(VideoCapture=_make_cap, CAP_PROP_POS_FRAMES=1)
    monkeypatch.setattr("vision_trains.core.inference.stream.require_cv2", lambda: fake_cv2)

    with VideoStreamReader(source=str(fake_video), loop_media=False) as reader:
        assert reader.connected is True
        assert reader.read() is not None
        assert reader.read() is not None
        assert reader.read() is None
        assert reader.exhausted is True

    with VideoStreamReader(source=str(fake_video), loop_media=True) as loop_reader:
        assert loop_reader.read() is not None
        assert loop_reader.read() is not None
        assert loop_reader.read() is not None  # looped back to frame 0
        assert loop_reader.exhausted is False

    # 2. Live camera threaded capture + wait_for_frame + switch_source
    live_cap = _FakeVideoCapture([frame_a, frame_b, frame_a, frame_b], opened=True)
    monkeypatch.setattr(
        "vision_trains.core.inference.stream.require_cv2",
        lambda: SimpleNamespace(VideoCapture=lambda _s: live_cap, CAP_PROP_POS_FRAMES=1),
    )
    reader = VideoStreamReader(source="0", reconnect_delay=0.01)
    assert reader.source == 0
    reader.start()
    reader.start()  # idempotent when already running
    got = reader.wait_for_frame(timeout=1.0)
    assert got is not None and got.shape == (16, 16, 3)

    # Switch to a failing capture source to cover error state
    fail_cap = _FakeVideoCapture([], opened=False)
    monkeypatch.setattr(
        "vision_trains.core.inference.stream.require_cv2",
        lambda: SimpleNamespace(VideoCapture=lambda _s: fail_cap, CAP_PROP_POS_FRAMES=1),
    )
    reader.switch_source("1")
    assert reader.source == 1
    assert reader.wait_for_frame(timeout=0.05) is None
    assert reader.error is not None
    reader.stop()


def test_image_directory_stream_reader_edge_cases(tmp_path: Path) -> None:
    """ImageDirectoryStreamReader handles missing dirs, empty dirs, corrupt files, switch_source, and ctx mgr."""

    missing = ImageDirectoryStreamReader(str(tmp_path / "does_not_exist")).start()
    assert not missing.connected and missing.error is not None and missing.read() is None

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty = ImageDirectoryStreamReader(str(empty_dir)).start()
    assert empty.exhausted and empty.error is not None

    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "bad.png").write_bytes(b"not_a_png")
    corrupt_reader = ImageDirectoryStreamReader(str(corrupt_dir)).start()
    assert corrupt_reader.read() is None
    assert corrupt_reader.error is not None

    valid_dir = tmp_path / "valid"
    valid_dir.mkdir()
    Image.fromarray(np.full((16, 16, 3), 100, dtype=np.uint8)).save(valid_dir / "a.png")
    with ImageDirectoryStreamReader(str(empty_dir)) as dir_reader:
        dir_reader.switch_source(str(valid_dir))
        assert dir_reader.source == str(valid_dir)
        assert dir_reader.read() is not None


def test_viewer_helpers_keys_grid_and_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise status frames, all hotkeys, grid tiling, multi-source rendering, throttling, and interrupts."""

    status = render_status_frame("Waiting...")
    assert status.shape == (400, 640, 3)

    # Single-frame and odd-count (3-frame) grid tiling
    f = np.zeros((32, 32, 3), dtype=np.uint8)
    assert compose_multi_source_grid({"only": f}).shape == (32, 32, 3)
    grid3 = compose_multi_source_grid({"a": f, "b": f, "c": f}, tile_size=(40, 30))
    assert grid3.shape == (60, 80, 3)

    # handle_viewer_key across all keys
    settings_state = {
        "active_filters": [],
        "show_overlays": True,
        "apply_filters_to_model": False,
    }

    class _FakePipe:
        def get_settings(self):
            return dict(settings_state)

        def update_settings(self, **kwargs):
            settings_state.update({k: v for k, v in kwargs.items() if v is not None})

    fake_rt = SimpleNamespace(pipeline=_FakePipe())
    assert handle_viewer_key(255, fake_rt, True) == (True, True)
    assert handle_viewer_key(27, fake_rt, True) == (False, True)
    assert handle_viewer_key(ord("q"), fake_rt, True) == (False, True)
    assert handle_viewer_key(ord("h"), fake_rt, True) == (True, False)
    handle_viewer_key(ord("g"), fake_rt, True)
    assert "grayscale" in settings_state["active_filters"]
    handle_viewer_key(ord("g"), fake_rt, True)
    assert "grayscale" not in settings_state["active_filters"]
    handle_viewer_key(ord("g"), fake_rt, True)
    handle_viewer_key(ord("r"), fake_rt, True)
    assert settings_state["active_filters"] == []
    handle_viewer_key(ord("o"), fake_rt, True)
    assert settings_state["show_overlays"] is False
    handle_viewer_key(ord("f"), fake_rt, True)
    assert settings_state["apply_filters_to_model"] is True

    # _window_is_closed branches
    assert _window_is_closed(SimpleNamespace(WND_PROP_VISIBLE=1, getWindowProperty=lambda *_: 1.0), "w") is False
    assert _window_is_closed(SimpleNamespace(WND_PROP_VISIBLE=1, getWindowProperty=lambda *_: 0.0), "w") is True

    def _raise(*_):
        raise RuntimeError("closed")

    assert _window_is_closed(SimpleNamespace(WND_PROP_VISIBLE=1, getWindowProperty=_raise), "w") is False

    # _render_next_viewer_frame multi-source & single-source waiting/exhausted/active
    res = InferenceResult(
        annotated_frame=np.zeros((32, 32, 3), dtype=np.uint8),
        detections=[DetectionClassificationItem(bbox=[0, 0, 10, 10], det_class_id=1, det_label="a", det_score=0.9)],
        latency_ms=5.0,
    )
    multi_rt = SimpleNamespace(
        is_multi_source=True,
        streams={"a": None, "b": None},
        all_exhausted=False,
        step_all_sources=lambda: {},
        get_state_dict=lambda: {"fps": 10.0, "settings": settings_state},
    )
    disp, avail = _render_next_viewer_frame(multi_rt, show_hud=False)
    assert disp is not None and avail is False

    multi_rt.all_exhausted = True
    assert _render_next_viewer_frame(multi_rt, show_hud=True) == (None, False)

    multi_rt.step_all_sources = lambda: {"a": res, "b": res}
    disp2, avail2 = _render_next_viewer_frame(multi_rt, show_hud=True)
    assert disp2 is not None and avail2 is True

    single_rt = SimpleNamespace(
        is_multi_source=False,
        all_exhausted=False,
        stream=SimpleNamespace(error=None, source=0),
        step_headless=lambda: None,
    )
    disp3, avail3 = _render_next_viewer_frame(single_rt, show_hud=False)
    assert disp3 is not None and avail3 is False
    single_rt.all_exhausted = True
    assert _render_next_viewer_frame(single_rt, show_hud=False) == (None, False)

    # _throttle_loop fast check
    _throttle_loop(start_time=0.0, result_available=True, min_interval=0.001)
    _throttle_loop(start_time=1e18, result_available=False, min_interval=0.0)

    # run_opencv_viewer KeyboardInterrupt + exhausted exit
    destroyed: list[bool] = []
    fake_cv2 = types.SimpleNamespace(
        WINDOW_NORMAL=0,
        WND_PROP_VISIBLE=1,
        namedWindow=lambda *_: None,
        imshow=lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()),
        waitKey=lambda *_: 255,
        getWindowProperty=lambda *_: 1.0,
        destroyAllWindows=lambda: destroyed.append(True),
    )
    monkeypatch.setattr("vision_trains.core.inference.viewer.require_cv2", lambda: fake_cv2)
    preproc = config.PreprocessingConfig(
        mean=[0.5, 0.5, 0.5], std=[0.25, 0.25, 0.25], resize_config=config.ResizeConfig(width=32, height=32)
    )
    inf_cfg = config.InferenceConfig(
        classifier=config.ModelConfig(backbone=constants.ModelBackbone.MOBILENET_V3_SMALL, num_classes=2, weights=None),
        classifier_preprocessing=preproc,
        show_hud=False,
    )
    rt_ok = SimpleNamespace(
        is_multi_source=False,
        all_exhausted=False,
        step_headless=lambda: res,
        pipeline=fake_rt.pipeline,
        stream=SimpleNamespace(error=None, source=0),
    )
    assert run_opencv_viewer(rt_ok, inf_cfg, max_frames=5) == 1
    assert destroyed == [True]
