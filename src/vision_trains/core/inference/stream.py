import os
import threading
import time
from typing import Any

import numpy as np

from vision_trains.core.inference._deps import require_cv2
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)

_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


class ImageDirectoryStreamReader:
    """Sequential image reader for a directory of image files (single-pass or looping)."""

    def __init__(self, source: str, loop_media: bool = False) -> None:
        self._source = source
        self._loop_media = bool(loop_media)
        self._files: list[str] = []
        self._index = 0
        self._connected = False
        self._exhausted = False
        self._error: str | None = None
        self._lock = threading.Lock()

    @property
    def source(self) -> str:
        """Return the directory path."""

        return self._source

    @property
    def connected(self) -> bool:
        """Return whether image files are available to read."""

        return self._connected

    @property
    def exhausted(self) -> bool:
        """Return True once a non-looping directory finishes serving all images."""

        return self._exhausted

    @property
    def error(self) -> str | None:
        """Return the last read error, if any."""

        return self._error

    def start(self) -> "ImageDirectoryStreamReader":
        """Index image files inside the target directory."""

        with self._lock:
            if not os.path.isdir(self._source):
                self._connected = False
                self._error = f"Image directory does not exist: {self._source}"
                self._files = []
                return self

            self._files = sorted(
                os.path.join(self._source, name)
                for name in os.listdir(self._source)
                if name.lower().endswith(_IMAGE_EXTENSIONS) and os.path.isfile(os.path.join(self._source, name))
            )
            self._index = 0
            self._exhausted = len(self._files) == 0
            self._connected = len(self._files) > 0
            self._error = None if self._files else f"No supported image files found in: {self._source}"
        return self

    def read(self) -> np.ndarray | None:
        """Read the next image in BGR format, returning ``None`` when exhausted."""

        cv2 = require_cv2()
        with self._lock:
            if not self._files:
                return None
            if self._index >= len(self._files):
                if self._loop_media:
                    self._index = 0
                else:
                    self._exhausted = True
                    return None
            img_path = self._files[self._index]
            self._index += 1

        frame = cv2.imread(img_path)
        if frame is None:
            self._error = f"Failed to decode image file: {img_path}"
            return None
        self._error = None
        return frame

    def switch_source(self, new_source: int | str) -> None:
        """Switch to a new image directory."""

        with self._lock:
            self._source = str(new_source)
        self.start()

    def stop(self) -> None:
        """Mark the reader as disconnected."""

        self._connected = False

    def __enter__(self) -> "ImageDirectoryStreamReader":
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.stop()


class VideoStreamReader:
    """Video capture reader for local cameras, online stream URLs, and local video files.

    For live cameras and RTSP/HTTP streams, continuously grabs frames on a background thread
    so real-time inference always receives the latest available frame without buffer lag.
    For local video files (``os.path.isfile(source)``), reads frames sequentially so no frames
    are dropped and ``exhausted`` becomes ``True`` at EOF unless ``loop_media=True``.
    """

    def __init__(
        self,
        source: int | str = 0,
        reconnect_delay: float = 1.0,
        loop_media: bool = False,
    ) -> None:
        """Initialize the video stream reader.

        Args:
            source (int | str): Local camera index (e.g. ``0``) or stream URL / video path.
            reconnect_delay (float): Seconds to wait before retrying on stream disconnect.
            loop_media (bool): Whether local video files should loop at EOF.
        """

        self._source: int | str = self._normalize_source(source)
        self._reconnect_delay = reconnect_delay
        self._loop_media = bool(loop_media)
        self._is_file_source = isinstance(self._source, str) and os.path.isfile(self._source)
        self._cap: Any = None
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._connected = False
        self._exhausted = False
        self._error: str | None = None

    @staticmethod
    def _normalize_source(source: int | str) -> int | str:
        """Normalize numeric strings such as ``'0'`` to integer camera indices."""

        if isinstance(source, str) and source.strip().isdigit():
            return int(source.strip())
        return source

    @property
    def source(self) -> int | str:
        """Return the current stream source."""

        return self._source

    @property
    def connected(self) -> bool:
        """Return whether the underlying capture stream is currently open."""

        return self._connected

    @property
    def exhausted(self) -> bool:
        """Return True when a finite local video file reaches EOF (and ``loop_media=False``)."""

        return self._exhausted

    @property
    def error(self) -> str | None:
        """Return the last capture error message, if any."""

        return self._error

    def start(self) -> "VideoStreamReader":
        """Start reading from the capture source."""

        self._exhausted = False
        if self._is_file_source:
            self._open_capture()
            return self

        if self._thread is not None and self._thread.is_alive():
            return self

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, name="VideoStreamReader", daemon=True)
        self._thread.start()
        return self

    def _open_capture(self) -> bool:
        """Open or reopen the OpenCV VideoCapture for the configured source."""

        cv2 = require_cv2()
        self._release_capture()
        cap = cv2.VideoCapture(self._source)
        if not cap.isOpened():
            cap.release()
            self._connected = False
            self._error = f"Unable to open video source: {self._source}"
            local_logger.warning("%s", self._error)
            return False

        self._cap = cap
        self._connected = True
        self._error = None
        local_logger.info("Opened video stream source: %s", self._source)
        return True

    def _release_capture(self) -> None:
        """Release the active OpenCV VideoCapture handle."""

        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _capture_loop(self) -> None:
        """Continuously grab frames until stopped."""

        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                if not self._open_capture():
                    self._stop_event.wait(self._reconnect_delay)
                    continue

            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._connected = False
                self._error = f"Lost frame from video source: {self._source}"
                self._release_capture()
                self._stop_event.wait(self._reconnect_delay)
                continue

            with self._lock:
                self._frame = frame
                self._connected = True
                self._error = None

    def read(self) -> np.ndarray | None:
        """Return the next/latest BGR frame, or ``None`` if unavailable or exhausted."""

        if self._is_file_source:
            with self._lock:
                if self._cap is None or not self._cap.isOpened():
                    return None
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    if self._loop_media:
                        cv2 = require_cv2()
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = self._cap.read()
                        if ok and frame is not None:
                            return frame
                    self._exhausted = True
                    return None
                return frame

        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def switch_source(self, new_source: int | str) -> None:
        """Switch to a new camera index or stream URL at runtime."""

        normalized = self._normalize_source(new_source)
        local_logger.info("Switching video stream source from %s to %s", self._source, normalized)
        self.stop()
        with self._lock:
            self._source = normalized
            self._is_file_source = isinstance(normalized, str) and os.path.isfile(normalized)
            self._frame = None
            self._exhausted = False
        self.start()

    def stop(self) -> None:
        """Stop the background thread and release the capture resource."""

        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._release_capture()
        self._connected = False

    def __enter__(self) -> "VideoStreamReader":
        """Start the stream when entering a context manager."""

        return self.start()

    def __exit__(self, *_: Any) -> None:
        """Stop the stream when exiting a context manager."""

        self.stop()

    def wait_for_frame(self, timeout: float = 2.0) -> np.ndarray | None:
        """Wait up to ``timeout`` seconds for the first frame to arrive."""

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            frame = self.read()
            if frame is not None:
                return frame
            time.sleep(0.02)
        return None


def create_stream_reader(
    source: int | str,
    loop_media: bool = False,
    reconnect_delay: float = 1.0,
) -> VideoStreamReader | ImageDirectoryStreamReader:
    """Create the appropriate stream reader for a camera index, URL, video file, or image folder."""

    if isinstance(source, str) and os.path.isdir(source):
        return ImageDirectoryStreamReader(source=source, loop_media=loop_media)
    return VideoStreamReader(source=source, reconnect_delay=reconnect_delay, loop_media=loop_media)
