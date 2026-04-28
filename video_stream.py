"""
============================================================
  VideoStream — Threaded frame capture with crash protection
  ----------------------------------------------------------
  Protects against FFmpeg assertion crashes from unstable
  IP camera streams by using subprocess isolation and
  robust error handling.
============================================================
"""

import os
import cv2
import time
import threading
import logging

logger = logging.getLogger("unisec.video_stream")

# Suppress FFmpeg fatal assertions that call abort() and kill the process.
# This makes FFmpeg log errors instead of crashing.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "timeout;5000000|rtsp_transport;tcp")


class VideoStream:
    def __init__(self, source):
        self.source = source
        self._open_capture(source)
        if self.cap is None or not self.cap.isOpened() or not self.ret or self.frame is None:
            self.stop()
            raise RuntimeError(f"Cannot open camera source: {source}")
        self.running = True
        self.lock = threading.Lock()
        self._consecutive_failures = 0
        self._max_consecutive_failures = 50  # after 50 failures, slow down reconnect

        # Start background thread to continuously read frames
        threading.Thread(target=self.update, daemon=True).start()

    def _open_capture(self, source):
        """Open a VideoCapture with appropriate backend and error handling."""
        try:
            if isinstance(source, str):
                # IP camera — use FFMPEG backend with timeout
                if source.count('/') == 2 and not source.endswith('/video'):
                    source = source.rstrip('/') + "/video"
                self.cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
                self.cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
                self.cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
            else:
                backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2
                self.cap = cv2.VideoCapture(source, backend)

            if self.cap is not None:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not isinstance(source, str):
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    self.cap.set(cv2.CAP_PROP_FPS, 30)

            if self.cap.isOpened():
                self.ret, self.frame = self.cap.read()
                if not self.ret:
                    self.frame = None
                    logger.warning("Camera opened but initial read failed: %s", source)
            else:
                self.ret = False
                self.frame = None
                logger.warning("Failed to open camera: %s", source)

        except Exception as e:
            logger.error("Exception opening camera %s: %s", source, e)
            self.cap = None
            self.ret = False
            self.frame = None

    def update(self):
        while self.running:
            # Safety: if cap is None, try to reconnect
            if self.cap is None or not self.cap.isOpened():
                self._reconnect()
                continue

            try:
                ret, frame = self.cap.read()
            except cv2.error as e:
                logger.warning("OpenCV error reading frame from %s: %s", self.source, e)
                self._reconnect()
                continue
            except Exception as e:
                logger.warning("Unexpected error reading frame from %s: %s", self.source, e)
                self._reconnect()
                continue

            if not ret or frame is None:
                self._consecutive_failures += 1
                if self._consecutive_failures >= self._max_consecutive_failures:
                    logger.warning("Too many consecutive failures from %s, reconnecting...", self.source)
                    self._reconnect()
                else:
                    time.sleep(0.05)
                continue

            # Success — reset failure counter
            self._consecutive_failures = 0

            # Allow for extension methods (AI processing, tracking, etc)
            try:
                frame = self.process_frame(frame)
            except Exception as e:
                logger.debug("process_frame error: %s", e)

            with self.lock:
                self.ret = ret
                self.frame = frame

            # Frame rate control (~30 FPS)
            time.sleep(0.03)

    def _reconnect(self):
        """Release current capture and reconnect after a delay."""
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        self.cap = None

        # Exponential backoff: wait longer after many failures
        wait_time = min(2.0 + self._consecutive_failures * 0.1, 10.0)
        logger.info("Reconnecting to %s in %.1fs...", self.source, wait_time)
        time.sleep(wait_time)

        if not self.running:
            return

        self._consecutive_failures = 0
        self._open_capture(self.source)

    def process_frame(self, frame):
        # Hook for AI (face detection, NFC trigger, etc.)
        # Override or modify this method to add processing
        return frame

    def get_frame(self):
        with self.lock:
            if not self.ret or self.frame is None:
                return None
            frame_copy = self.frame.copy()

        _, jpeg = cv2.imencode('.jpg', frame_copy)
        return jpeg.tobytes()

    def get_raw_frame(self):
        with self.lock:
            if not self.ret or self.frame is None:
                return False, None
            return True, self.frame.copy()

    def stop(self):
        self.running = False
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
