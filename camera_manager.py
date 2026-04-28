"""
============================================================
  Camera Manager (USB + IP Webcam)
  ------------------------------------------------------------
  - Uses VideoStream for non-blocking threaded capture
  - Scalable architecture
============================================================
"""

import os
import time
import logging
import threading
from video_stream import VideoStream

logger = logging.getLogger("unisec.camera_manager")

class CameraManager:
    def __init__(self):
        self.cameras = {}
        self.active_id = None
        self.active_stream = None
        self.lock = threading.Lock()
        
        # Keep startup quiet on PCs without an accessible webcam.
        # Manual detection remains available via /api/v1/cameras/detect.
        if os.getenv("AUTO_DETECT_CAMERAS", "false").lower() in {"1", "true", "yes", "on"}:
            self._detect_usb_cameras()
        self._add_configured_cameras()

    def _configured_indices(self):
        raw = os.getenv("CAMERA_INDICES", os.getenv("CAMERA_INDEX", "0"))
        sources = []
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                sources.append(int(token))
            except ValueError:
                sources.append(token)
        return sources or [0]

    def _add_configured_cameras(self):
        for source in self._configured_indices():
            cam_id = str(source)
            if cam_id in self.cameras:
                continue
            self.cameras[cam_id] = {
                "id": cam_id,
                "source": source,
                "type": "usb" if isinstance(source, int) else "ip",
                "label": f"Configured Camera {cam_id}",
                "working": False,
            }
        
    def _detect_usb_cameras(self):
        import cv2
        for i in range(5):
            try:
                backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2
                cap = cv2.VideoCapture(i, backend)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if cap.isOpened():
                    ret, _ = cap.read()
                    if ret:
                        cam_id = str(i)
                        self.cameras[cam_id] = {
                            "id": cam_id,
                            "source": i,
                            "type": "usb",
                            "label": f"Camera {i} (USB)",
                            "working": True
                        }
                        logger.info("camera detected: %s", cam_id)
                    cap.release()
            except Exception as e:
                logger.debug("USB camera %d probe failed: %s", i, e)
                try:
                    cap.release()
                except Exception:
                    pass

    def add_camera(self, source, label=None):
        import cv2
        if isinstance(source, str):
            if not source.startswith("http") and not source.startswith("rtsp"):
                raise ValueError("IP camera must start with http or rtsp")
            
            # Simple fix for IP webcam URL
            if source.startswith("http") and source.count('/') == 2 and not source.endswith('/video'):
                source = source.rstrip('/') + "/video"
                
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                raise ValueError("Cannot connect to camera")
            ret, _ = cap.read()
            cap.release()
            
            if not ret:
                raise ValueError("Cannot read from camera")
                
            cam_id = f"ip_{int(time.time())}"
            self.cameras[cam_id] = {
                "id": cam_id,
                "source": source,
                "type": "ip",
                "label": label or f"IP Camera ({source})",
                "working": True
            }
            logger.info("camera detected: %s", cam_id)
            return cam_id
        return None

    def remove_camera(self, cam_id):
        with self.lock:
            if cam_id in self.cameras:
                if self.active_id == cam_id:
                    self.stop_camera(cam_id)
                del self.cameras[cam_id]

    def switch_camera(self, cam_id):
        return self.start_camera(cam_id)

    def start_camera(self, cam_id):
        with self.lock:
            if cam_id not in self.cameras:
                return False
                
            if self.active_id == cam_id and self.active_stream is not None:
                return True
                
            # Stop currently active
            if self.active_id is not None and self.active_id != cam_id:
                if self.active_stream:
                    self.active_stream.stop()
                    self.active_stream = None
                
            source = self.cameras[cam_id]["source"]
            
            # Start new stream
            try:
                self.active_stream = VideoStream(source)
                self.active_id = cam_id
                self.cameras[cam_id]["working"] = True
                logger.info("camera connected: %s", cam_id)
                return True
            except Exception as e:
                logger.error("camera failed to start: %s, error: %s", cam_id, e)
                self.active_stream = None
                self.active_id = None
                self.cameras[cam_id]["working"] = False
                return False

    def stop_camera(self, cam_id=None):
        if cam_id is None:
            cam_id = self.active_id
            
        with self.lock:
            if self.active_id == cam_id:
                if self.active_stream:
                    self.active_stream.stop()
                    self.active_stream = None
                self.active_id = None
                logger.info("camera stopped: %s", str(cam_id))
                
    def list_cameras(self):
        return list(self.cameras.values())
        
    def get_active_frame(self):
        with self.lock:
            if self.active_stream:
                return self.active_stream.get_frame()
        return None
        
    def get_active_raw_frame(self):
        with self.lock:
            if self.active_stream:
                return self.active_stream.get_raw_frame()
        return False, None

cam_manager = CameraManager()
