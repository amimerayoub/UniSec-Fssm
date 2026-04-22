import cv2
import time
import threading
import logging

logger = logging.getLogger("unisec.video_stream")

class VideoStream:
    def __init__(self, source):
        self.source = source
        if isinstance(source, str):
            # IP camera
            if source.count('/') == 2 and not source.endswith('/video'):
                source = source.rstrip('/') + "/video"
            self.cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        else:
            # USB camera
            self.cap = cv2.VideoCapture(source)
            
        self.ret, self.frame = self.cap.read()
        self.running = True
        self.lock = threading.Lock()
        
        # Start background thread to continuously read frames
        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                logger.warning(f"Failed to read frame from {self.source}, reconnecting...")
                self.cap.release()
                time.sleep(1)
                
                # Auto-reconnect
                if isinstance(self.source, str):
                    self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
                else:
                    self.cap = cv2.VideoCapture(self.source)
                continue
                
            # Allow for extension methods (AI processing, tracking, etc)
            frame = self.process_frame(frame)
                
            with self.lock:
                self.ret = ret
                self.frame = frame
                
            # Frame rate control (~30 FPS)
            time.sleep(0.03)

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
        if self.cap:
            self.cap.release()
