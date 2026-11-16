"""Original compressed camera frames, cached once per topic for UI previews."""

import logging
import re
import threading
import time

from fastapi import APIRouter, HTTPException, Response

router = APIRouter(prefix="/camera", tags=["camera"])
logger = logging.getLogger(__name__)


class LatestFrame:
    def __init__(self):
        self.condition = threading.Condition()
        self.sequence = 0
        self.payload = None
        self.content_type = "image/jpeg"
        self.received = 0.0
        self.last_access = time.monotonic()
        self.subscription = None

    def update(self, message):
        fmt = message.format.lower()
        if "jpeg" in fmt or "jpg" in fmt:
            content_type = "image/jpeg"
        elif "png" in fmt:
            content_type = "image/png"
        else:
            return
        payload = bytes(message.data)
        with self.condition:
            self.sequence += 1
            self.payload = payload
            self.content_type = content_type
            self.received = time.monotonic()
            self.condition.notify_all()

    def latest(self, after=0, timeout=1.0):
        deadline = time.monotonic() + timeout
        with self.condition:
            while True:
                now = time.monotonic()
                if self.payload is not None and self.sequence != after and now - self.received < 1.0:
                    return self.payload, self.content_type, self.sequence, now - self.received
                remaining = deadline - now
                if remaining <= 0:
                    return None
                self.condition.wait(remaining)


class CameraCache:
    def __init__(self):
        self.lock = threading.Lock()
        self.frames = {}
        self.thread = None

    def acquire(self, topic):
        if not re.fullmatch(r"/(?:[A-Za-z_][A-Za-z0-9_]*/)*[A-Za-z_][A-Za-z0-9_]*", topic):
            raise HTTPException(400, "Invalid camera topic")
        if not topic.endswith("/compressed"):
            topic += "/compressed"
        with self.lock:
            if topic not in self.frames:
                if len(self.frames) >= 16:
                    raise HTTPException(429, "Too many active camera previews")
                self.frames[topic] = LatestFrame()
            frame = self.frames[topic]
            frame.last_access = time.monotonic()
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._spin, daemon=True, name="camera-preview")
                self.thread.start()
            return frame

    def _spin(self):
        # A private context avoids changing the Navigation cache's ROS context.
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CompressedImage

        context = Context()
        node = executor = None
        try:
            rclpy.init(context=context)
            node = rclpy.create_node("cyclo_camera_preview", context=context)
            executor = SingleThreadedExecutor(context=context)
            executor.add_node(node)
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            while context.ok():
                with self.lock:
                    for topic, frame in list(self.frames.items()):
                        if time.monotonic() - frame.last_access > 30:
                            if frame.subscription is not None:
                                node.destroy_subscription(frame.subscription)
                            del self.frames[topic]
                        elif frame.subscription is None:
                            frame.subscription = node.create_subscription(
                                CompressedImage, topic, frame.update, qos)
                executor.spin_once(timeout_sec=0.02)
        except Exception:
            logger.exception("Camera preview subscriber stopped")
        finally:
            if executor is not None:
                executor.shutdown()
            if node is not None:
                node.destroy_node()
            if context.ok():
                context.shutdown()
            with self.lock:
                for frame in self.frames.values():
                    frame.subscription = None


cache = CameraCache()


@router.get("/preview")
def camera_preview(topic: str, after: int = 0):
    frame = cache.acquire(topic).latest(after)
    if frame is None:
        raise HTTPException(503, "Waiting for a fresh camera frame")
    payload, content_type, sequence, age = frame
    return Response(payload, media_type=content_type, headers={
        "Cache-Control": "no-store",
        "X-Frame-Id": str(sequence),
        "X-Frame-Age-Ms": f"{age * 1000:.1f}",
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Expose-Headers": "X-Frame-Id, X-Frame-Age-Ms",
    })
