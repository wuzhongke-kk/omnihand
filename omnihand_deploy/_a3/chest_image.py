"""D457 raw-first RGB subscription and source-stamped HEVC decoding.

Standalone module shared (byte-for-byte) with the ADU collector and PI05 patch.
No ROS, codec or numpy import is needed until the corresponding path is used.
Selection is fixed after startup: a recording never silently mixes raw and HEVC.
"""
from __future__ import annotations

from fractions import Fraction
import queue
import re
import threading
import time
from types import SimpleNamespace

RGB_TOPIC = "/hal/chest_front_d457_camera/rgb"
STREAM_TOPIC = "/hal/chest_front_d457_camera/stream"


def source_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def source_monotonic(stamp_ns, wall_ns, mono_ns):
    age = wall_ns - stamp_ns
    if stamp_ns <= 0 or not -20_000_000 <= age <= 2_000_000_000:
        raise ValueError("camera source timestamp is missing or outside ADU system time")
    return mono_ns + stamp_ns - wall_ns


def hevc_nal_types(data):
    return [(part[0] >> 1) & 63 for part in re.split(b"\x00\x00\x00?\x01", data)[1:] if part]


class VideoDecoder:
    def __init__(self):
        import av
        self.av = av
        self.codec = av.CodecContext.create("hevc", "r")
        self.codec.thread_count = 1
        self.started = False
        self.previous = 0
        self.pending = {}
        self.skipped = 0

    def decode(self, msg, received):
        if msg.format.lower() not in ("h265", "hevc"):
            raise ValueError(f"unsupported chest video codec: {msg.format}")
        stamp = source_ns(msg.timestamp)
        source_monotonic(stamp, received[1], received[0])
        if stamp <= self.previous:
            raise ValueError("video source timestamps did not advance")
        if self.started and stamp - self.previous > 50_000_000:
            raise ValueError("HEVC source gap exceeds 50 ms; possible packet loss")
        self.previous = stamp
        data = bytes(msg.data)
        types = hevc_nal_types(data)
        if not types:
            raise ValueError("expected Annex B HEVC packets")
        if not self.started:
            if not (any(16 <= t <= 23 for t in types) and {32, 33, 34}.issubset(types)):
                self.skipped += 1
                return []
            self.started = True
        packet = self.av.Packet(data)
        packet.pts = packet.dts = stamp
        packet.time_base = Fraction(1, 1_000_000_000)
        self.pending[stamp] = (received, msg.frame_id)
        if len(self.pending) > 32:
            raise RuntimeError("HEVC decoder buffered too many frames")
        output = []
        for frame in self.codec.decode(packet):
            if frame.pts is None or frame.time_base is None:
                raise ValueError("decoded frame lost its source timestamp")
            pts = round(frame.pts * frame.time_base * 1_000_000_000)
            if pts not in self.pending:
                raise ValueError("decoded frame has an unknown source timestamp")
            (mono, wall), frame_id = self.pending.pop(pts)
            rgb = frame.to_ndarray(format="rgb24")
            image = SimpleNamespace(height=frame.height, width=frame.width,
                step=frame.width * 3, encoding="rgb8", is_bigendian=0, data=rgb.tobytes(),
                header=SimpleNamespace(frame_id=frame_id, stamp=SimpleNamespace(
                    sec=pts // 1_000_000_000, nanosec=pts % 1_000_000_000)))
            output.append((image, {"camera_transport": "h265", "camera_topic": STREAM_TOPIC,
                "source_kind": "compressed_video_timestamp", "receive_mono_ns": mono,
                "receive_wall_ns": wall, "decode_done_mono_ns": time.monotonic_ns(),
                "source_lossy": True, "pre_keyframe_packets_skipped": self.skipped}))
        return output


class ChestCamera:
    """Subscribe only; never publishes camera or robot commands.

    callback(image, metadata) receives raw Image or an equivalent decoded image.
    check() must be called by the owner so background failures cannot be hidden.
    """
    def __init__(self, node, callback, *, mode="auto", raw_topic=RGB_TOPIC,
                 raw_timeout=3.0, queue_size=32, packet_callback=None):
        from sensor_msgs.msg import Image
        from rclpy.qos import qos_profile_sensor_data
        from rclpy.event_handler import SubscriptionEventCallbacks
        if mode not in ("auto", "raw", "stream") or raw_timeout <= 0:
            raise ValueError("invalid chest image source/timeout")
        self.node, self.callback = node, callback
        self.packet_callback = packet_callback
        self.mode, self.raw_topic, self.raw_timeout = mode, raw_topic, raw_timeout
        self.selected = None
        self.started_at = time.monotonic()
        self.last_frame = None
        self.error = None
        self.received = self.decoded = self.skipped = 0
        self.stopped = False
        self.lock = threading.Lock()
        self.pending = queue.Queue(maxsize=queue_size)
        self.thread = self.decoder = self.stream_sub = None
        self.raw_sub = node.create_subscription(Image, raw_topic, self._raw, qos_profile_sensor_data,
            event_callbacks=SubscriptionEventCallbacks(message_lost=self._lost))
        self.timer = node.create_timer(.1, self._tick)
        if mode == "stream":
            self._activate_stream()

    def _raw(self, msg, info=None):
        with self.lock:
            if self.stopped or self.selected == "stream" or self.mode == "stream":
                return
            if self.selected is None:
                self.selected = "raw"
                self.node.get_logger().info(f"chest RGB selected raw: {self.raw_topic}")
        try:
            self.callback(msg, {"camera_transport": "raw", "camera_topic": self.raw_topic,
                "source_kind": "ros_header", "receive_mono_ns": time.monotonic_ns(),
                "receive_wall_ns": time.time_ns(), "source_lossy": False,
                "dds_source_ns": getattr(info, "source_timestamp", 0),
                "dds_received_ns": getattr(info, "received_timestamp", 0)})
            self.received += 1
            self.decoded += 1
            self.last_frame = time.monotonic()
        except Exception as exc:
            self.error = exc

    def _tick(self):
        if (not self.stopped and self.mode == "auto" and self.selected is None
                and time.monotonic() - self.started_at >= self.raw_timeout):
            self._activate_stream()

    def _activate_stream(self):
        with self.lock:
            if self.selected is not None:
                return
            self.selected = "stream"
        try:
            from foxglove_msgs.msg import CompressedVideo
            from rclpy.qos import qos_profile_sensor_data
            from rclpy.event_handler import SubscriptionEventCallbacks
            if self.packet_callback is None:
                self.decoder = VideoDecoder()
                self.thread = threading.Thread(target=self._decode, name="chest-hevc", daemon=True)
                self.thread.start()
            self.stream_sub = self.node.create_subscription(
                CompressedVideo, STREAM_TOPIC, self._stream, qos_profile_sensor_data,
                event_callbacks=SubscriptionEventCallbacks(message_lost=self._lost))
            self.node.get_logger().warning(
                f"chest RGB selected stream: {STREAM_TOPIC}; raw timeout={self.raw_timeout}s, "
                "H.265 source is lossy; preserving video source timestamps")
        except Exception as exc:
            self.error = RuntimeError(f"chest stream fallback unavailable: {exc}; "
                "install av and source foxglove_msgs/local_setup.bash")

    def _stream(self, msg):
        if self.stopped or self.error:
            return
        try:
            received = (time.monotonic_ns(), time.time_ns())
            if self.packet_callback is not None:
                self.packet_callback(msg, received)
            else:
                self.pending.put_nowait((msg, received))
            self.received += 1
        except queue.Full:
            self.error = RuntimeError("chest video queue overflow; refusing silent packet loss")
        except Exception as exc:
            self.error = exc

    def _lost(self, event):
        self.error = RuntimeError(f"DDS reported chest image loss: {event.total_count_change}")

    def _decode(self):
        try:
            while True:
                item = self.pending.get()
                if item is None:
                    return
                if self.error:
                    continue
                for image, meta in self.decoder.decode(*item):
                    self.callback(image, meta)
                    self.decoded += 1
                    self.last_frame = time.monotonic()
                self.skipped = self.decoder.skipped
        except Exception as exc:
            self.error = exc

    def check(self):
        if self.error:
            raise RuntimeError(f"chest camera failed: {self.error}") from self.error

    def diagnostics(self):
        return {"requested": self.mode, "selected": self.selected,
            "topic": STREAM_TOPIC if self.selected == "stream" else self.raw_topic,
            "packets_received": self.received, "frames_decoded": self.decoded,
            "pre_keyframe_packets_skipped": self.skipped,
            "source_lossy": self.selected == "stream"}

    def close(self):
        self.stopped = True
        self.node.destroy_timer(self.timer)
        for sub in (self.raw_sub, self.stream_sub):
            if sub is not None:
                self.node.destroy_subscription(sub)
        if self.thread is not None and self.thread.is_alive():
            self.pending.put(None, timeout=5)
            self.thread.join(timeout=10)
            if self.thread.is_alive():
                raise TimeoutError("chest decoder did not drain")
        self.check()
        if self.selected == "stream" and self.decoder is not None:
            if self.decoder.pending or self.received != self.decoded + self.skipped:
                raise RuntimeError("accepted video packets were not fully decoded at shutdown")
