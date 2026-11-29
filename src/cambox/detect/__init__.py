"""Detection and tracking: one YOLO detector shared by all cameras, one
ByteTrack instance per camera."""

from cambox.detect.detector import Detections, Detector, Track, Tracker, kind_of

__all__ = ["Detections", "Detector", "Track", "Tracker", "kind_of"]
