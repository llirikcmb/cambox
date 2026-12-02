"""Geometry of zones and lines applied to tracks (who is inside which zone,
who crossed which line and in which direction) and the alert rules R1-R8
built on top of them."""

from cambox.rules.alerts import Alert, Episode, ZoneRule, fmt_duration
from cambox.rules.lines import Crossing, LineCounter
from cambox.rules.median import RollingMedian
from cambox.rules.zones import FaceMemory, Headcounts, Stay, ZoneOccupancy

__all__ = [
    "Alert",
    "Crossing",
    "Episode",
    "FaceMemory",
    "Headcounts",
    "LineCounter",
    "RollingMedian",
    "Stay",
    "ZoneOccupancy",
    "ZoneRule",
    "fmt_duration",
]
