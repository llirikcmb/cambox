"""Geometry of zones and lines applied to tracks: who is inside which zone,
who crossed which line and in which direction. The alert rules of the brief
(R1-R8) are built on top of these primitives."""

from cambox.rules.lines import Crossing, LineCounter
from cambox.rules.zones import Stay, ZoneOccupancy

__all__ = ["Crossing", "LineCounter", "Stay", "ZoneOccupancy"]
