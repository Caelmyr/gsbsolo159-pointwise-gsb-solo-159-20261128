"""Reuse an actually saved pale island and its bright native detector positions."""
import numpy as np

from .spatial import read_polygon
from .values import InputError, integer, mapping, sequence, value_range


def saved_pale_finding(frame, params):
    """Rebuild the adopted pale island mask and its saved bright native positions."""
    raw = params.get("pale_finding")
    if raw is None:
        return None
    reference = mapping(raw, "Saved pale island finding")
    if reference.get("grid") != list(frame.shape):
        raise InputError("Choose pale island images already on the same original detector grid.")
    scale = value_range(reference.get("scale_mm"), "Saved pale island pixel spacing", .001, 10)
    if abs(scale / frame.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use the same millimetres per pixel as the saved pale island.")
    if reference.get("orientation") != frame.metadata.orientation:
        raise InputError("Choose a pale island recorded with the same image orientation.")
    h, w = frame.shape
    island = np.zeros(frame.shape, dtype=bool)
    for span in sequence(reference.get("spans"), "Saved pale island rows", 1, 35000):
        y, a, b = sequence(span, "Pale island span", 3, 3)
        y = integer(y, "Pale island row", 0, h - 1)
        a = integer(a, "Pale island start column", 0, w - 1)
        b = integer(b, "Pale island end column", a, w - 1)
        island[y, a:b + 1] = True
    bright = np.zeros(frame.shape, dtype=bool)
    for point in sequence(reference.get("bright_positions"), "Saved bright pale positions", 1, 35000):
        x, y = sequence(point, "Bright pale position", 2, 2)
        x = integer(x, "Bright pale column", 0, w - 1)
        y = integer(y, "Bright pale row", 0, h - 1)
        if not island[y, x]:
            raise InputError("Every saved bright pale position must lie inside its pale island.")
        bright[y, x] = True
    outline, selected = read_polygon(reference.get("points"), frame.shape)
    return {
        "island": island, "bright": bright, "outline": outline, "selected": selected,
        "patch": reference.get("patch"),
    }
