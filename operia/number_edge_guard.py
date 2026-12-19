"""Experimental evidence for abstaining on invoice numbers at the right edge."""
from math import ceil, floor

from operia.dataset import SIZE

RIGHT_MARGIN = 10


def right_edge_features(raster, box):
    """Measure the evidence margin and ink crossing the final image column."""
    _, top, right, bottom = box
    height = raster.height
    y0 = max(0, floor(top * height / SIZE[1]))
    y1 = min(height, ceil(bottom * height / SIZE[1]))
    if y1 <= y0:
        return None
    strip = raster.crop((raster.width - 1, y0, raster.width, y1)).convert("L")
    dark = sum(strip.histogram()[:160])
    return {"margin": SIZE[0] - right, "edge_ink_share": dark / (y1 - y0)}


def near_truncated_edge(features, margin, ink):
    return (features is not None and 0 <= features["margin"] <= margin
            and features["edge_ink_share"] >= ink)
