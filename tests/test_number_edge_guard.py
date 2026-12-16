from PIL import Image, ImageDraw

from operia.number_edge_benchmark import calibrate
from operia.number_edge_guard import near_truncated_edge, right_edge_features


def test_edge_ink_separates_clipped_stroke_from_complete_number_with_same_margin():
    raster = Image.new("L", (760, 510), 255)
    box = [700, 100, 758, 112]
    assert not near_truncated_edge(right_edge_features(raster, box), 5, .1)
    ImageDraw.Draw(raster).line((759, 103, 759, 109), fill=0)
    assert near_truncated_edge(right_edge_features(raster, box), 5, .1)
    assert not near_truncated_edge(right_edge_features(raster, [700, 80, 758, 95]), 5, .1)
    assert not near_truncated_edge(right_edge_features(raster, [700, 100, 752, 112]), 5, .1)


def test_calibration_preserves_complete_numbers():
    row = dict(confirmed=True, status="ok", confidence=.6, local_confidence=None, raw_exact=True,
               grounded=True, prefix_error=False, reference_clipped=False)
    good = dict(row, edge={"margin": 2, "edge_ink_share": .08})
    clipped = dict(row, raw_exact=False, grounded=False, prefix_error=True, reference_clipped=True,
                   edge={"margin": 2, "edge_ink_share": .25})
    result = calibrate([good, clipped])
    assert result["metrics"]["correct_lost"] == 0
    assert result["metrics"]["prefix_errors_blocked"] == 1
