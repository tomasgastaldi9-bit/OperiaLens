from operia.date_reread import crop_bounds
from operia.number_crop_margin_benchmark import choose_margin, reference_fraction


def test_horizontal_margin_adds_room_without_changing_vertical_context():
    size = (760, 510)
    box = [100, 50, 150, 70]
    assert crop_bounds(size, box) == (97, 47, 153, 73)
    assert crop_bounds(size, box, horizontal_margin=.70) == (86, 47, 164, 73)
    assert crop_bounds(size, [3, 50, 755, 70], horizontal_margin=.70) == (0, 47, 760, 73)


def test_reference_fraction_compares_original_page_coordinates():
    region = [100, 50, 160, 70]
    size = (380, 255)
    assert reference_fraction((50, 25, 80, 35), region, size) == 1
    assert reference_fraction((55, 25, 80, 35), region, size) == 5 / 6


def test_development_selection_needs_improvement_without_errors():
    metrics = {
        "0.15": {"gains": 2, "new_errors": 0},
        "0.4": {"gains": 4, "new_errors": 0},
        "0.7": {"gains": 4, "new_errors": 0},
    }
    assert choose_margin(metrics) == .4
    metrics["0.4"]["new_errors"] = 1
    assert choose_margin(metrics) == .7
    metrics["0.7"]["gains"] = 2
    assert choose_margin(metrics) == .15
