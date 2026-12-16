
import numpy as np

from algorithms.abstract_algorithm import DataElement
from algorithms.color_restoration import ColorRestoration


def test_local_histograms_shape():
    gray = np.full((5, 7), 120, dtype=np.uint8)

    hist = ColorRestoration._local_histograms(
        gray, size=9
    )

    assert hist.shape == (5, 7, 8)
    assert np.allclose(hist.sum(axis=2), 1.0)


def test_local_histograms_constant():
    gray = np.full((6, 6), 100, dtype=np.uint8)

    hist = ColorRestoration._local_histograms(
        gray, size=3
    )

    expected_bin = 100 * 8 // 256

    assert np.allclose(
        hist[..., expected_bin], 1.0
    )


def test_local_histograms_different_regions():
    gray = np.zeros((10, 10), dtype=np.uint8)
    gray[:, 5:] = 255

    hist = ColorRestoration._local_histograms(
        gray, size=3
    )

    assert not np.allclose(
        hist[5, 1],
        hist[5, 8],
    )


def test_same_scene_restoration():
    reference = np.zeros(
        (12, 12, 3),
        dtype=np.uint8,
    )

    reference[:, :6] = [30, 80, 200]
    reference[:, 6:] = [200, 80, 30]

    algorithm = ColorRestoration(
        reference_image=reference,
        neighborhood_size=3,
        smoothing_sigma=0.5,
    )

    result = algorithm._apply_to_image(reference)

    assert result.shape == reference.shape
    assert result.dtype == np.uint8

    # Проверяем сохранение различий между
    # цветами в удалённых от границы областях.
    left = result[5, 2]
    right = result[5, 9]

    assert left[2] > left[0]
    assert right[0] > right[2]


def test_ir_and_markup_unchanged():
    reference = np.full(
        (8, 8, 3),
        [80, 120, 160],
        dtype=np.uint8,
    )

    ir_image = np.full(
        (8, 8),
        90,
        dtype=np.uint8,
    )

    markup = [{
        "x": 1,
        "y": 2,
        "width": 3,
        "height": 4,
    }]

    algorithm = ColorRestoration(
        reference,
        neighborhood_size=3,
    )

    ir = DataElement(
        ir_image,
        markup,
        True,
    )

    rgb = DataElement(
        reference,
        markup,
        False,
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    assert np.array_equal(
        new_ir.image,
        ir_image,
    )

    assert new_ir.markup == markup
    assert new_rgb.markup == markup
