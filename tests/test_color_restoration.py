
import numpy as np
from algorithms.abstract_algorithm import DataElement
from algorithms.color_restoration import ColorRestoration


def test_local_mean_constant():
    gray = np.full((5, 7), 120, dtype=np.uint8)
    assert np.array_equal(ColorRestoration._local_mean(gray, 9), gray)


def test_gaussian_constant():
    arr = np.full((6, 8, 2), 128.0)
    assert np.allclose(ColorRestoration._gaussian_blur(arr, 1.5), arr)


def test_rgb_chroma_roundtrip():
    img = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [120, 120, 120]]], dtype=np.uint8)
    gray = ColorRestoration._to_gray(img)
    chroma = ColorRestoration._rgb_to_chroma(img)
    result = ColorRestoration._ycbcr_to_rgb(gray, chroma)
    assert np.max(np.abs(result.astype(int) - img.astype(int))) <= 1


def test_apply_preserves_ir_and_markup():
    reference = np.full((10, 10, 3), [80, 120, 160], dtype=np.uint8)
    rgb = np.full((10, 10, 3), 110, dtype=np.uint8)
    ir = np.full((10, 10), 80, dtype=np.uint8)
    markup = [{"x": 1, "y": 2, "width": 3, "height": 4}]
    algorithm = ColorRestoration(reference)
    out_ir, out_rgb = algorithm.apply(DataElement(ir, markup, True), DataElement(rgb, markup, False))
    assert np.array_equal(out_ir.image, ir)
    assert out_ir.markup == markup and out_rgb.markup == markup
    assert out_rgb.image.shape == rgb.shape and out_rgb.image.dtype == np.uint8


def test_parameter_validation():
    reference = np.zeros((4, 4, 3), dtype=np.uint8)
    algorithm = ColorRestoration(reference)
    for params in ({"neighborhood_size": 4}, {"smoothing_sigma": 0}, {"unknown": 1}):
        try:
            algorithm.set_params(**params)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError: {params}")
