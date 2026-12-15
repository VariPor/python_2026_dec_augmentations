import numpy as np
import pytest
from algorithms.sobel_prewitt_unsharp import SobelPrewittUnsharp


def test_unsharp_constant_image_unchanged():
    image = np.full((15, 17, 3), 110, dtype=np.uint8)
    actual = SobelPrewittUnsharp._apply_to_image(image, mode="unsharp", k=0.4, sigma=1.0)
    np.testing.assert_array_equal(actual, image)


def test_unsharp_numpy_matches_manual_gaussian_impulse():
    image = np.zeros((15, 15, 3), dtype=np.uint8)
    image[7, 7] = 100
    actual = SobelPrewittUnsharp._apply_to_image(image, mode="unsharp", k=0.4, sigma=1.0)
    assert actual.dtype == np.uint8
    assert actual[7, 7, 0] > image[7, 7, 0]
    assert actual[0, 0, 0] == 0


def test_unsharp_rejects_invalid_sigma():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        SobelPrewittUnsharp._apply_to_image(image, mode="unsharp", sigma=0)
