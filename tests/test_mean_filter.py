import numpy as np
import pytest

from algorithms import AbstractAlgorithm, DataElement
from algorithms.mean_filter import MeanFilter


def _make_markup_small_and_large():
    """Мелкий bbox (10×10) и крупный (40×40) — для проверки, что разметка не трогается."""
    return [
        {
            "image_n": 0,
            "track_id": 1,
            "class_id": 0,
            "x": 5,
            "y": 5,
            "width": 10,
            "height": 10,
            "is_occlured": False,
            "is_truncated": False,
        },
        {
            "image_n": 0,
            "track_id": 2,
            "class_id": 1,
            "x": 20,
            "y": 15,
            "width": 40,
            "height": 40,
            "is_occlured": False,
            "is_truncated": False,
        },
    ]


@pytest.fixture
def gray_image():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(64, 64), dtype=np.uint8)


@pytest.fixture
def rgb_image():
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)


@pytest.fixture
def uint16_image():
    rng = np.random.default_rng(3)
    return rng.integers(0, 65536, size=(16, 16), dtype=np.uint16)


@pytest.fixture
def float_image():
    rng = np.random.default_rng(2)
    return rng.random((16, 16), dtype=np.float32)


@pytest.fixture
def ir_element(gray_image):
    return DataElement(image=gray_image, markup=_make_markup_small_and_large(), is_ir=True)


@pytest.fixture
def rgb_element(rgb_image):
    return DataElement(image=rgb_image, markup=_make_markup_small_and_large(), is_ir=False)


class TestInit:
    def test_default_params(self):
        m = MeanFilter()
        assert m.max_std == pytest.approx(30.0)
        assert m.kernel_size == 3

    def test_is_subclass_of_abstract(self):
        assert issubclass(MeanFilter, AbstractAlgorithm)

    def test_custom_name_and_seed(self):
        m = MeanFilter(name="my_mean", seed=42)
        assert m.name == "my_mean"

    def test_custom_max_std(self):
        m = MeanFilter(max_std=10.0)
        assert m.max_std == pytest.approx(10.0)

    def test_params_property_returns_copy(self):
        m = MeanFilter()
        p = m.params
        p["max_std"] = 999
        assert m.max_std != 999


class TestSetParams:
    def test_negative_max_std_raises(self):
        m = MeanFilter()
        with pytest.raises(ValueError):
            m.set_params(max_std=-1.0)

    def test_zero_max_std_allowed(self):
        m = MeanFilter()
        m.set_params(max_std=0.0)
        assert m.max_std == pytest.approx(0.0)

    def test_returns_self(self):
        m = MeanFilter()
        assert m.set_params(max_std=10.0) is m


class TestIsWeakNoise:
    def test_uniform_image_is_weak(self):
        m = MeanFilter(max_std=30.0)
        img = np.full((32, 32), 100, np.uint8)
        assert m._is_weak_noise(img)

    def test_noisy_image_is_not_weak(self):
        m = MeanFilter(max_std=5.0)
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        assert not m._is_weak_noise(img)

    def test_threshold_boundary(self):
        m = MeanFilter(max_std=10.0)
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, size=(200, 200), dtype=np.uint8)
        std = float(np.std(img))
        m.set_params(max_std=std)
        assert m._is_weak_noise(img)


class TestApplyToImage:
    def test_empty_raises(self):
        m = MeanFilter()
        with pytest.raises(ValueError, match="Пустое"):
            m._apply_to_image(np.zeros((0, 0), np.uint8))

    def test_none_raises(self):
        m = MeanFilter()
        with pytest.raises(ValueError):
            m._apply_to_image(None)

    def test_bad_ndim_raises(self):
        m = MeanFilter()
        with pytest.raises(ValueError, match="2D"):
            m._apply_to_image(np.zeros((2, 2, 2, 2), np.uint8))

    def test_strong_noise_returns_original(self):
        m = MeanFilter(max_std=1.0)
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        out = m._apply_to_image(img)
        np.testing.assert_array_equal(out, img)

    def test_weak_noise_is_smoothed(self):
        m = MeanFilter(max_std=255.0)
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        out = m._apply_to_image(img)
        assert np.std(out) < np.std(img)

    def test_uniform_image_unchanged(self):
        m = MeanFilter(max_std=255.0)
        img = np.full((32, 32), 100, np.uint8)
        out = m._apply_to_image(img)
        np.testing.assert_array_equal(out, img)

    def test_shape_preserved(self):
        m = MeanFilter(max_std=255.0)
        img = np.zeros((32, 48), np.uint8)
        out = m._apply_to_image(img)
        assert out.shape == img.shape

    def test_3d_shape_preserved(self):
        m = MeanFilter(max_std=255.0)
        img = np.zeros((32, 48, 3), np.uint8)
        out = m._apply_to_image(img)
        assert out.shape == img.shape

    def test_uint8_dtype_and_clipped(self):
        m = MeanFilter(max_std=255.0)
        img = np.full((32, 32), 255, np.uint8)
        out = m._apply_to_image(img)
        assert out.dtype == np.uint8
        assert out.min() >= 0 and out.max() <= 255

    def test_uint16_dtype_preserved(self, uint16_image):
        m = MeanFilter(max_std=1e9)
        out = m._apply_to_image(uint16_image)
        assert out.dtype == np.uint16
        assert out.min() >= 0 and out.max() <= 65535

    def test_float_dtype_preserved(self, float_image):
        m = MeanFilter(max_std=1e9)
        out = m._apply_to_image(float_image)
        assert out.dtype == np.float32

    def test_input_not_mutated(self):
        m = MeanFilter(max_std=255.0)
        img = np.full((16, 16), 100, np.uint8)
        img_copy = img.copy()
        m._apply_to_image(img)
        np.testing.assert_array_equal(img, img_copy)

    def test_deterministic(self):
        m = MeanFilter(max_std=255.0)
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
        out1 = m._apply_to_image(img)
        out2 = m._apply_to_image(img)
        np.testing.assert_array_equal(out1, out2)

    def test_box_filter_values(self):
        m = MeanFilter(max_std=1e9)
        img = np.array(
            [
                [1, 1, 1],
                [1, 9, 1],
                [1, 1, 1],
            ],
            dtype=np.uint8,
        )
        out = m._apply_to_image(img)
        expected_mean = (1 * 8 + 9) / 9.0 
        assert out[1, 1] == pytest.approx(expected_mean, abs=1)


class TestApply:
    def test_returns_two_elements(self, ir_element, rgb_element):
        result = MeanFilter(max_std=255.0).apply(ir_element, rgb_element)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert all(isinstance(e, DataElement) for e in result)

    def test_ir_changed(self, ir_element, rgb_element):
        ir_before = ir_element.image.copy()
        MeanFilter(max_std=255.0).apply(ir_element, rgb_element)
        assert not np.array_equal(ir_element.image, ir_before)

    def test_rgb_changed(self, ir_element, rgb_element):
        rgb_before = rgb_element.image.copy()
        MeanFilter(max_std=255.0).apply(ir_element, rgb_element)
        assert not np.array_equal(rgb_element.image, rgb_before)

    def test_both_channels_smoothed(self, ir_element, rgb_element):
        ir_std_before = float(np.std(ir_element.image))
        rgb_std_before = float(np.std(rgb_element.image))
        MeanFilter(max_std=255.0).apply(ir_element, rgb_element)
        assert np.std(ir_element.image) < ir_std_before
        assert np.std(rgb_element.image) < rgb_std_before

    def test_markup_preserved(self, ir_element, rgb_element):
        markup_ir = [dict(m) for m in ir_element.markup]
        markup_rgb = [dict(m) for m in rgb_element.markup]
        MeanFilter(max_std=255.0).apply(ir_element, rgb_element)
        assert ir_element.markup == markup_ir
        assert rgb_element.markup == markup_rgb

    def test_is_ir_preserved(self, ir_element, rgb_element):
        ir_out, rgb_out = MeanFilter(max_std=255.0).apply(ir_element, rgb_element)
        assert ir_out.is_ir is True
        assert rgb_out.is_ir is False

    def test_same_objects_returned_in_place(self, ir_element, rgb_element):
        ir_out, rgb_out = MeanFilter(max_std=255.0).apply(ir_element, rgb_element)
        assert ir_out is ir_element
        assert rgb_out is rgb_element

    def test_dtype_preserved(self, ir_element, rgb_element):
        ir_out, rgb_out = MeanFilter(max_std=255.0).apply(ir_element, rgb_element)
        assert ir_out.image.dtype == np.uint8
        assert rgb_out.image.dtype == np.uint8

    def test_shape_preserved(self, ir_element, rgb_element):
        ir_out, rgb_out = MeanFilter(max_std=255.0).apply(ir_element, rgb_element)
        assert ir_out.image.shape == ir_element.image.shape
        assert rgb_out.image.shape == rgb_element.image.shape

    def test_strong_noise_skips_both(self, ir_element, rgb_element):
        m = MeanFilter(max_std=1.0)
        ir_before = ir_element.image.copy()
        rgb_before = rgb_element.image.copy()
        m.apply(ir_element, rgb_element)
        np.testing.assert_array_equal(ir_element.image, ir_before)
        np.testing.assert_array_equal(rgb_element.image, rgb_before)


class TestStatisticalBehaviour:
    """Усредняющий фильтр — это low-pass; проверяем, что он именно сглаживает."""

    def test_std_decreases_on_noisy_image(self):
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
        el = DataElement(image=img, markup=[], is_ir=True)
        rgb = DataElement(image=img.copy(), markup=[], is_ir=False)
        MeanFilter(max_std=255.0).apply(el, rgb)
        assert np.std(el.image) < np.std(img)

    def test_mean_preserved_approximately(self):
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
        el = DataElement(image=img, markup=[], is_ir=True)
        rgb = DataElement(image=img.copy(), markup=[], is_ir=False)
        MeanFilter(max_std=255.0).apply(el, rgb)
        assert float(el.image.mean()) == pytest.approx(float(img.mean()), abs=2.0)

    def test_impulse_smoothed(self):
        img = np.zeros((15, 15), np.uint8)
        img[7, 7] = 255
        el = DataElement(image=img, markup=[], is_ir=True)
        rgb = DataElement(image=img.copy(), markup=[], is_ir=False)
        MeanFilter(max_std=255.0).apply(el, rgb)
        assert el.image[7, 7] < 50

    def test_small_object_blurred(self):
        img = np.zeros((32, 32), np.uint8)
        img[10:12, 10:12] = 255  # объект 2×2
        el = DataElement(image=img, markup=[], is_ir=True)
        rgb = DataElement(image=img.copy(), markup=[], is_ir=False)
        MeanFilter(max_std=255.0).apply(el, rgb)
        assert el.image[10, 10] < 255

    def test_rgb_channels_processed_independently(self):
        img = np.zeros((32, 32, 3), np.uint8)
        img[..., 0] = 255  # только красный
        el = DataElement(image=np.zeros((32, 32), np.uint8), markup=[], is_ir=True)
        rgb = DataElement(image=img, markup=[], is_ir=False)
        MeanFilter(max_std=255.0).apply(el, rgb)
        # зелёный и синий остались нулевыми
        assert rgb.image[..., 1].max() == 0
        assert rgb.image[..., 2].max() == 0


class TestDescribe:
    def test_describe_returns_string(self):
        assert isinstance(MeanFilter().describe(), str)

    def test_describe_mentions_mean(self):
        assert "Усредняющий" in MeanFilter().describe()

    def test_describe_mentions_kernel_size(self):
        assert "3x3" in MeanFilter().describe()

    def test_describe_mentions_both_channels(self):
        desc = MeanFilter().describe()
        assert "RGB" in desc and "ИК" in desc

    def test_describe_mentions_max_std(self):
        assert "30.0" in MeanFilter().describe()

    def test_repr_contains_name(self):
        m = MeanFilter(name="mean1")
        assert "mean1" in repr(m)