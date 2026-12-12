import numpy as np
import pytest

from algorithms import AbstractAlgorithm, DataElement
from algorithms.rayleigh_noise import RayleighNoise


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
        r = RayleighNoise()
        assert r.scale is None  # режим «случайный из диапазона»
        assert r.scale_range == pytest.approx((2.0, 10.0))

    def test_is_subclass_of_abstract(self):
        assert issubclass(RayleighNoise, AbstractAlgorithm)

    def test_custom_name_and_seed(self):
        r = RayleighNoise(name="my_rayleigh", seed=42)
        assert r.name == "my_rayleigh"

    def test_custom_fixed_scale(self):
        r = RayleighNoise(scale=5.0)
        assert r.scale == pytest.approx(5.0)

    def test_params_property_returns_copy(self):
        r = RayleighNoise()
        p = r.params
        p["scale_min"] = 999
        assert r.scale_range[0] != 999

    def test_scale_range_property(self):
        r = RayleighNoise(scale_min=3.0, scale_max=7.0)
        assert r.scale_range == pytest.approx((3.0, 7.0))


class TestClampScale:
    def test_below_min(self):
        r = RayleighNoise()
        assert r._clamp_scale(0.5) == pytest.approx(2.0)

    def test_above_max(self):
        r = RayleighNoise()
        assert r._clamp_scale(100.0) == pytest.approx(10.0)

    def test_inside_range(self):
        r = RayleighNoise()
        assert r._clamp_scale(5.0) == pytest.approx(5.0)

    def test_int_input(self):
        r = RayleighNoise()
        assert r._clamp_scale(5) == pytest.approx(5.0)



class TestSetParams:
    def test_negative_min_raises(self):
        r = RayleighNoise()
        with pytest.raises(ValueError):
            r.set_params(scale_min=-1.0)

    def test_negative_max_raises(self):
        r = RayleighNoise()
        with pytest.raises(ValueError):
            r.set_params(scale_max=0.0)

    def test_min_greater_than_max_raises(self):
        r = RayleighNoise()
        with pytest.raises(ValueError, match="scale_min"):
            r.set_params(scale_min=8.0, scale_max=3.0)

    def test_min_clamped_to_global(self):
        r = RayleighNoise()
        r.set_params(scale_min=0.1)
        assert r.scale_range[0] == pytest.approx(2.0)

    def test_max_clamped_to_global(self):
        r = RayleighNoise()
        r.set_params(scale_max=100.0)
        assert r.scale_range[1] == pytest.approx(10.0)

    def test_fixed_scale_clamped(self):
        r = RayleighNoise()
        r.set_params(scale=999.0)
        assert r.scale == pytest.approx(10.0)

    def test_fixed_scale_negative_raises(self):
        r = RayleighNoise()
        with pytest.raises(ValueError):
            r.set_params(scale=-5.0)

    def test_fixed_scale_not_number_raises(self):
        r = RayleighNoise()
        with pytest.raises(ValueError):
            r.set_params(scale="5")

    def test_returns_self(self):
        r = RayleighNoise()
        assert r.set_params(scale=5.0) is r



class TestSampleScale:
    def test_fixed_scale_returned(self):
        r = RayleighNoise(scale=4.5)
        assert r._sample_scale() == pytest.approx(4.5)

    def test_random_scale_inside_range(self):
        r = RayleighNoise(seed=0)
        for _ in range(100):
            s = r._sample_scale()
            assert 2.0 <= s <= 10.0

    def test_random_scale_varies(self):
        r = RayleighNoise(seed=0)
        samples = [r._sample_scale() for _ in range(20)]
        assert len(set(samples)) > 1

    def test_random_scale_deterministic_by_seed(self):
        r1 = RayleighNoise(seed=7)
        r2 = RayleighNoise(seed=7)
        assert [r1._sample_scale() for _ in range(5)] == [
            r2._sample_scale() for _ in range(5)
        ]


class TestApplyToImage:
    def test_empty_raises(self):
        r = RayleighNoise()
        with pytest.raises(ValueError, match="Пустое"):
            r._apply_to_image(np.zeros((0, 0), np.uint8))

    def test_none_raises(self):
        r = RayleighNoise()
        with pytest.raises(ValueError):
            r._apply_to_image(None)

    def test_bad_ndim_raises(self):
        r = RayleighNoise()
        with pytest.raises(ValueError, match="2D"):
            r._apply_to_image(np.zeros((2, 2, 2, 2), np.uint8))

    def test_uint8_clipped(self):
        r = RayleighNoise(scale=10.0, seed=0)
        img = np.full((50, 50), 250, np.uint8)
        out = r._apply_to_image(img)
        assert out.dtype == np.uint8
        assert out.max() <= 255

    def test_uint8_no_underflow(self):
        # шум Рэлея только положительный → значения не могут уйти ниже 0
        r = RayleighNoise(scale=10.0, seed=0)
        img = np.full((50, 50), 5, np.uint8)
        out = r._apply_to_image(img)
        assert out.min() >= 0

    def test_uint16_clipped(self):
        r = RayleighNoise(scale=10.0, seed=0)
        img = np.full((20, 20), 65500, np.uint16)
        out = r._apply_to_image(img)
        assert out.dtype == np.uint16
        assert out.max() <= 65535

    def test_shape_preserved(self):
        r = RayleighNoise(seed=0)
        img = np.zeros((32, 48), np.uint8)
        out = r._apply_to_image(img)
        assert out.shape == img.shape

    def test_3d_shape_preserved(self):
        r = RayleighNoise(seed=0)
        img = np.zeros((32, 48, 3), np.uint8)
        out = r._apply_to_image(img)
        assert out.shape == img.shape

    def test_input_not_mutated(self):
        r = RayleighNoise(seed=0)
        img = np.full((16, 16), 100, np.uint8)
        img_copy = img.copy()
        r._apply_to_image(img)
        np.testing.assert_array_equal(img, img_copy)

    def test_deterministic_by_seed(self):
        img = np.zeros((32, 32), np.uint8)
        out1 = RayleighNoise(scale=5.0, seed=0)._apply_to_image(img)
        out2 = RayleighNoise(scale=5.0, seed=0)._apply_to_image(img)
        np.testing.assert_array_equal(out1, out2)

    def test_different_seeds_differ(self):
        img = np.zeros((32, 32), np.uint8)
        out1 = RayleighNoise(scale=5.0, seed=0)._apply_to_image(img)
        out2 = RayleighNoise(scale=5.0, seed=42)._apply_to_image(img)
        assert not np.array_equal(out1, out2)



class TestApply:
    def test_returns_two_elements(self, ir_element, rgb_element):
        result = RayleighNoise().apply(ir_element, rgb_element)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert all(isinstance(e, DataElement) for e in result)

    def test_ir_changed(self, ir_element, rgb_element):
        ir_before = ir_element.image.copy()
        RayleighNoise(seed=0).apply(ir_element, rgb_element)
        assert not np.array_equal(ir_element.image, ir_before)

    def test_rgb_untouched(self, ir_element, rgb_element):
        # ключевое требование: шум Рэлея применяется ТОЛЬКО к ИК
        rgb_before = rgb_element.image.copy()
        RayleighNoise(seed=0).apply(ir_element, rgb_element)
        np.testing.assert_array_equal(rgb_element.image, rgb_before)

    def test_markup_preserved(self, ir_element, rgb_element):
        markup_ir = [dict(m) for m in ir_element.markup]
        markup_rgb = [dict(m) for m in rgb_element.markup]
        RayleighNoise().apply(ir_element, rgb_element)
        assert ir_element.markup == markup_ir
        assert rgb_element.markup == markup_rgb

    def test_is_ir_preserved(self, ir_element, rgb_element):
        ir_out, rgb_out = RayleighNoise().apply(ir_element, rgb_element)
        assert ir_out.is_ir is True
        assert rgb_out.is_ir is False

    def test_same_objects_returned_in_place(self, ir_element, rgb_element):
        ir_out, rgb_out = RayleighNoise().apply(ir_element, rgb_element)
        assert ir_out is ir_element
        assert rgb_out is rgb_element

    def test_dtype_preserved(self, ir_element, rgb_element):
        ir_out, rgb_out = RayleighNoise().apply(ir_element, rgb_element)
        assert ir_out.image.dtype == np.uint8
        assert rgb_out.image.dtype == np.uint8

    def test_shape_preserved(self, ir_element, rgb_element):
        ir_out, rgb_out = RayleighNoise().apply(ir_element, rgb_element)
        assert ir_out.image.shape == ir_element.image.shape
        assert rgb_out.image.shape == rgb_element.image.shape



class TestStatisticalBehaviour:
    """Шум Рэлея положительный и несимметричный — проверяем именно это."""

    def test_mean_increases(self):
        # Рэлей определён на [0, +inf) → среднее должно расти, а не стоять на месте
        r = RayleighNoise(scale=10.0, seed=0)
        ir = np.full((400, 400), 100, np.uint8)
        el = DataElement(image=ir, markup=[], is_ir=True)
        rgb = DataElement(image=np.full((400, 400, 3), 100, np.uint8), markup=[], is_ir=False)
        r.apply(el, rgb)
        assert el.image.astype(float).mean() > 100 + 5.0

    def test_noise_is_nonnegative(self):
        # разность out - исходник не может быть отрицательной (до клиппинга)
        r = RayleighNoise(scale=10.0, seed=0)
        ir = np.full((400, 400), 10, np.uint8)  # заведомо далеко от 0 и 255
        el = DataElement(image=ir, markup=[], is_ir=True)
        rgb = DataElement(image=np.zeros((400, 400, 3), np.uint8), markup=[], is_ir=False)
        r.apply(el, rgb)
        diff = el.image.astype(float) - 10
        assert diff.min() >= 0

    def test_rgb_unchanged_statistically(self):
        # RGB вообще не должен меняться — ни среднее, ни std
        r = RayleighNoise(scale=10.0, seed=0)
        rgb_img = np.full((200, 200, 3), 128, np.uint8)
        ir_el = DataElement(image=np.zeros((200, 200), np.uint8), markup=[], is_ir=True)
        rgb_el = DataElement(image=rgb_img, markup=[], is_ir=False)
        r.apply(ir_el, rgb_el)
        assert rgb_el.image.astype(float).mean() == pytest.approx(128.0)
        assert rgb_el.image.astype(float).std() == pytest.approx(0.0)

    def test_larger_scale_gives_larger_mean_shift(self):
        # scale — параметр масштаба Рэлея; чем он больше, тем сильнее сдвиг среднего
        ir = np.full((400, 400), 50, np.uint8)
        el_small = DataElement(image=ir.copy(), markup=[], is_ir=True)
        el_large = DataElement(image=ir.copy(), markup=[], is_ir=True)
        rgb = DataElement(image=np.zeros((400, 400, 3), np.uint8), markup=[], is_ir=False)
        RayleighNoise(scale=2.0, seed=0).apply(el_small, rgb)
        RayleighNoise(scale=10.0, seed=0).apply(el_large, rgb)
        assert el_large.image.astype(float).mean() > el_small.image.astype(float).mean()

    def test_different_seeds_different_noise(self):
        ir = np.zeros((32, 32), np.uint8)
        el1 = DataElement(image=ir.copy(), markup=[], is_ir=True)
        el2 = DataElement(image=ir.copy(), markup=[], is_ir=True)
        rgb = DataElement(image=np.zeros((32, 32, 3), np.uint8), markup=[], is_ir=False)
        RayleighNoise(scale=5.0, seed=0).apply(el1, rgb)
        RayleighNoise(scale=5.0, seed=42).apply(el2, rgb)
        assert not np.array_equal(el1.image, el2.image)

    def test_same_seed_deterministic(self):
        ir = np.zeros((32, 32), np.uint8)
        el1 = DataElement(image=ir.copy(), markup=[], is_ir=True)
        el2 = DataElement(image=ir.copy(), markup=[], is_ir=True)
        rgb = DataElement(image=np.zeros((32, 32, 3), np.uint8), markup=[], is_ir=False)
        RayleighNoise(scale=5.0, seed=7).apply(el1, rgb)
        RayleighNoise(scale=5.0, seed=7).apply(el2, rgb)
        np.testing.assert_array_equal(el1.image, el2.image)

    def test_random_scale_mode_still_works(self):
        # без фиксированного scale шум тоже должен появляться
        r = RayleighNoise(seed=0)
        ir = np.full((100, 100), 50, np.uint8)
        el = DataElement(image=ir, markup=[], is_ir=True)
        rgb = DataElement(image=np.zeros((100, 100, 3), np.uint8), markup=[], is_ir=False)
        r.apply(el, rgb)
        assert not np.array_equal(el.image, ir)


class TestDescribe:
    def test_describe_returns_string(self):
        assert isinstance(RayleighNoise().describe(), str)

    def test_describe_mentions_rayleigh(self):
        assert "Рэлея" in RayleighNoise().describe()

    def test_describe_fixed_scale(self):
        desc = RayleighNoise(scale=5.0).describe()
        assert "фиксированный" in desc
        assert "5.0" in desc

    def test_describe_random_scale(self):
        desc = RayleighNoise().describe()
        assert "2.0" in desc and "10.0" in desc

    def test_repr_contains_name(self):
        r = RayleighNoise(name="ray1")
        assert "ray1" in repr(r)