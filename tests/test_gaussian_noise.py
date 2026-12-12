import numpy as np
import pytest

from algorithms import AbstractAlgorithm, DataElement
from algorithms.gaussian_noise import GaussianNoise


# ---------------------------------------------------------------- fixtures
def _make_markup_small_and_large():
    """Мелкий bbox (10×10=100 < 400) и крупный (40×40=1600 > 400)."""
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
def float_image():
    rng = np.random.default_rng(2)
    return rng.random((16, 16), dtype=np.float32)


@pytest.fixture
def uint16_image():
    rng = np.random.default_rng(3)
    return rng.integers(0, 65536, size=(16, 16), dtype=np.uint16)


@pytest.fixture
def ir_element(gray_image):
    return DataElement(image=gray_image, markup=_make_markup_small_and_large(), is_ir=True)


@pytest.fixture
def rgb_element(rgb_image):
    return DataElement(image=rgb_image, markup=_make_markup_small_and_large(), is_ir=False)


class TestInit:
    def test_default_params(self):
        g = GaussianNoise()
        assert g.sigma_rgb == pytest.approx(3)
        assert g.sigma_ir_frac == pytest.approx(0.01)

    def test_is_subclass_of_abstract(self):
        assert issubclass(GaussianNoise, AbstractAlgorithm)

    def test_custom_name_and_seed(self):
        g = GaussianNoise(name="my_noise", seed=42)
        assert g.name == "my_noise"

    def test_custom_sigma_rgb(self):
        g = GaussianNoise(sigma_rgb=5.0)
        assert g.sigma_rgb == pytest.approx(5.0)

    def test_custom_sigma_ir_frac(self):
        g = GaussianNoise(sigma_ir_frac=0.05)
        assert g.sigma_ir_frac == pytest.approx(0.05)

    def test_params_property_returns_copy(self):
        g = GaussianNoise()
        p = g.params
        p["sigma_rgb"] = 999
        assert g.sigma_rgb != 999

    def test_default_small_obj_area(self):
        g = GaussianNoise()
        assert g.get_param("small_obj_area", None) == 400

    def test_default_small_obj_boost(self):
        g = GaussianNoise()
        assert g.get_param("small_obj_boost", None) == pytest.approx(2.0)


# ---------------------------------------------------------------- helpers
class TestDtypeRange:
    def test_uint8(self):
        assert GaussianNoise._dtype_range(np.zeros((4, 4), np.uint8)) == 255.0

    def test_uint16(self):
        assert GaussianNoise._dtype_range(np.zeros((4, 4), np.uint16)) == 65535.0

    def test_float_range_uses_actual_range(self):
        arr = np.array([[0.1, 0.9]], dtype=np.float32)
        assert GaussianNoise._dtype_range(arr) == pytest.approx(0.8, abs=1e-6)

    def test_float_constant_falls_back_to_one(self):
        arr = np.full((4, 4), 0.5, dtype=np.float32)
        assert GaussianNoise._dtype_range(arr) == pytest.approx(1.0)


class TestSigmaMap:
    def test_no_small_objects_no_boost(self):
        g = GaussianNoise(small_obj_boost=2.0)
        img = np.zeros((50, 50, 3), np.uint8)
        markup = [{"x": 0, "y": 0, "width": 40, "height": 40}]
        m = g._sigma_map(img, base_sigma=3.15, markup=markup)
        assert np.allclose(m, 3.15)

    def test_small_object_boosted(self):
        g = GaussianNoise(small_obj_boost=2.0, small_obj_area=400)
        img = np.zeros((50, 50, 3), np.uint8)
        markup = [{"x": 5, "y": 5, "width": 10, "height": 10}]
        m = g._sigma_map(img, base_sigma=3.15, markup=markup)
        # внутри мелкого bbox
        assert m[7:13, 7:13].mean() == pytest.approx(6.3, rel=1e-3)
        # снаружи
        assert m[0:3, 0:3].mean() == pytest.approx(3.15, rel=1e-3)

    def test_boost_disabled_when_le_one(self):
        g = GaussianNoise(small_obj_boost=1.0)
        img = np.zeros((50, 50, 3), np.uint8)
        markup = [{"x": 5, "y": 5, "width": 10, "height": 10}]
        m = g._sigma_map(img, base_sigma=3.15, markup=markup)
        assert np.allclose(m, 3.15)

    def test_bbox_clipped_to_image(self):
        g = GaussianNoise(small_obj_boost=2.0, small_obj_area=10000)
        img = np.zeros((20, 20, 3), np.uint8)
        # bbox выходит за границы
        markup = [{"x": -5, "y": -5, "width": 10, "height": 10}]
        m = g._sigma_map(img, base_sigma=1.0, markup=markup)
        # должно работать без исключений, часть bbox попала в кадр
        assert m[0:5, 0:5].mean() > 1.0

    def test_zero_size_bbox_skipped(self):
        g = GaussianNoise(small_obj_boost=2.0, small_obj_area=10000)
        img = np.zeros((20, 20, 3), np.uint8)
        markup = [{"x": 5, "y": 5, "width": 0, "height": 0}]
        m = g._sigma_map(img, base_sigma=1.0, markup=markup)
        assert np.allclose(m, 1.0)

    def test_empty_markup(self):
        g = GaussianNoise()
        img = np.zeros((10, 10, 3), np.uint8)
        m = g._sigma_map(img, base_sigma=2.5, markup=[])
        assert np.allclose(m, 2.5)


class TestAddNoise:
    def test_uint8_clipped(self):
        g = GaussianNoise()
        img = np.full((20, 20), 250, np.uint8)
        sigma_map = np.full((20, 20), 10.0, np.float32)
        spatial = np.ones((20, 20), np.float32) * 5.0  # сильный положительный шум
        out = g._add_noise(img, sigma_map, spatial)
        assert out.dtype == np.uint8
        assert out.max() <= 255

    def test_uint16_clipped(self):
        g = GaussianNoise()
        img = np.full((10, 10), 65000, np.uint16)
        sigma_map = np.full((10, 10), 1000.0, np.float32)
        spatial = np.ones((10, 10), np.float32) * 5.0
        out = g._add_noise(img, sigma_map, spatial)
        assert out.dtype == np.uint16
        assert out.max() <= 65535

    def test_float_dtype_preserved(self):
        g = GaussianNoise()
        img = np.zeros((10, 10), np.float32)
        sigma_map = np.full((10, 10), 0.1, np.float32)
        spatial = np.random.default_rng(0).standard_normal((10, 10)).astype(np.float32)
        out = g._add_noise(img, sigma_map, spatial)
        assert out.dtype == np.float32

    def test_3d_applies_spatial_noise_per_channel(self):
        g = GaussianNoise()
        img = np.zeros((10, 10, 3), np.float32)
        sigma_map = np.full((10, 10), 1.0, np.float32)
        spatial = np.ones((10, 10), np.float32)
        out = g._add_noise(img, sigma_map, spatial)
        # одинаковый пространственный шум во всех каналах
        np.testing.assert_allclose(out[..., 0], out[..., 1])
        np.testing.assert_allclose(out[..., 0], out[..., 2])

    def test_zero_sigma_returns_identical(self):
        g = GaussianNoise()
        img = np.arange(100, dtype=np.uint8).reshape(10, 10)
        sigma_map = np.zeros((10, 10), np.float32)
        spatial = np.random.default_rng(0).standard_normal((10, 10)).astype(np.float32)
        out = g._add_noise(img, sigma_map, spatial)
        np.testing.assert_array_equal(out, img)


# ---------------------------------------------------------------- public API
class TestApply:
    def test_returns_two_elements(self, ir_element, rgb_element):
        result = GaussianNoise().apply(ir_element, rgb_element)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert all(isinstance(e, DataElement) for e in result)

    def test_images_changed(self, ir_element, rgb_element):
        ir_before = ir_element.image.copy()
        rgb_before = rgb_element.image.copy()
        GaussianNoise(seed=0).apply(ir_element, rgb_element)
        assert not np.array_equal(ir_element.image, ir_before)
        assert not np.array_equal(rgb_element.image, rgb_before)

    def test_markup_preserved(self, ir_element, rgb_element):
        markup_ir = [dict(m) for m in ir_element.markup]
        markup_rgb = [dict(m) for m in rgb_element.markup]
        GaussianNoise().apply(ir_element, rgb_element)
        assert ir_element.markup == markup_ir
        assert rgb_element.markup == markup_rgb

    def test_is_ir_preserved(self, ir_element, rgb_element):
        ir_out, rgb_out = GaussianNoise().apply(ir_element, rgb_element)
        assert ir_out.is_ir is True
        assert rgb_out.is_ir is False

    def test_same_objects_returned_in_place(self, ir_element, rgb_element):
        ir_out, rgb_out = GaussianNoise().apply(ir_element, rgb_element)
        assert ir_out is ir_element
        assert rgb_out is rgb_element

    def test_dtype_preserved(self, ir_element, rgb_element):
        ir_out, rgb_out = GaussianNoise().apply(ir_element, rgb_element)
        assert ir_out.image.dtype == np.uint8
        assert rgb_out.image.dtype == np.uint8

    def test_shape_preserved(self, ir_element, rgb_element):
        ir_out, rgb_out = GaussianNoise().apply(ir_element, rgb_element)
        assert ir_out.image.shape == ir_element.image.shape
        assert rgb_out.image.shape == rgb_element.image.shape

    def test_shape_mismatch_raises(self):
        g = GaussianNoise()
        bad_ir = DataElement(
            image=np.zeros((10, 20), np.uint8), markup=[], is_ir=True
        )
        good_rgb = DataElement(
            image=np.zeros((10, 10, 3), np.uint8), markup=[], is_ir=False
        )
        with pytest.raises(ValueError, match="H×W"):
            g.apply(bad_ir, good_rgb)


class TestStatisticalBehaviour:
    """Проверка статистических свойств шума — что он действительно гауссов."""

    def test_mean_shift_small_for_constant_image(self):
        # на константном изображении среднее не должно сильно сдвигаться
        g = GaussianNoise(seed=0, sigma_rgb=3.15, sigma_ir_frac=0.013)
        rgb = np.full((200, 200, 3), 128, np.uint8)
        ir = np.full((200, 200), 128, np.uint8)
        ir_el = DataElement(image=ir, markup=[], is_ir=True)
        rgb_el = DataElement(image=rgb, markup=[], is_ir=False)
        g.apply(ir_el, rgb_el)
        assert abs(rgb_el.image.astype(float).mean() - 128) < 1.0
        assert abs(ir_el.image.astype(float).mean() - 128) < 1.0

    def test_std_approximately_matches_sigma(self):
        g = GaussianNoise(seed=0, sigma_rgb=3.15, sigma_ir_frac=0.013)
        rgb = np.full((400, 400, 3), 128, np.uint8)
        ir = np.full((400, 400), 128, np.uint8)
        ir_el = DataElement(image=ir, markup=[], is_ir=True)
        rgb_el = DataElement(image=rgb, markup=[], is_ir=False)
        g.apply(ir_el, rgb_el)
        # std разности — оценка sigma
        rgb_diff = rgb_el.image.astype(float) - 128
        ir_diff = ir_el.image.astype(float) - 128
        assert abs(rgb_diff.std() - 3.15) < 0.5
        # sigma_ir = 0.013 * 255 ≈ 3.315
        assert abs(ir_diff.std() - 0.013 * 255) < 0.5

    def test_small_object_region_has_higher_variance(self):
        # ключевая проверка пункта ТЗ
        g = GaussianNoise(seed=0, sigma_rgb=3.15, small_obj_boost=2.0, small_obj_area=400)
        rgb = np.full((200, 200, 3), 128, np.uint8)
        ir = np.full((200, 200), 128, np.uint8)
        markup = [
            {"image_n": 0, "track_id": 1, "class_id": 0,
             "x": 20, "y": 20, "width": 10, "height": 10,
             "is_occlured": False, "is_truncated": False},
            {"image_n": 0, "track_id": 2, "class_id": 0,
             "x": 100, "y": 100, "width": 40, "height": 40,
             "is_occlured": False, "is_truncated": False},
        ]
        ir_el = DataElement(image=ir, markup=markup, is_ir=True)
        rgb_el = DataElement(image=rgb, markup=markup, is_ir=False)
        g.apply(ir_el, rgb_el)

        small_region = rgb_el.image[20:30, 20:30].astype(float)
        large_region = rgb_el.image[100:140, 100:140].astype(float)

        assert small_region.std() > large_region.std()

    def test_different_seeds_different_noise(self):
        g1 = GaussianNoise(seed=0)
        g2 = GaussianNoise(seed=42)
        rgb = np.full((32, 32, 3), 128, np.uint8)
        ir = np.full((32, 32), 128, np.uint8)

        ir1 = DataElement(image=ir.copy(), markup=[], is_ir=True)
        rgb1 = DataElement(image=rgb.copy(), markup=[], is_ir=False)
        g1.apply(ir1, rgb1)

        ir2 = DataElement(image=ir.copy(), markup=[], is_ir=True)
        rgb2 = DataElement(image=rgb.copy(), markup=[], is_ir=False)
        g2.apply(ir2, rgb2)

        assert not np.array_equal(rgb1.image, rgb2.image)

    def test_same_seed_deterministic(self):
        g1 = GaussianNoise(seed=7)
        g2 = GaussianNoise(seed=7)
        rgb = np.full((32, 32, 3), 128, np.uint8)
        ir = np.full((32, 32), 128, np.uint8)

        ir1 = DataElement(image=ir.copy(), markup=[], is_ir=True)
        rgb1 = DataElement(image=rgb.copy(), markup=[], is_ir=False)
        g1.apply(ir1, rgb1)

        ir2 = DataElement(image=ir.copy(), markup=[], is_ir=True)
        rgb2 = DataElement(image=rgb.copy(), markup=[], is_ir=False)
        g2.apply(ir2, rgb2)

        np.testing.assert_array_equal(rgb1.image, rgb2.image)
        np.testing.assert_array_equal(ir1.image, ir2.image)

    def test_rgb_and_ir_share_spatial_noise(self):
        # при одинаковом sigma у RGB и IR шумы должны быть коррелированы
        g = GaussianNoise(seed=0, sigma_rgb=10.0, sigma_ir_frac=10.0 / 255.0)
        rgb = np.zeros((100, 100, 3), np.uint8)
        ir = np.zeros((100, 100), np.uint8)
        ir_el = DataElement(image=ir, markup=[], is_ir=True)
        rgb_el = DataElement(image=rgb, markup=[], is_ir=False)
        g.apply(ir_el, rgb_el)
        # берём один канал RGB и IR
        diff_rgb = rgb_el.image[..., 0].astype(float)
        diff_ir = ir_el.image.astype(float)
        # корреляция должна быть высокой (не 1.0 из-за клиппинга, но заметной)
        corr = np.corrcoef(diff_rgb.ravel(), diff_ir.ravel())[0, 1]
        assert corr > 0.9


class TestDescribe:
    def test_describe_returns_string(self):
        desc = GaussianNoise().describe()
        assert isinstance(desc, str)

    def test_describe_mentions_gauss(self):
        assert "Гаусс" in GaussianNoise().describe()

    def test_repr_contains_name(self):
        g = GaussianNoise(name="n1")
        assert "n1" in repr(g)