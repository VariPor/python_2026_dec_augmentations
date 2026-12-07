import numpy as np
import pytest

from algorithms import AbstractAlgorithm, DataElement, GaussianFilter


def _make_markup():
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
            "width": 8,
            "height": 8,
            "is_occlured": True,
            "is_truncated": True,
        },
    ]


@pytest.fixture
def gray_image():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(32, 40), dtype=np.uint8)


@pytest.fixture
def rgb_image():
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)


@pytest.fixture
def float_image():
    rng = np.random.default_rng(2)
    return rng.random((16, 16), dtype=np.float32)


@pytest.fixture
def ir_element(gray_image):
    return DataElement(image=gray_image, markup=_make_markup(), is_ir=True)


@pytest.fixture
def rgb_element(rgb_image):
    return DataElement(image=rgb_image, markup=_make_markup(), is_ir=False)


class TestInit:
    def test_default_params(self):
        f = GaussianFilter()
        assert f.sigma == 1.0
        assert isinstance(f.kernel_size, int)
        assert f.kernel_size % 2 == 1
        assert f.kernel_size >= 3

    def test_is_subclass_of_abstract(self):
        assert issubclass(GaussianFilter, AbstractAlgorithm)

    def test_custom_name_and_seed(self):
        f = GaussianFilter(name="my_gauss", seed=42)
        assert f.name == "my_gauss"

    def test_sigma_clamped_low(self):
        f = GaussianFilter(sigma=0.1)
        assert f.sigma == GaussianFilter.SIGMA_MIN

    def test_sigma_clamped_high(self):
        f = GaussianFilter(sigma=10.0)
        assert f.sigma == GaussianFilter.SIGMA_MAX

    def test_sigma_inside_range_unchanged(self):
        f = GaussianFilter(sigma=1.2)
        assert f.sigma == pytest.approx(1.2)

    def test_negative_sigma_raises(self):
        f = GaussianFilter()
        with pytest.raises(ValueError, match="sigma"):
            f.set_params(sigma=-1.0)

    def test_zero_sigma_raises(self):
        f = GaussianFilter()
        with pytest.raises(ValueError, match="sigma"):
            f.set_params(sigma=0)

    def test_non_numeric_sigma_raises(self):
        f = GaussianFilter()
        with pytest.raises(ValueError, match="sigma"):
            f.set_params(sigma="big")

    def test_params_property_returns_copy(self):
        f = GaussianFilter()
        p = f.params
        p["sigma"] = 999
        assert f.sigma != 999


class TestKernelSize:
    def test_auto_kernel_size(self):
        f = GaussianFilter(sigma=1.0)
        assert f.kernel_size == 7  # round(6) | 1 = 7

    def test_auto_kernel_size_min_3(self):
        f = GaussianFilter(sigma=0.5)
        assert f.kernel_size == 3  # round(3) | 1 = 3

    def test_auto_kernel_size_is_odd(self):
        for s in (0.5, 0.7, 1.0, 1.3, 1.5):
            assert GaussianFilter(sigma=s).kernel_size % 2 == 1

    def test_explicit_kernel_size_used(self):
        f = GaussianFilter(sigma=1.0, kernel_size=5)
        assert f.kernel_size == 5

    def test_explicit_kernel_size_clamped_by_auto(self):
        # auto для sigma=0.5 даёт 3
        f = GaussianFilter(sigma=0.5, kernel_size=9)
        assert f.kernel_size == 3

    def test_even_kernel_size_raises(self):
        f = GaussianFilter()
        with pytest.raises(ValueError, match="kernel_size"):
            f.set_params(kernel_size=4)

    def test_negative_kernel_size_raises(self):
        f = GaussianFilter()
        with pytest.raises(ValueError, match="kernel_size"):
            f.set_params(kernel_size=-3)

    def test_zero_means_auto(self):
        f = GaussianFilter(sigma=1.0)
        f.set_params(kernel_size=0)
        assert f.kernel_size == GaussianFilter._auto_kernel_size(1.0)


class TestGaussianKernel1D:
    def test_kernel_sums_to_one(self):
        k = GaussianFilter._gaussian_kernel_1d(1.0, 7)
        assert k.sum() == pytest.approx(1.0, abs=1e-6)

    def test_kernel_is_symmetric(self):
        k = GaussianFilter._gaussian_kernel_1d(1.0, 7)
        np.testing.assert_allclose(k, k[::-1], atol=1e-7)

    def test_kernel_center_is_max(self):
        k = GaussianFilter._gaussian_kernel_1d(1.0, 7)
        assert np.argmax(k) == 3

    def test_kernel_dtype(self):
        k = GaussianFilter._gaussian_kernel_1d(1.0, 5)
        assert k.dtype == np.float64

    def test_smaller_sigma_narrower_kernel(self):
        k_small = GaussianFilter._gaussian_kernel_1d(0.5, 7)
        k_large = GaussianFilter._gaussian_kernel_1d(1.5, 7)
        assert k_small[3] > k_large[3]


class TestConvolveAlongAxis:
    def test_identity_with_delta_kernel(self):
        img = np.arange(25, dtype=np.float32).reshape(5, 5)
        kernel = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        out = GaussianFilter._convolve_along_axis(img, kernel, axis=0)
        np.testing.assert_allclose(out, img, atol=1e-5)

    def test_output_dtype_float32(self):
        img = np.zeros((10, 10), dtype=np.uint8)
        kernel = GaussianFilter._gaussian_kernel_1d(1.0, 3)
        out = GaussianFilter._convolve_along_axis(img, kernel, axis=0)
        assert out.dtype == np.float32

    def test_constant_image_preserved(self):
        img = np.full((10, 10), 50.0, dtype=np.float32)
        kernel = GaussianFilter._gaussian_kernel_1d(1.0, 7)
        out = GaussianFilter._convolve_along_axis(img, kernel, axis=0)
        np.testing.assert_allclose(out, 50.0, atol=1e-3)

    def test_works_on_3d_axis0(self):
        img = np.random.default_rng(0).random((8, 6, 3), dtype=np.float32)
        kernel = GaussianFilter._gaussian_kernel_1d(1.0, 3)
        out = GaussianFilter._convolve_along_axis(img, kernel, axis=0)
        assert out.shape == img.shape

    def test_works_on_3d_axis1(self):
        img = np.random.default_rng(0).random((8, 6, 3), dtype=np.float32)
        kernel = GaussianFilter._gaussian_kernel_1d(1.0, 3)
        out = GaussianFilter._convolve_along_axis(img, kernel, axis=1)
        assert out.shape == img.shape

    def test_reflect_padding_edges(self):
        # reflect-паддинг не должен давать артефактов нулей на краях
        img = np.ones((10, 10), dtype=np.float32)
        kernel = GaussianFilter._gaussian_kernel_1d(1.0, 5)
        out = GaussianFilter._convolve_along_axis(img, kernel, axis=0)
        np.testing.assert_allclose(out, 1.0, atol=1e-5)


class TestApplyToImage:
    def test_raises_on_none(self):
        with pytest.raises(ValueError):
            GaussianFilter()._apply_to_image(None)

    def test_raises_on_empty(self):
        with pytest.raises(ValueError):
            GaussianFilter()._apply_to_image(np.array([], dtype=np.uint8))

    def test_raises_on_1d(self):
        with pytest.raises(ValueError):
            GaussianFilter()._apply_to_image(np.zeros(10, dtype=np.uint8))

    def test_raises_on_4d(self):
        with pytest.raises(ValueError):
            GaussianFilter()._apply_to_image(np.zeros((4, 4, 4, 4), dtype=np.uint8))

    def test_uint8_preserved(self, gray_image):
        out = GaussianFilter()._apply_to_image(gray_image)
        assert out.dtype == np.uint8
        assert out.shape == gray_image.shape
        assert 0 <= out.min() and out.max() <= 255

    def test_float_dtype_preserved(self, float_image):
        out = GaussianFilter()._apply_to_image(float_image)
        assert out.dtype == float_image.dtype

    def test_3d_image_shape_preserved(self, rgb_image):
        out = GaussianFilter()._apply_to_image(rgb_image)
        assert out.shape == rgb_image.shape

    def test_constant_image_stays_constant(self):
        img = np.full((20, 20), 123, dtype=np.uint8)
        out = GaussianFilter()._apply_to_image(img)
        np.testing.assert_array_equal(out, img)

    def test_blur_reduces_variance(self):
        img = (np.indices((40, 40)).sum(axis=0) % 2 * 255).astype(np.uint8)
        out = GaussianFilter(sigma=1.5)._apply_to_image(img)
        assert out.astype(np.float32).std() < img.astype(np.float32).std()

    def test_deterministic_across_seeds(self, gray_image):
        f1 = GaussianFilter(seed=0)
        f2 = GaussianFilter(seed=123)
        np.testing.assert_array_equal(
            f1._apply_to_image(gray_image), f2._apply_to_image(gray_image)
        )

    def test_does_not_modify_input(self, gray_image):
        original = gray_image.copy()
        GaussianFilter()._apply_to_image(gray_image)
        np.testing.assert_array_equal(gray_image, original)


class TestApply:
    def test_returns_two_elements(self, ir_element, rgb_element):
        result = GaussianFilter().apply(ir_element, rgb_element)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert all(isinstance(e, DataElement) for e in result)

    def test_images_are_blurred(self, ir_element, rgb_element):
        ir_before = ir_element.image.copy()
        rgb_before = rgb_element.image.copy()
        ir_out, rgb_out = GaussianFilter(sigma=1.5).apply(ir_element, rgb_element)
        assert not np.array_equal(ir_out.image, ir_before)
        assert not np.array_equal(rgb_out.image, rgb_before)

    def test_markup_preserved(self, ir_element, rgb_element):
        markup_ir = [dict(m) for m in ir_element.markup]
        markup_rgb = [dict(m) for m in rgb_element.markup]
        ir_out, rgb_out = GaussianFilter().apply(ir_element, rgb_element)
        assert ir_out.markup == markup_ir
        assert rgb_out.markup == markup_rgb

    def test_is_ir_preserved(self, ir_element, rgb_element):
        ir_out, rgb_out = GaussianFilter().apply(ir_element, rgb_element)
        assert ir_out.is_ir is True
        assert rgb_out.is_ir is False

    def test_same_objects_returned_in_place(self, ir_element, rgb_element):
        ir_out, rgb_out = GaussianFilter().apply(ir_element, rgb_element)
        assert ir_out is ir_element
        assert rgb_out is rgb_element

    def test_processed_dtype(self, ir_element, rgb_element):
        ir_out, rgb_out = GaussianFilter().apply(ir_element, rgb_element)
        assert ir_out.image.dtype == np.uint8
        assert rgb_out.image.dtype == np.uint8

    def test_ir_and_rgb_processed_independently(self, ir_element, rgb_element):
        # разные входы — разные выходы
        ir_out, rgb_out = GaussianFilter().apply(ir_element, rgb_element)
        assert ir_out.image.shape == ir_element.image.shape
        assert rgb_out.image.shape == rgb_element.image.shape
        assert not np.array_equal(ir_out.image, rgb_out.image)

    def test_empty_image_raises(self):
        f = GaussianFilter()
        bad_ir = DataElement(image=np.array([], dtype=np.uint8), markup=[], is_ir=True)
        good_rgb = DataElement(
            image=np.zeros((10, 10), dtype=np.uint8), markup=[], is_ir=False
        )
        with pytest.raises(ValueError):
            f.apply(bad_ir, good_rgb)

    def test_1d_image_raises(self):
        f = GaussianFilter()
        bad = DataElement(image=np.zeros(10, dtype=np.uint8), markup=[], is_ir=True)
        good = DataElement(
            image=np.zeros((10, 10), dtype=np.uint8), markup=[], is_ir=False
        )
        with pytest.raises(ValueError):
            f.apply(bad, good)


class TestDescribe:
    def test_describe_returns_string(self):
        desc = GaussianFilter().describe()
        assert isinstance(desc, str)
        assert "Гаусс" in desc

    def test_sigma_property_reflects_set_params(self):
        f = GaussianFilter()
        f.set_params(sigma=1.2)
        assert f.sigma == pytest.approx(1.2)

    def test_kernel_size_property_reflects_set_params(self):
        f = GaussianFilter()
        f.set_params(sigma=0.5, kernel_size=5)
        assert f.kernel_size == 3  # auto ограничивает

    def test_repr_contains_name(self):
        f = GaussianFilter(name="g1")
        assert "g1" in repr(f)
