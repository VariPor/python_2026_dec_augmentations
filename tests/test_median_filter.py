import numpy as np
import pytest

from algorithms import AbstractAlgorithm, DataElement, MedianFilter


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
    """2D изображение с шумом 'соль и перец'."""
    rng = np.random.default_rng(0)
    img = rng.integers(50, 150, size=(32, 40), dtype=np.uint8)
    # Добавляем выбросы
    img[5, 5] = 255
    img[10, 20] = 0
    return img


@pytest.fixture
def rgb_image():
    """3D RGB изображение с шумом в одном канале."""
    rng = np.random.default_rng(1)
    img = rng.integers(50, 150, size=(32, 40, 3), dtype=np.uint8)
    img[5, 5, 0] = 255  # Шум в красном
    img[10, 20, 2] = 0  # Шум в синем
    return img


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
        f = MedianFilter()
        assert f.kernel_size == 3
        assert isinstance(f.kernel_size, int)

    def test_is_subclass_of_abstract(self):
        assert issubclass(MedianFilter, AbstractAlgorithm)

    def test_custom_name_and_seed(self):
        f = MedianFilter(name="my_median", seed=42)
        assert f.name == "my_median"


class TestApplyToImage:
    def test_raises_on_none(self):
        with pytest.raises(ValueError):
            MedianFilter()._apply_to_image(None)

    def test_raises_on_empty(self):
        with pytest.raises(ValueError):
            MedianFilter()._apply_to_image(np.array([], dtype=np.uint8))

    def test_raises_on_1d(self):
        with pytest.raises(ValueError):
            MedianFilter()._apply_to_image(np.zeros(10, dtype=np.uint8))

    def test_raises_on_4d(self):
        with pytest.raises(ValueError):
            MedianFilter()._apply_to_image(np.zeros((4, 4, 4, 4), dtype=np.uint8))

    def test_uint8_preserved(self, gray_image):
        out = MedianFilter()._apply_to_image(gray_image)
        assert out.dtype == np.uint8
        assert out.shape == gray_image.shape
        assert 0 <= out.min() and out.max() <= 255

    def test_float_dtype_preserved(self, float_image):
        out = MedianFilter()._apply_to_image(float_image)
        assert out.dtype == float_image.dtype

    def test_3d_image_shape_preserved(self, rgb_image):
        out = MedianFilter()._apply_to_image(rgb_image)
        assert out.shape == rgb_image.shape

    def test_constant_image_stays_constant(self):
        img = np.full((20, 20), 123, dtype=np.uint8)
        out = MedianFilter()._apply_to_image(img)
        np.testing.assert_array_equal(out, img)

    def test_does_not_modify_input(self, gray_image):
        original = gray_image.copy()
        MedianFilter()._apply_to_image(gray_image)
        np.testing.assert_array_equal(gray_image, original)

    def test_removes_salt_and_pepper(self, gray_image):
        """Главный тест: медианный фильтр должен убирать выбросы."""
        out = MedianFilter()._apply_to_image(gray_image)
        # Пиксель 255 должен быть заменен на что-то близкое к 100 (медиана соседей)
        assert out[5, 5] < 255
        # Пиксель 0 должен быть заменен на что-то больше 0
        assert out[10, 20] > 0

    def test_multichannel_independence(self, rgb_image):
        """Проверка, что каналы не смешиваются."""
        out = MedianFilter()._apply_to_image(rgb_image)
        # Шум в красном канале удален
        assert out[5, 5, 0] != 255
        # Шум в синем канале удален
        assert out[10, 20, 2] != 0
        # Зеленый канал не должен быть затронут шумом из других каналов
        # (проверяем, что значения не вышли за пределы исходного диапазона шума)
        assert 50 <= out[5, 5, 1] <= 150

    def test_edge_padding(self):
        """Проверка корректности паддинга 'edge' на градиенте."""
        img = np.tile(np.arange(10), (10, 1)).astype(np.uint8)
        out = MedianFilter()._apply_to_image(img)
        assert out[0, 0] == 0


class TestApply:
    def test_returns_two_elements(self, ir_element, rgb_element):
        result = MedianFilter().apply(ir_element, rgb_element)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert all(isinstance(e, DataElement) for e in result)

    def test_images_are_filtered(self, ir_element, rgb_element):
        ir_before = ir_element.image.copy()
        rgb_before = rgb_element.image.copy()
        
        ir_out, rgb_out = MedianFilter().apply(ir_element, rgb_element)
        
        # Проверяем, что изображения изменились (шум удален)
        assert not np.array_equal(ir_out.image, ir_before)
        assert not np.array_equal(rgb_out.image, rgb_before)

    def test_markup_preserved(self, ir_element, rgb_element):
        markup_ir = [dict(m) for m in ir_element.markup]
        markup_rgb = [dict(m) for m in rgb_element.markup]
        
        ir_out, rgb_out = MedianFilter().apply(ir_element, rgb_element)
        
        assert ir_out.markup == markup_ir
        assert rgb_out.markup == markup_rgb

    def test_is_ir_preserved(self, ir_element, rgb_element):
        ir_out, rgb_out = MedianFilter().apply(ir_element, rgb_element)
        assert ir_out.is_ir is True
        assert rgb_out.is_ir is False

    def test_same_objects_returned_in_place(self, ir_element, rgb_element):
        ir_out, rgb_out = MedianFilter().apply(ir_element, rgb_element)
        assert ir_out is ir_element
        assert rgb_out is rgb_element

    def test_processed_dtype(self, ir_element, rgb_element):
        ir_out, rgb_out = MedianFilter().apply(ir_element, rgb_element)
        assert ir_out.image.dtype == np.uint8
        assert rgb_out.image.dtype == np.uint8

    def test_empty_image_raises(self):
        f = MedianFilter()
        bad_ir = DataElement(image=np.array([], dtype=np.uint8), markup=[], is_ir=True)
        good_rgb = DataElement(
            image=np.zeros((10, 10), dtype=np.uint8), markup=[], is_ir=False
        )
        with pytest.raises(ValueError):
            f.apply(bad_ir, good_rgb)

    def test_1d_image_raises(self):
        f = MedianFilter()
        bad = DataElement(image=np.zeros(10, dtype=np.uint8), markup=[], is_ir=True)
        good = DataElement(
            image=np.zeros((10, 10), dtype=np.uint8), markup=[], is_ir=False
        )
        with pytest.raises(ValueError):
            f.apply(bad, good)


class TestDescribe:
    def test_describe_returns_string(self):
        desc = MedianFilter().describe()
        assert isinstance(desc, str)
        assert "Медианный" in desc
        assert "3×3" in desc

    def test_repr_contains_name(self):
        f = MedianFilter(name="m1")
        assert "m1" in repr(f)


class TestKernelSize:
    def test_kernel_size_is_odd(self):
        assert MedianFilter().kernel_size % 2 == 1

    def test_kernel_size_is_three(self):
        assert MedianFilter().kernel_size == 3