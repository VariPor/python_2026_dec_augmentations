
import numpy as np
import pytest

from algorithms.object_scale_normalization import (
    ObjectScaleNormalization,
)


# ---------------------------------------------------------
# 1. Вспомогательные функции
# ---------------------------------------------------------

WIDTH = 160
HEIGHT = 120


def create_test_images():
    """
    Создаёт синтетическую пару RGB/IR.

    В обоих изображениях объект расположен
    в одной области.
    """

    rgb_image = np.zeros(
        (HEIGHT, WIDTH, 3),
        dtype=np.uint8,
    )

    ir_image = np.zeros(
        (HEIGHT, WIDTH),
        dtype=np.uint8,
    )

    # Основной объект
    rgb_image[40:100, 50:90] = [200, 100, 50]
    ir_image[40:100, 50:90] = 200

    # Дополнительная деталь для проверки пикселей
    rgb_image[50:60, 60:70] = [255, 0, 0]
    ir_image[50:60, 60:70] = 255

    return ir_image, rgb_image


def create_bbox():
    """Создаёт bounding box основного объекта."""

    return {
        "x": 50,
        "y": 40,
        "width": 40,
        "height": 60,
    }


def create_algorithm(scale_factor=1.0):
    """Создаёт экземпляр алгоритма."""

    return ObjectScaleNormalization(
        scale_factor=scale_factor
    )


# ---------------------------------------------------------
# 2. Проверка масштабирования
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "scale_factor, expected_width, expected_height",
    [
        (0.7, 28, 42),
        (0.8, 32, 48),
        (0.9, 36, 54),
        (1.0, 40, 60),
        (1.1, 44, 66),
        (1.2, 48, 72),
        (1.3, 52, 78),
    ],
)
def test_scale_factor(
    scale_factor,
    expected_width,
    expected_height,
):
    """Проверка размеров при разных коэффициентах."""

    ir, rgb = create_test_images()
    bbox = create_bbox()

    algorithm = create_algorithm(scale_factor)

    ir_patch, rgb_patch, new_size = (
        algorithm.prepare(ir, rgb, bbox)
    )

    assert ir_patch.shape == (
        expected_height,
        expected_width,
    )

    assert rgb_patch.shape == (
        expected_height,
        expected_width,
        3,
    )

    assert new_size["width"] == expected_width
    assert new_size["height"] == expected_height


def test_minimum_scale():
    """Минимальный допустимый коэффициент 0.7."""

    ir, rgb = create_test_images()

    algorithm = create_algorithm(0.7)

    ir_patch, rgb_patch, size = algorithm.prepare(
        ir,
        rgb,
        create_bbox(),
    )

    assert ir_patch.shape == (42, 28)
    assert rgb_patch.shape == (42, 28, 3)
    assert size == {"width": 28, "height": 42}


def test_maximum_scale():
    """Максимальный допустимый коэффициент 1.3."""

    ir, rgb = create_test_images()

    algorithm = create_algorithm(1.3)

    ir_patch, rgb_patch, size = algorithm.prepare(
        ir,
        rgb,
        create_bbox(),
    )

    assert ir_patch.shape == (78, 52)
    assert rgb_patch.shape == (78, 52, 3)
    assert size == {"width": 52, "height": 78}


def test_scale_one_preserves_pixels():
    """При масштабе 1.0 пиксели не изменяются."""

    ir, rgb = create_test_images()

    algorithm = create_algorithm(1.0)

    ir_patch, rgb_patch, size = algorithm.prepare(
        ir,
        rgb,
        create_bbox(),
    )

    np.testing.assert_array_equal(
        ir_patch,
        ir[40:100, 50:90],
    )

    np.testing.assert_array_equal(
        rgb_patch,
        rgb[40:100, 50:90],
    )

    assert size == {"width": 40, "height": 60}


# ---------------------------------------------------------
# 3. Извлечение объекта по bounding box
# ---------------------------------------------------------

def test_extract_correct_region():
    """Извлекается именно область заданного bbox."""

    ir, rgb = create_test_images()

    algorithm = create_algorithm(1.0)

    ir_patch, rgb_patch, _ = algorithm.prepare(
        ir,
        rgb,
        create_bbox(),
    )

    assert ir_patch.shape == (60, 40)
    assert rgb_patch.shape == (60, 40, 3)

    # Верхний левый пиксель основного объекта
    assert ir_patch[0, 0] == 200

    np.testing.assert_array_equal(
        rgb_patch[0, 0],
        [200, 100, 50],
    )

    # Внутренняя деталь объекта
    assert ir_patch[10, 10] == 255

    np.testing.assert_array_equal(
        rgb_patch[10, 10],
        [255, 0, 0],
    )


def test_different_bbox():
    """Алгоритм работает с bbox другого размера."""

    ir, rgb = create_test_images()

    bbox = {
        "x": 60,
        "y": 50,
        "width": 20,
        "height": 30,
    }

    algorithm = create_algorithm(1.2)

    ir_patch, rgb_patch, size = algorithm.prepare(
        ir,
        rgb,
        bbox,
    )

    assert ir_patch.shape == (36, 24)
    assert rgb_patch.shape == (36, 24, 3)

    assert size == {
        "width": 24,
        "height": 36,
    }


def test_fractional_bbox_coordinates():
    """Дробные координаты bbox корректно округляются."""

    ir, rgb = create_test_images()

    bbox = {
        "x": 50.5,
        "y": 40.5,
        "width": 39.0,
        "height": 59.0,
    }

    algorithm = create_algorithm(1.0)

    ir_patch, rgb_patch, size = algorithm.prepare(
        ir,
        rgb,
        bbox,
    )

    # floor(50.5)=50, ceil(89.5)=90
    # floor(40.5)=40, ceil(99.5)=100
    assert ir_patch.shape == (60, 40)
    assert rgb_patch.shape == (60, 40, 3)

    assert size == {
        "width": 40,
        "height": 60,
    }


# ---------------------------------------------------------
# 4. Согласованность RGB и IR
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "scale_factor",
    [0.7, 0.85, 1.0, 1.15, 1.3],
)
def test_rgb_ir_same_spatial_size(scale_factor):
    """RGB и IR имеют одинаковые пространственные размеры."""

    ir, rgb = create_test_images()

    algorithm = create_algorithm(scale_factor)

    ir_patch, rgb_patch, size = algorithm.prepare(
        ir,
        rgb,
        create_bbox(),
    )

    assert ir_patch.shape[:2] == rgb_patch.shape[:2]

    assert ir_patch.shape[1] == size["width"]
    assert ir_patch.shape[0] == size["height"]


@pytest.mark.parametrize(
    "scale_factor",
    [0.7, 1.0, 1.3],
)
def test_rgb_ir_pixel_alignment(scale_factor):
    """
    Первый канал RGB и IR содержит одинаковые
    значения. После масштабирования они должны
    оставаться согласованными.
    """

    ir, rgb = create_test_images()

    algorithm = create_algorithm(scale_factor)

    ir_patch, rgb_patch, _ = algorithm.prepare(
        ir,
        rgb,
        create_bbox(),
    )

    np.testing.assert_array_equal(
        ir_patch,
        rgb_patch[:, :, 0],
    )


def test_output_dtype():
    """Тип данных подготовленных фрагментов — uint8."""

    ir, rgb = create_test_images()

    algorithm = create_algorithm(1.3)

    ir_patch, rgb_patch, _ = algorithm.prepare(
        ir,
        rgb,
        create_bbox(),
    )

    assert ir_patch.dtype == np.uint8
    assert rgb_patch.dtype == np.uint8


# ---------------------------------------------------------
# 5. Маленькие объекты
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "scale_factor",
    [0.7, 1.0, 1.3],
)
def test_small_object(scale_factor):
    """Небольшой объект корректно масштабируется."""

    ir, rgb = create_test_images()

    bbox = {
        "x": 50,
        "y": 40,
        "width": 5,
        "height": 7,
    }

    algorithm = create_algorithm(scale_factor)

    ir_patch, rgb_patch, size = algorithm.prepare(
        ir,
        rgb,
        bbox,
    )

    expected_width = max(
        1,
        round(5 * scale_factor),
    )

    expected_height = max(
        1,
        round(7 * scale_factor),
    )

    assert ir_patch.shape == (
        expected_height,
        expected_width,
    )

    assert rgb_patch.shape == (
        expected_height,
        expected_width,
        3,
    )

    assert size == {
        "width": expected_width,
        "height": expected_height,
    }


def test_one_pixel_object():
    """Объект размером 1×1 не исчезает."""

    ir, rgb = create_test_images()

    bbox = {
        "x": 50,
        "y": 40,
        "width": 1,
        "height": 1,
    }

    algorithm = create_algorithm(0.7)

    ir_patch, rgb_patch, size = algorithm.prepare(
        ir,
        rgb,
        bbox,
    )

    assert ir_patch.shape == (1, 1)
    assert rgb_patch.shape == (1, 1, 3)

    assert size == {
        "width": 1,
        "height": 1,
    }


# ---------------------------------------------------------
# 6. Объекты у границ изображения
# ---------------------------------------------------------

def test_bbox_partially_outside_right():
    """BBox частично выходит за правую границу."""

    ir, rgb = create_test_images()

    bbox = {
        "x": 150,
        "y": 40,
        "width": 30,
        "height": 20,
    }

    algorithm = create_algorithm(1.0)

    ir_patch, rgb_patch, size = algorithm.prepare(
        ir,
        rgb,
        bbox,
    )

    # Доступная ширина: 160 - 150 = 10
    assert ir_patch.shape == (20, 10)
    assert rgb_patch.shape == (20, 10, 3)

    assert size == {
        "width": 10,
        "height": 20,
    }


def test_bbox_partially_outside_left():
    """BBox частично выходит за левую границу."""

    ir, rgb = create_test_images()

    bbox = {
        "x": -10,
        "y": 40,
        "width": 30,
        "height": 20,
    }

    algorithm = create_algorithm(1.0)

    ir_patch, rgb_patch, size = algorithm.prepare(
        ir,
        rgb,
        bbox,
    )

    assert ir_patch.shape == (20, 20)
    assert rgb_patch.shape == (20, 20, 3)

    assert size == {
        "width": 20,
        "height": 20,
    }


def test_bbox_partially_outside_bottom():
    """BBox частично выходит за нижнюю границу."""

    ir, rgb = create_test_images()

    bbox = {
        "x": 50,
        "y": 110,
        "width": 20,
        "height": 30,
    }

    algorithm = create_algorithm(1.0)

    ir_patch, rgb_patch, size = algorithm.prepare(
        ir,
        rgb,
        bbox,
    )

    assert ir_patch.shape == (10, 20)
    assert rgb_patch.shape == (10, 20, 3)

    assert size == {
        "width": 20,
        "height": 10,
    }


@pytest.mark.parametrize(
    "bbox",
    [
        {"x": 200, "y": 40, "width": 20, "height": 20},
        {"x": -50, "y": 40, "width": 20, "height": 20},
        {"x": 50, "y": 150, "width": 20, "height": 20},
        {"x": 50, "y": -50, "width": 20, "height": 20},
    ],
)
def test_bbox_fully_outside(bbox):
    """Полностью вышедший за кадр bbox отклоняется."""

    ir, rgb = create_test_images()

    algorithm = create_algorithm()

    with pytest.raises(ValueError):
        algorithm.prepare(ir, rgb, bbox)


# ---------------------------------------------------------
# 7. Сохранность исходных данных
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "scale_factor",
    [0.7, 1.0, 1.3],
)
def test_original_images_unchanged(scale_factor):
    """Исходные изображения не изменяются."""

    ir, rgb = create_test_images()

    original_ir = ir.copy()
    original_rgb = rgb.copy()

    algorithm = create_algorithm(scale_factor)

    algorithm.prepare(
        ir,
        rgb,
        create_bbox(),
    )

    np.testing.assert_array_equal(
        ir,
        original_ir,
    )

    np.testing.assert_array_equal(
        rgb,
        original_rgb,
    )


def test_output_is_independent_copy():
    """Изменение результата не влияет на исходные данные."""

    ir, rgb = create_test_images()

    original_ir = ir.copy()
    original_rgb = rgb.copy()

    algorithm = create_algorithm(1.0)

    ir_patch, rgb_patch, _ = algorithm.prepare(
        ir,
        rgb,
        create_bbox(),
    )

    ir_patch[:] = 0
    rgb_patch[:] = 0

    np.testing.assert_array_equal(
        ir,
        original_ir,
    )

    np.testing.assert_array_equal(
        rgb,
        original_rgb,
    )


def test_bbox_not_modified():
    """Исходный словарь bbox не изменяется."""

    ir, rgb = create_test_images()

    bbox = create_bbox()
    original_bbox = bbox.copy()

    algorithm = create_algorithm(1.3)

    algorithm.prepare(ir, rgb, bbox)

    assert bbox == original_bbox


# ---------------------------------------------------------
# 8. Проверка коэффициентов масштабирования
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "scale_factor",
    [
        0,
        -1,
        0.5,
        0.69,
        1.31,
        2.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "1.0",
        None,
    ],
)
def test_invalid_scale_factor(scale_factor):
    """Некорректный коэффициент вызывает ValueError."""

    with pytest.raises(ValueError):
        create_algorithm(scale_factor)


def test_set_scale_factor():
    """Коэффициент можно изменить после создания."""

    algorithm = create_algorithm(1.0)

    result = algorithm.set_scale_factor(1.2)

    assert result is algorithm
    assert algorithm.scale_factor == pytest.approx(1.2)


def test_invalid_set_scale_factor_preserves_old_value():
    """Ошибка не должна изменять прежний коэффициент."""

    algorithm = create_algorithm(1.0)

    with pytest.raises(ValueError):
        algorithm.set_scale_factor(2.0)

    assert algorithm.scale_factor == 1.0


# ---------------------------------------------------------
# 9. Проверка некорректных bbox
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "bbox",
    [
        {"x": 50, "y": 40, "width": 0, "height": 20},
        {"x": 50, "y": 40, "width": -5, "height": 20},
        {"x": 50, "y": 40, "width": 20, "height": 0},
        {"x": 50, "y": 40, "width": 20, "height": -5},
        {"x": float("nan"), "y": 40, "width": 20, "height": 20},
        {"x": 50, "y": float("inf"), "width": 20, "height": 20},
        {"x": True, "y": 40, "width": 20, "height": 20},
        {"x": 50, "y": 40, "width": "20", "height": 20},
        {"x": 50, "y": 40, "width": 20},
        {},
        None,
        [50, 40, 20, 20],
    ],
)
def test_invalid_bbox(bbox):
    """Некорректная разметка отклоняется."""

    ir, rgb = create_test_images()

    algorithm = create_algorithm()

    with pytest.raises(ValueError):
        algorithm.prepare(ir, rgb, bbox)


# ---------------------------------------------------------
# 10. Проверка форматов изображений
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.float32),
        np.zeros((0, 0), dtype=np.uint8),
        np.zeros((10,), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((10, 10, 1), dtype=np.uint8),
        np.zeros((10, 10, 2), dtype=np.uint8),
        None,
        "image",
    ],
)
def test_invalid_image(image):
    """Некорректные изображения вызывают ValueError."""

    with pytest.raises(ValueError):
        ObjectScaleNormalization._validate_image(
            image
        )


def test_mismatched_image_sizes():
    """Размеры RGB и IR должны совпадать."""

    ir = np.zeros((100, 100), dtype=np.uint8)

    rgb = np.zeros(
        (120, 160, 3),
        dtype=np.uint8,
    )

    algorithm = create_algorithm()

    with pytest.raises(ValueError):
        algorithm.prepare(
            ir,
            rgb,
            create_bbox(),
        )


def test_invalid_rgb_format():
    """RGB должен содержать три цветовых канала."""

    ir = np.zeros((120, 160), dtype=np.uint8)
    rgb = np.zeros((120, 160), dtype=np.uint8)

    algorithm = create_algorithm()

    with pytest.raises(ValueError):
        algorithm.prepare(
            ir,
            rgb,
            create_bbox(),
        )


# ---------------------------------------------------------
# 11. Проверка дополнительных свойств
# ---------------------------------------------------------

def test_description():
    """Алгоритм возвращает непустое описание."""

    algorithm = create_algorithm()

    description = algorithm.describe()

    assert isinstance(description, str)
    assert len(description) > 0


def test_description_contains_scale_range():
    """Описание содержит диапазон масштабирования."""

    algorithm = create_algorithm()

    description = algorithm.describe()

    assert "0.7" in description
    assert "1.3" in description


def test_repeated_calls_same_result():
    """Повторные вызовы дают одинаковый результат."""

    ir, rgb = create_test_images()

    algorithm = create_algorithm(1.2)

    ir_patch_1, rgb_patch_1, size_1 = (
        algorithm.prepare(ir, rgb, create_bbox())
    )

    ir_patch_2, rgb_patch_2, size_2 = (
        algorithm.prepare(ir, rgb, create_bbox())
    )

    np.testing.assert_array_equal(
        ir_patch_1,
        ir_patch_2,
    )

    np.testing.assert_array_equal(
        rgb_patch_1,
        rgb_patch_2,
    )

    assert size_1 == size_2
