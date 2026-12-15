
import numpy as np
import pytest

from algorithms.abstract_algorithm import DataElement
from algorithms.geometric_transformations import (
    GeometricTransformations,
)


# ---------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------

WIDTH = 160
HEIGHT = 120


def create_test_data(markup=None):
    """Создаёт пару RGB/IR с одинаковой геометрией."""

    rgb_image = np.zeros(
        (HEIGHT, WIDTH, 3),
        dtype=np.uint8,
    )

    ir_image = np.zeros(
        (HEIGHT, WIDTH),
        dtype=np.uint8,
    )

    # Основной тестовый объект
    rgb_image[40:80, 50:90] = [200, 100, 50]
    ir_image[40:80, 50:90] = 200

    # Дополнительный несимметричный участок.
    # Нужен для проверки вертикального отражения.
    rgb_image[10:20, 10:25] = [255, 0, 0]
    ir_image[10:20, 10:25] = 255

    if markup is None:
        markup = [{
            "image_n": 1,
            "track_id": 7,
            "class_id": 1,
            "x": 50.0,
            "y": 40.0,
            "width": 40.0,
            "height": 40.0,
            "is_occlured": False,
            "is_truncated": False,
        }]

    ir = DataElement(
        image=ir_image,
        markup=[item.copy() for item in markup],
        is_ir=True,
    )

    rgb = DataElement(
        image=rgb_image,
        markup=[item.copy() for item in markup],
        is_ir=False,
    )

    return ir, rgb


def create_algorithm(**params):
    """Создаёт алгоритм с тестовыми параметрами."""

    return GeometricTransformations(**params)


def assert_bbox(bbox, x, y, width, height):
    """Проверяет координаты bbox с погрешностью."""

    assert bbox["x"] == pytest.approx(x)
    assert bbox["y"] == pytest.approx(y)
    assert bbox["width"] == pytest.approx(width)
    assert bbox["height"] == pytest.approx(height)


# ---------------------------------------------------------
# 1. Проверка семи режимов
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "mode",
    [
        "horizontal_flip",
        "vertical_flip",
        "rotate",
        "translate",
        "scale",
        "shear",
        "crop",
    ],
)
def test_all_modes_change_images(mode):
    """Все семь режимов изменяют RGB и IR."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode=mode,
        min_bbox_size=4,
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    assert not np.array_equal(
        new_ir.image, ir.image
    )

    assert not np.array_equal(
        new_rgb.image, rgb.image
    )


@pytest.mark.parametrize(
    "mode",
    GeometricTransformations.MODES,
)
def test_shape_and_dtype(mode):
    """Размеры и тип изображений сохраняются."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(mode=mode)

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    assert new_ir.image.shape == ir.image.shape
    assert new_rgb.image.shape == rgb.image.shape

    assert new_ir.image.dtype == np.uint8
    assert new_rgb.image.dtype == np.uint8


@pytest.mark.parametrize(
    "mode",
    GeometricTransformations.MODES,
)
def test_rgb_ir_geometry_synchronized(mode):
    """
    RGB и IR должны преобразовываться одинаково.

    Первый канал RGB и IR содержат одинаковые
    значения пикселей.
    """

    ir, rgb = create_test_data()

    algorithm = create_algorithm(mode=mode)

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_rgb.image[:, :, 0],
        new_ir.image,
    )


# ---------------------------------------------------------
# 2. Горизонтальное и вертикальное отражения
# ---------------------------------------------------------

def test_horizontal_flip_bbox():
    """Проверка координат bbox после отражения."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="horizontal_flip"
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    # x' = 160 - (50 + 40) = 70
    assert_bbox(
        new_rgb.markup[0],
        x=70,
        y=40,
        width=40,
        height=40,
    )

    assert_bbox(
        new_ir.markup[0],
        x=70,
        y=40,
        width=40,
        height=40,
    )


def test_vertical_flip_bbox():
    """Проверка координат после вертикального отражения."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="vertical_flip"
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    # y' = 120 - (40 + 40) = 40
    assert_bbox(
        new_rgb.markup[0],
        x=50,
        y=40,
        width=40,
        height=40,
    )

    assert new_ir.markup == new_rgb.markup


def test_horizontal_flip_pixels():
    """Проверка точного отражения пикселей."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="horizontal_flip"
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_ir.image,
        np.fliplr(ir.image),
    )

    np.testing.assert_array_equal(
        new_rgb.image,
        np.fliplr(rgb.image),
    )


def test_vertical_flip_pixels():
    """Проверка точного вертикального отражения."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="vertical_flip"
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_ir.image,
        np.flipud(ir.image),
    )

    np.testing.assert_array_equal(
        new_rgb.image,
        np.flipud(rgb.image),
    )


# ---------------------------------------------------------
# 3. Поворот
# ---------------------------------------------------------

def test_rotate_zero_degrees():
    """Поворот на 0 градусов не меняет изображение."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="rotate",
        angle=0,
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_ir.image, ir.image
    )

    np.testing.assert_array_equal(
        new_rgb.image, rgb.image
    )


def test_rotate_180_bbox():
    """Проверка bbox при повороте на 180 градусов."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="rotate",
        angle=180,
    )

    _, new_rgb = algorithm.apply(ir, rgb)

    assert_bbox(
        new_rgb.markup[0],
        x=70,
        y=40,
        width=40,
        height=40,
    )


def test_rotate_90_bbox():
    """Проверка bbox при повороте на 90 градусов."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="rotate",
        angle=90,
    )

    _, new_rgb = algorithm.apply(ir, rgb)

    assert_bbox(
        new_rgb.markup[0],
        x=60,
        y=50,
        width=40,
        height=40,
    )


def test_rotate_15_changes_bbox():
    """Поворот на 15 градусов пересчитывает bbox."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="rotate",
        angle=15,
    )

    _, new_rgb = algorithm.apply(ir, rgb)

    bbox = new_rgb.markup[0]

    assert bbox["width"] > 40
    assert bbox["height"] > 40


# ---------------------------------------------------------
# 4. Сдвиг
# ---------------------------------------------------------

def test_translate_bbox():
    """Сдвиг на dx=15, dy=10."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="translate",
        dx=15,
        dy=10,
    )

    _, new_rgb = algorithm.apply(ir, rgb)

    assert_bbox(
        new_rgb.markup[0],
        x=65,
        y=50,
        width=40,
        height=40,
    )


def test_translate_zero():
    """Нулевой сдвиг не меняет изображение."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="translate",
        dx=0,
        dy=0,
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_ir.image, ir.image
    )

    np.testing.assert_array_equal(
        new_rgb.image, rgb.image
    )


# ---------------------------------------------------------
# 5. Масштабирование
# ---------------------------------------------------------

def test_scale_bbox():
    """Масштабирование относительно центра кадра."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="scale",
        scale_factor=0.5,
    )

    _, new_rgb = algorithm.apply(ir, rgb)

    # Центр изображения: (80, 60).
    # Исходный bbox: (50,40,40,40).
    # После масштаба 0.5: (65,50,20,20).
    assert_bbox(
        new_rgb.markup[0],
        x=65,
        y=50,
        width=20,
        height=20,
    )


def test_scale_one():
    """Масштаб 1.0 не меняет изображение."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="scale",
        scale_factor=1.0,
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_ir.image, ir.image
    )

    np.testing.assert_array_equal(
        new_rgb.image, rgb.image
    )


# ---------------------------------------------------------
# 6. Shear
# ---------------------------------------------------------

def test_shear_bbox():
    """Проверка bbox после горизонтального скоса."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="shear",
        shear_factor=0.5,
    )

    _, new_rgb = algorithm.apply(ir, rgb)

    # x' = x + 0.5 * (y - 60)
    # x_min = 40, x_max = 100
    assert_bbox(
        new_rgb.markup[0],
        x=40,
        y=40,
        width=60,
        height=40,
    )


def test_shear_zero():
    """Нулевой shear не меняет изображение."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="shear",
        shear_factor=0,
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_ir.image, ir.image
    )

    np.testing.assert_array_equal(
        new_rgb.image, rgb.image
    )


# ---------------------------------------------------------
# 7. Crop
# ---------------------------------------------------------

def test_crop_bbox():
    """Проверка bbox после центрального кадрирования."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="crop",
        crop_fraction=0.5,
    )

    _, new_rgb = algorithm.apply(ir, rgb)

    # Увеличение в 2 раза относительно центра.
    # bbox (50,40,40,40) -> (20,20,80,80)
    assert_bbox(
        new_rgb.markup[0],
        x=20,
        y=20,
        width=80,
        height=80,
    )


def test_crop_one():
    """crop_fraction=1 не меняет изображение."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="crop",
        crop_fraction=1.0,
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_ir.image, ir.image
    )

    np.testing.assert_array_equal(
        new_rgb.image, rgb.image
    )


# ---------------------------------------------------------
# 8. Сохранность мелких объектов
# ---------------------------------------------------------

def test_small_bbox_cancels_transform():
    """
    Если bbox станет меньше min_bbox_size,
    преобразование отменяется для всей пары.
    """

    markup = [{
        "track_id": 1,
        "class_id": 1,
        "x": 50,
        "y": 40,
        "width": 6,
        "height": 6,
    }]

    ir, rgb = create_test_data(markup)

    algorithm = create_algorithm(
        mode="scale",
        scale_factor=0.5,
        min_bbox_size=4,
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_ir.image, ir.image
    )

    np.testing.assert_array_equal(
        new_rgb.image, rgb.image
    )

    assert new_ir.markup == ir.markup
    assert new_rgb.markup == rgb.markup


def test_bbox_outside_image_cancels_transform():
    """Объект за пределами кадра отменяет преобразование."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="translate",
        dx=500,
        dy=0,
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_ir.image, ir.image
    )

    np.testing.assert_array_equal(
        new_rgb.image, rgb.image
    )


def test_partial_bbox_clipping():
    """Частично вышедший bbox обрезается по границам."""

    markup = [{
        "track_id": 1,
        "class_id": 1,
        "x": 130,
        "y": 40,
        "width": 20,
        "height": 20,
    }]

    ir, rgb = create_test_data(markup)

    algorithm = create_algorithm(
        mode="translate",
        dx=15,
        dy=0,
    )

    _, new_rgb = algorithm.apply(ir, rgb)

    assert_bbox(
        new_rgb.markup[0],
        x=145,
        y=40,
        width=15,
        height=20,
    )


# ---------------------------------------------------------
# 9. Сохранение разметки и исходных данных
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "mode",
    GeometricTransformations.MODES,
)
def test_metadata_preserved(mode):
    """Служебные поля разметки сохраняются."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(mode=mode)

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    for result in (new_ir, new_rgb):
        item = result.markup[0]

        assert item["track_id"] == 7
        assert item["class_id"] == 1
        assert item["image_n"] == 1
        assert item["is_occlured"] is False
        assert item["is_truncated"] is False


@pytest.mark.parametrize(
    "mode",
    GeometricTransformations.MODES,
)
def test_input_unchanged(mode):
    """Исходные изображения и разметка не изменяются."""

    ir, rgb = create_test_data()

    original_ir = ir.image.copy()
    original_rgb = rgb.image.copy()

    original_ir_markup = [
        item.copy() for item in ir.markup
    ]

    original_rgb_markup = [
        item.copy() for item in rgb.markup
    ]

    algorithm = create_algorithm(mode=mode)

    algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        ir.image, original_ir
    )

    np.testing.assert_array_equal(
        rgb.image, original_rgb
    )

    assert ir.markup == original_ir_markup
    assert rgb.markup == original_rgb_markup


def test_ir_rgb_flags_preserved():
    """Признаки IR и RGB сохраняются."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="horizontal_flip"
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    assert new_ir.is_ir is True
    assert new_rgb.is_ir is False


# ---------------------------------------------------------
# 10. Проверка некорректных данных
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "mode",
    ["unknown", "", "ROTATE"],
)
def test_invalid_mode(mode):
    """Недопустимый режим вызывает ValueError."""

    with pytest.raises(ValueError):
        create_algorithm(mode=mode)


@pytest.mark.parametrize(
    "scale_factor",
    [0, -1, float("nan"), float("inf"), True],
)
def test_invalid_scale_factor(scale_factor):
    """Некорректный масштаб отклоняется."""

    with pytest.raises(ValueError):
        create_algorithm(
            scale_factor=scale_factor
        )


@pytest.mark.parametrize(
    "crop_fraction",
    [0, -0.5, 1.1, float("nan"), True],
)
def test_invalid_crop_fraction(crop_fraction):
    """Некорректная доля кадрирования отклоняется."""

    with pytest.raises(ValueError):
        create_algorithm(
            crop_fraction=crop_fraction
        )


@pytest.mark.parametrize(
    "min_bbox_size",
    [0, -1, float("nan"), True],
)
def test_invalid_min_bbox_size(min_bbox_size):
    """Недопустимый минимальный размер отклоняется."""

    with pytest.raises(ValueError):
        create_algorithm(
            min_bbox_size=min_bbox_size
        )


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((0, 0), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.float32),
        np.zeros((10,), dtype=np.uint8),
    ],
)
def test_invalid_image(image):
    """Некорректный формат изображения отклоняется."""

    with pytest.raises(ValueError):
        GeometricTransformations._validate_image(
            image
        )


def test_mismatched_image_sizes():
    """RGB и IR должны иметь одинаковые размеры."""

    ir, rgb = create_test_data()

    ir.image = np.zeros(
        (100, 100),
        dtype=np.uint8,
    )

    algorithm = create_algorithm()

    with pytest.raises(ValueError):
        algorithm.apply(ir, rgb)


def test_invalid_bbox():
    """BBox с отрицательной шириной отклоняется."""

    markup = [{
        "x": 50,
        "y": 40,
        "width": -10,
        "height": 20,
    }]

    ir, rgb = create_test_data(markup)

    algorithm = create_algorithm()

    with pytest.raises(ValueError):
        algorithm.apply(ir, rgb)


def test_unknown_parameter():
    """Неизвестный параметр вызывает ValueError."""

    algorithm = create_algorithm()

    with pytest.raises(ValueError):
        algorithm.set_params(
            unknown_parameter=123
        )


def test_set_params():
    """Проверка изменения параметров алгоритма."""

    algorithm = create_algorithm()

    algorithm.set_params(
        mode="rotate",
        angle=30,
        min_bbox_size=5,
    )

    assert algorithm.get_param("mode", None) == "rotate"
    assert algorithm.get_param("angle", None) == 30
    assert algorithm.get_param("min_bbox_size", None) == 5


def test_description():
    """Алгоритм возвращает текстовое описание."""

    algorithm = create_algorithm()

    description = algorithm.describe()

    assert isinstance(description, str)
    assert len(description) > 0
