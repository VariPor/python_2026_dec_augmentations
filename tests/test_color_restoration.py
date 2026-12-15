
import numpy as np
import pytest

from algorithms.abstract_algorithm import DataElement
from algorithms.color_restoration import ColorRestoration


def create_test_data():
    """Создание тестовой пары IR и RGB."""

    # Цветное эталонное изображение.
    reference = np.zeros((20, 20, 3), dtype=np.uint8)

    reference[:, :10] = [220, 60, 60]
    reference[:, 10:] = [60, 120, 220]

    # Серое изображение, которому нужно вернуть цвет.
    gray = np.full((20, 20, 3), 100, dtype=np.uint8)

    # Тепловизионное изображение.
    ir_image = np.full((20, 20), 150, dtype=np.uint8)

    markup = [{
        "track_id": 1,
        "class_id": 1,
        "x": 2,
        "y": 3,
        "width": 8,
        "height": 10,
    }]

    ir = DataElement(
        image=ir_image,
        markup=[item.copy() for item in markup],
        is_ir=True,
    )

    rgb = DataElement(
        image=gray,
        markup=[item.copy() for item in markup],
        is_ir=False,
    )

    return reference, ir, rgb


def test_restoration_shape_and_dtype():
    """Размер и тип данных результата должны сохраняться."""

    reference, ir, rgb = create_test_data()

    algorithm = ColorRestoration(
        reference_image=reference
    )

    _, result = algorithm.apply(ir, rgb)

    assert result.image.shape == rgb.image.shape
    assert result.image.dtype == np.uint8


def test_restoration_produces_color():
    """Алгоритм должен уметь восстанавливать цветность."""

    # Однотонный красный эталон.
    reference = np.zeros((20, 20, 3), dtype=np.uint8)
    reference[:] = [200, 50, 50]

    # Серое изображение с яркостью эталона.
    gray_value = ColorRestoration._to_gray(
        reference
    )[0, 0]

    gray = np.full(
        (20, 20, 3),
        int(gray_value),
        dtype=np.uint8,
    )

    algorithm = ColorRestoration(
        reference_image=reference
    )

    restored = algorithm._apply_to_image(gray)

    # Цветовые каналы должны различаться.
    assert not np.array_equal(
        restored[:, :, 0],
        restored[:, :, 1],
    )

    assert not np.array_equal(
        restored[:, :, 1],
        restored[:, :, 2],
    )


def test_ir_unchanged():
    """ИК-изображение не должно изменяться."""

    reference, ir, rgb = create_test_data()

    original_ir = ir.image.copy()

    algorithm = ColorRestoration(
        reference_image=reference
    )

    new_ir, _ = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_ir.image,
        original_ir,
    )


def test_markup_unchanged():
    """Разметка объектов должна сохраняться."""

    reference, ir, rgb = create_test_data()

    original_ir_markup = [
        item.copy() for item in ir.markup
    ]

    original_rgb_markup = [
        item.copy() for item in rgb.markup
    ]

    algorithm = ColorRestoration(
        reference_image=reference
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    assert new_ir.markup == original_ir_markup
    assert new_rgb.markup == original_rgb_markup


def test_input_images_unchanged():
    """Алгоритм не должен изменять исходные изображения."""

    reference, ir, rgb = create_test_data()

    original_reference = reference.copy()
    original_ir = ir.image.copy()
    original_rgb = rgb.image.copy()

    algorithm = ColorRestoration(
        reference_image=reference
    )

    algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        reference,
        original_reference,
    )

    np.testing.assert_array_equal(
        ir.image,
        original_ir,
    )

    np.testing.assert_array_equal(
        rgb.image,
        original_rgb,
    )


def test_gray_conversion():
    """Проверка расчёта яркости RGB-пикселя."""

    image = np.array(
        [[[255, 0, 0]]],
        dtype=np.uint8,
    )

    gray = ColorRestoration._to_gray(image)

    assert gray.shape == (1, 1)
    assert gray[0, 0] == 76


def test_local_mean_uniform_image():
    """Средняя яркость однородной области не изменяется."""

    gray = np.full(
        (20, 20),
        100,
        dtype=np.uint8,
    )

    result = ColorRestoration._local_mean(
        gray,
        size=9,
    )

    np.testing.assert_array_equal(
        result,
        gray,
    )


def test_color_table_shape():
    """Индексная таблица имеет ожидаемую размерность."""

    reference, _, _ = create_test_data()

    algorithm = ColorRestoration(
        reference_image=reference
    )

    table = algorithm._build_color_table()

    assert table.shape == (256, 16, 2)

    assert np.all(np.isfinite(table))


def test_color_table_uses_reference():
    """Цветовая таблица должна учитывать эталон."""

    red_reference = np.full(
        (20, 20, 3),
        [200, 50, 50],
        dtype=np.uint8,
    )

    blue_reference = np.full(
        (20, 20, 3),
        [50, 50, 200],
        dtype=np.uint8,
    )

    red_algorithm = ColorRestoration(
        reference_image=red_reference
    )

    blue_algorithm = ColorRestoration(
        reference_image=blue_reference
    )

    red_table = red_algorithm._build_color_table()
    blue_table = blue_algorithm._build_color_table()

    assert not np.array_equal(
        red_table,
        blue_table,
    )


def test_smoothing_parameter_changes_result():
    """Изменение сглаживания должно влиять на результат."""

    rng = np.random.default_rng(42)

    reference = rng.integers(
        0,
        256,
        size=(30, 30, 3),
        dtype=np.uint8,
    )

    gray = ColorRestoration._to_gray(reference)

    gray_rgb = np.repeat(
        gray[:, :, None],
        3,
        axis=2,
    )

    algorithm_small = ColorRestoration(
        reference_image=reference,
        smoothing_sigma=0.1,
    )

    algorithm_large = ColorRestoration(
        reference_image=reference,
        smoothing_sigma=3.0,
    )

    result_small = algorithm_small._apply_to_image(
        gray_rgb
    )

    result_large = algorithm_large._apply_to_image(
        gray_rgb
    )

    assert not np.array_equal(
        result_small,
        result_large,
    )


@pytest.mark.parametrize(
    "params",
    [
        {"neighborhood_size": 0},
        {"neighborhood_size": 2},
        {"neighborhood_size": 4},
        {"neighborhood_size": -3},
        {"neighborhood_size": 3.5},
        {"smoothing_sigma": 0},
        {"smoothing_sigma": -1},
        {"smoothing_sigma": float("nan")},
        {"smoothing_sigma": True},
    ],
)
def test_invalid_parameters(params):
    """Некорректные параметры вызывают ValueError."""

    reference, _, _ = create_test_data()

    with pytest.raises(ValueError):
        ColorRestoration(
            reference_image=reference,
            **params,
        )


def test_unknown_parameter_set_params():
    """Неизвестный параметр set_params вызывает ValueError."""

    reference, _, _ = create_test_data()

    algorithm = ColorRestoration(
        reference_image=reference
    )

    with pytest.raises(ValueError):
        algorithm.set_params(
            unexpected=123
        )


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((0, 0, 3), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
    ],
)
def test_invalid_reference_image(image):
    """Проверка некорректных эталонных изображений."""

    with pytest.raises(ValueError):
        ColorRestoration(
            reference_image=image
        )


def test_invalid_input_image():
    """Проверка изображения неправильной размерности."""

    reference, _, _ = create_test_data()

    algorithm = ColorRestoration(
        reference_image=reference
    )

    invalid_image = np.zeros(
        (10, 10),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        algorithm._apply_to_image(
            invalid_image
        )


def test_set_params():
    """Проверка изменения параметров алгоритма."""

    reference, _, _ = create_test_data()

    algorithm = ColorRestoration(
        reference_image=reference
    )

    algorithm.set_params(
        neighborhood_size=5,
        smoothing_sigma=2.0,
    )

    assert algorithm.get_param(
        "neighborhood_size", 9
    ) == 5

    assert algorithm.get_param(
        "smoothing_sigma", 1.5
    ) == 2.0


def test_description():
    """Алгоритм должен возвращать текстовое описание."""

    reference, _, _ = create_test_data()

    algorithm = ColorRestoration(
        reference_image=reference
    )

    description = algorithm.describe()

    assert isinstance(description, str)
    assert len(description) > 0
