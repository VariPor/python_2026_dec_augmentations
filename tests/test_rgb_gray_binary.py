
import numpy as np
import pytest

from algorithms.abstract_algorithm import DataElement
from algorithms.rgb_gray_binary import RGBGrayBinary


def create_test_data():
    """Создание тестовой пары RGB и IR."""

    rgb_image = np.array([
        [[255, 0, 0], [0, 255, 0]],
        [[0, 0, 255], [120, 120, 120]],
    ], dtype=np.uint8)

    ir_image = np.array([
        [50, 100],
        [150, 200],
    ], dtype=np.uint8)

    markup = [{
        "track_id": 1,
        "class_id": 1,
        "x": 0,
        "y": 0,
        "width": 1,
        "height": 1,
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


def test_gray_conversion():
    """Проверка преобразования RGB в оттенки серого."""

    image = np.array(
        [[[255, 0, 0]]],
        dtype=np.uint8,
    )

    result = RGBGrayBinary._apply_to_image(
        image,
        mode="gray",
    )

    # Для красного пикселя:
    # Y = 0.299 * 255 = 76.245
    # После округления получаем 76.

    np.testing.assert_array_equal(
        result[0, 0],
        [76, 76, 76],
    )


def test_binary_conversion():
    """Проверка пороговой бинаризации изображения."""

    image = np.array([
        [[0, 0, 0], [255, 255, 255]],
    ], dtype=np.uint8)

    result = RGBGrayBinary._apply_to_image(
        image,
        mode="binary",
        threshold=128,
    )

    np.testing.assert_array_equal(
        result[0, 0],
        [0, 0, 0],
    )

    np.testing.assert_array_equal(
        result[0, 1],
        [255, 255, 255],
    )


def test_binary_only_two_values():
    """Бинарное изображение содержит только 0 и 255."""

    ir, rgb = create_test_data()

    algorithm = RGBGrayBinary(
        mode="binary",
        threshold=100,
    )

    _, result = algorithm.apply(ir, rgb)

    unique_values = np.unique(result.image)

    assert set(unique_values).issubset({0, 255})


def test_contours_detect_edge():
    """Проверка обнаружения границы между областями."""

    image = np.zeros(
        (20, 20, 3),
        dtype=np.uint8,
    )

    # Правая половина изображения белая.
    image[:, 10:] = 255

    result = RGBGrayBinary._apply_to_image(
        image,
        mode="contours",
        threshold=20,
    )

    # Граница должна обнаруживаться около x = 10.
    assert np.any(result[:, 9:11] == 255)


def test_contours_uniform_image():
    """Однородное изображение не должно содержать контуров."""

    image = np.full(
        (20, 20, 3),
        100,
        dtype=np.uint8,
    )

    result = RGBGrayBinary._apply_to_image(
        image,
        mode="contours",
        threshold=20,
    )

    assert np.all(result == 0)


def test_shape_and_dtype():
    """Размеры и тип изображения сохраняются во всех режимах."""

    ir, rgb = create_test_data()

    for mode in RGBGrayBinary.MODES:
        algorithm = RGBGrayBinary(
            mode=mode,
            threshold=20,
        )

        _, result = algorithm.apply(ir, rgb)

        assert result.image.shape == rgb.image.shape
        assert result.image.dtype == np.uint8


def test_ir_unchanged():
    """ИК-изображение остаётся неизменным."""

    ir, rgb = create_test_data()

    original_ir = ir.image.copy()

    algorithm = RGBGrayBinary(
        mode="binary",
        threshold=128,
    )

    new_ir, _ = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_ir.image,
        original_ir,
    )


def test_markup_unchanged():
    """Разметка объектов сохраняется без изменений."""

    ir, rgb = create_test_data()

    original_ir_markup = [
        item.copy() for item in ir.markup
    ]

    original_rgb_markup = [
        item.copy() for item in rgb.markup
    ]

    algorithm = RGBGrayBinary(
        mode="contours",
        threshold=20,
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    assert new_ir.markup == original_ir_markup
    assert new_rgb.markup == original_rgb_markup


def test_input_unchanged():
    """Исходные изображения не изменяются после обработки."""

    ir, rgb = create_test_data()

    original_ir = ir.image.copy()
    original_rgb = rgb.image.copy()

    algorithm = RGBGrayBinary(mode="gray")

    algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        ir.image,
        original_ir,
    )

    np.testing.assert_array_equal(
        rgb.image,
        original_rgb,
    )


@pytest.mark.parametrize(
    "params",
    [
        {"mode": "unknown"},
        {"threshold": -1},
        {"threshold": 256},
        {"threshold": 12.5},
        {"threshold": True},
    ],
)
def test_invalid_parameters(params):
    """Некорректные значения параметров вызывают ValueError."""

    with pytest.raises(ValueError):
        RGBGrayBinary(**params)


def test_unknown_parameter():
    """Неизвестный аргумент конструктора вызывает TypeError."""

    with pytest.raises(TypeError):
        RGBGrayBinary(unexpected=123)


def test_unknown_parameter_set_params():
    """Неизвестный параметр set_params вызывает ValueError."""

    algorithm = RGBGrayBinary()

    with pytest.raises(ValueError):
        algorithm.set_params(unexpected=123)


def test_invalid_image():
    """Алгоритм отклоняет изображение неправильной размерности."""

    image = np.zeros(
        (10, 10),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        RGBGrayBinary._apply_to_image(image)


def test_set_params():
    """Параметры можно изменять после создания алгоритма."""

    algorithm = RGBGrayBinary()

    algorithm.set_params(
        mode="binary",
        threshold=150,
    )

    assert algorithm.mode == "binary"
    assert algorithm.threshold == 150
