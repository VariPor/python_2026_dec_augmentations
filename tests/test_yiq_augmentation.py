
import numpy as np
import pytest

from algorithms.abstract_algorithm import DataElement
from algorithms.yiq_augmentation import YIQAugmentation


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


def test_identity():
    """При коэффициентах 1.0 изображения не изменяются."""

    ir, rgb = create_test_data()

    algorithm = YIQAugmentation()

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(new_rgb.image, rgb.image)
    np.testing.assert_array_equal(new_ir.image, ir.image)


def test_brightness():
    """Увеличение k_y должно повышать среднюю яркость."""

    ir, rgb = create_test_data()

    algorithm = YIQAugmentation(k_y=1.2)

    _, new_rgb = algorithm.apply(ir, rgb)

    assert new_rgb.image.mean() > rgb.image.mean()


def test_shape_and_dtype():
    """Размеры и тип RGB-изображения сохраняются."""

    ir, rgb = create_test_data()

    algorithm = YIQAugmentation(
        k_y=1.1,
        k_i=0.8,
        k_q=1.3,
    )

    _, new_rgb = algorithm.apply(ir, rgb)

    assert new_rgb.image.shape == rgb.image.shape
    assert new_rgb.image.dtype == np.uint8


def test_markup():
    """Разметка объектов остаётся неизменной."""

    ir, rgb = create_test_data()

    algorithm = YIQAugmentation(k_i=1.3)

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    assert new_rgb.markup == rgb.markup
    assert new_ir.markup == ir.markup


def test_ir_unchanged():
    """ИК-изображение не должно изменяться."""

    ir, rgb = create_test_data()

    algorithm = YIQAugmentation(k_q=1.5)

    new_ir, _ = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(new_ir.image, ir.image)


def test_invalid_parameter():
    """Некорректный коэффициент вызывает ValueError."""

    with pytest.raises(ValueError):
        YIQAugmentation(k_y=-1)


def test_low_saturation():
    """Серое изображение не меняется при изменении k_q."""

    image = np.full(
        (4, 4, 3),
        120,
        dtype=np.uint8,
    )

    result = YIQAugmentation._apply_to_image(
        image=image,
        k_y=1.0,
        k_i=1.0,
        k_q=1.5,
        saturation_threshold=0.12,
    )

    np.testing.assert_array_equal(result, image)


def test_inputs_unchanged():
    """Алгоритм не должен изменять исходные данные."""

    ir, rgb = create_test_data()

    original_rgb = rgb.image.copy()
    original_ir = ir.image.copy()

    algorithm = YIQAugmentation(k_y=1.2)

    algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(rgb.image, original_rgb)
    np.testing.assert_array_equal(ir.image, original_ir)


def test_q_limitation_for_low_saturation():
    """
    Проверка ограничения k_q при слабой насыщенности.

    При небольшой насыщенности влияние k_q должно быть
    слабее, чем при полностью разрешённом изменении Q.
    """

    # Слабонасыщенный цвет.
    image = np.full(
        (10, 10, 3),
        [120, 122, 121],
        dtype=np.uint8,
    )

    # Исходное изображение без изменения компонентов.
    unchanged = YIQAugmentation._apply_to_image(
        image=image,
        k_y=1.0,
        k_i=1.0,
        k_q=1.0,
        saturation_threshold=0.12,
    )

    # Обработка с ограничением k_q.
    limited = YIQAugmentation._apply_to_image(
        image=image,
        k_y=1.0,
        k_i=1.0,
        k_q=1.5,
        saturation_threshold=0.12,
    )

    # Обработка с практически отключённым ограничением.
    unrestricted = YIQAugmentation._apply_to_image(
        image=image,
        k_y=1.0,
        k_i=1.0,
        k_q=1.5,
        saturation_threshold=0.001,
    )

    # Среднее абсолютное отличие от исходного изображения.
    limited_difference = np.mean(
        np.abs(
            limited.astype(np.float64)
            - unchanged.astype(np.float64)
        )
    )

    unrestricted_difference = np.mean(
        np.abs(
            unrestricted.astype(np.float64)
            - unchanged.astype(np.float64)
        )
    )

    print(
        f"\nLimited difference: {limited_difference:.6f}"
    )
    print(
        f"Unrestricted difference: {unrestricted_difference:.6f}"
    )

    # При ограничении изменение не должно быть сильнее.
    assert limited_difference <= unrestricted_difference
