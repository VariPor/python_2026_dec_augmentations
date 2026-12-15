
import numpy as np
import pytest

from algorithms.abstract_algorithm import DataElement
from algorithms.sobel_prewitt_unsharp import SobelPrewittUnsharp


def create_test_data():
    """Создание тестовой пары IR и RGB."""

    rgb_image = np.full(
        (20, 20, 3),
        100,
        dtype=np.uint8,
    )

    # Создаём контрастный квадрат.
    rgb_image[5:15, 5:15] = [200, 150, 100]

    ir_image = np.full(
        (20, 20),
        120,
        dtype=np.uint8,
    )

    markup = [{
        "track_id": 1,
        "class_id": 1,
        "x": 5,
        "y": 5,
        "width": 10,
        "height": 10,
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


@pytest.mark.parametrize(
    "mode",
    ["sobel", "prewitt", "unsharp"],
)
def test_modes_change_image(mode):
    """Каждый режим должен изменять изображение с границами."""

    ir, rgb = create_test_data()

    algorithm = SobelPrewittUnsharp(
        mode=mode,
        k=0.4,
        sigma=1.0,
    )

    _, result = algorithm.apply(ir, rgb)

    assert not np.array_equal(
        result.image,
        rgb.image,
    )


@pytest.mark.parametrize(
    "mode",
    ["sobel", "prewitt", "unsharp"],
)
def test_shape_and_dtype(mode):
    """Все режимы сохраняют размеры и тип изображения."""

    ir, rgb = create_test_data()

    algorithm = SobelPrewittUnsharp(
        mode=mode,
        k=0.4,
    )

    _, result = algorithm.apply(ir, rgb)

    assert result.image.shape == rgb.image.shape
    assert result.image.dtype == np.uint8


@pytest.mark.parametrize(
    "mode",
    ["sobel", "prewitt", "unsharp"],
)
def test_uniform_image_unchanged(mode):
    """Однородное изображение не должно изменяться."""

    image = np.full(
        (20, 20, 3),
        100,
        dtype=np.uint8,
    )

    result = SobelPrewittUnsharp._apply_to_image(
        image,
        mode=mode,
        k=0.4,
        sigma=1.0,
    )

    np.testing.assert_array_equal(
        result,
        image,
    )


@pytest.mark.parametrize(
    "mode",
    ["sobel", "prewitt", "unsharp"],
)
def test_k_changes_result(mode):
    """Изменение коэффициента k влияет на результат."""

    ir, rgb = create_test_data()

    weak = SobelPrewittUnsharp(
        mode=mode,
        k=0.2,
    )

    strong = SobelPrewittUnsharp(
        mode=mode,
        k=0.6,
    )

    _, result_weak = weak.apply(ir, rgb)
    _, result_strong = strong.apply(ir, rgb)

    assert not np.array_equal(
        result_weak.image,
        result_strong.image,
    )


@pytest.mark.parametrize(
    "k",
    [0.2, 0.4, 0.6],
)
def test_valid_k(k):
    """Допустимые коэффициенты принимаются."""

    algorithm = SobelPrewittUnsharp(k=k)

    assert algorithm.k == k


@pytest.mark.parametrize(
    "k",
    [
        -0.1,
        0,
        0.19,
        0.61,
        1.0,
        float("nan"),
        float("inf"),
        True,
    ],
)
def test_invalid_k(k):
    """Недопустимые коэффициенты отклоняются."""

    with pytest.raises(ValueError):
        SobelPrewittUnsharp(k=k)


@pytest.mark.parametrize(
    "mode",
    ["unknown", "", "SOBEL"],
)
def test_invalid_mode(mode):
    """Неизвестные режимы вызывают ValueError."""

    with pytest.raises(ValueError):
        SobelPrewittUnsharp(mode=mode)


@pytest.mark.parametrize(
    "sigma",
    [0, -1, float("nan"), True],
)
def test_invalid_sigma(sigma):
    """Недопустимые значения sigma отклоняются."""

    with pytest.raises(ValueError):
        SobelPrewittUnsharp(sigma=sigma)


def test_ir_unchanged():
    """ИК-изображение остаётся неизменным."""

    ir, rgb = create_test_data()

    original_ir = ir.image.copy()

    algorithm = SobelPrewittUnsharp(
        mode="sobel",
    )

    new_ir, _ = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_ir.image,
        original_ir,
    )


def test_markup_unchanged():
    """Разметка сохраняется после обработки."""

    ir, rgb = create_test_data()

    original_ir_markup = [
        item.copy() for item in ir.markup
    ]

    original_rgb_markup = [
        item.copy() for item in rgb.markup
    ]

    algorithm = SobelPrewittUnsharp(
        mode="prewitt",
    )

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    assert new_ir.markup == original_ir_markup
    assert new_rgb.markup == original_rgb_markup


def test_input_images_unchanged():
    """Исходные массивы не изменяются."""

    ir, rgb = create_test_data()

    original_ir = ir.image.copy()
    original_rgb = rgb.image.copy()

    algorithm = SobelPrewittUnsharp(
        mode="unsharp",
    )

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
    "image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((0, 0, 3), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
    ],
)
def test_invalid_image(image):
    """Некорректные входные изображения отклоняются."""

    with pytest.raises(ValueError):
        SobelPrewittUnsharp._apply_to_image(
            image
        )


def test_unknown_parameter():
    """Неизвестный параметр set_params вызывает ValueError."""

    algorithm = SobelPrewittUnsharp()

    with pytest.raises(ValueError):
        algorithm.set_params(
            unexpected=123
        )


def test_set_params():
    """Проверка изменения параметров алгоритма."""

    algorithm = SobelPrewittUnsharp()

    algorithm.set_params(
        mode="sobel",
        k=0.5,
        sigma=2.0,
    )

    assert algorithm.mode == "sobel"
    assert algorithm.k == 0.5
    assert algorithm.sigma == 2.0


def test_sobel_and_prewitt_different():
    """Операторы Sobel и Prewitt должны давать разные результаты."""

    ir, rgb = create_test_data()

    sobel = SobelPrewittUnsharp(
        mode="sobel",
        k=0.6,
    )

    prewitt = SobelPrewittUnsharp(
        mode="prewitt",
        k=0.6,
    )

    _, result_sobel = sobel.apply(ir, rgb)
    _, result_prewitt = prewitt.apply(ir, rgb)

    assert not np.array_equal(
        result_sobel.image,
        result_prewitt.image,
    )


def test_unsharp_sigma_changes_result():
    """Параметр sigma должен влиять на Unsharp Masking."""

    ir, rgb = create_test_data()

    small_sigma = SobelPrewittUnsharp(
        mode="unsharp",
        k=0.4,
        sigma=0.5,
    )

    large_sigma = SobelPrewittUnsharp(
        mode="unsharp",
        k=0.4,
        sigma=3.0,
    )

    _, result_small = small_sigma.apply(ir, rgb)
    _, result_large = large_sigma.apply(ir, rgb)

    assert not np.array_equal(
        result_small.image,
        result_large.image,
    )


def test_description():
    """Алгоритм возвращает текстовое описание."""

    algorithm = SobelPrewittUnsharp()

    description = algorithm.describe()

    assert isinstance(description, str)
    assert len(description) > 0
