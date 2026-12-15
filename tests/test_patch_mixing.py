
import numpy as np
import pytest

from algorithms.abstract_algorithm import DataElement
from algorithms.patch_mixing import PatchMixing


# ---------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------

def create_test_data():
    """Создание тестовой пары IR и RGB."""

    rgb_image = np.full(
        (192, 192, 3),
        50,
        dtype=np.uint8,
    )

    ir_image = np.full(
        (192, 192),
        120,
        dtype=np.uint8,
    )

    markup = [{
        "track_id": 1,
        "class_id": 1,
        "x": 80,
        "y": 80,
        "width": 20,
        "height": 20,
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


def create_donor():
    """Создание изображения-донора."""

    return np.full(
        (192, 192, 3),
        200,
        dtype=np.uint8,
    )


def create_algorithm(**params):
    """Создание алгоритма с тестовым донором."""

    return PatchMixing(
        donor_image=create_donor(),
        **params,
    )


# ---------------------------------------------------------
# Проверка основных режимов
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "mode",
    ["random", "checkerboard"],
)
def test_modes_change_image(mode):
    """Оба режима изменяют RGB-изображение."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode=mode,
        patch_size=64,
        alpha=0.8,
        feather=8,
        num_patches=10,
        protect_objects=False,
    )

    _, result = algorithm.apply(ir, rgb)

    assert not np.array_equal(
        result.image,
        rgb.image,
    )


@pytest.mark.parametrize(
    "mode",
    ["random", "checkerboard"],
)
def test_shape_and_dtype(mode):
    """Сохраняются размеры и тип RGB-изображения."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode=mode,
        protect_objects=False,
    )

    _, result = algorithm.apply(ir, rgb)

    assert result.image.shape == rgb.image.shape
    assert result.image.dtype == np.uint8


def test_random_reproducibility():
    """Одинаковый seed даёт одинаковый результат."""

    ir, rgb = create_test_data()

    algorithm1 = create_algorithm(
        seed=42,
        mode="random",
        num_patches=10,
        protect_objects=False,
    )

    algorithm2 = create_algorithm(
        seed=42,
        mode="random",
        num_patches=10,
        protect_objects=False,
    )

    _, result1 = algorithm1.apply(ir, rgb)
    _, result2 = algorithm2.apply(ir, rgb)

    np.testing.assert_array_equal(
        result1.image,
        result2.image,
    )


def test_different_seeds_change_positions():
    """Разные seed изменяют случайные позиции патчей."""

    algorithm1 = create_algorithm(
        seed=1,
        mode="random",
        num_patches=10,
    )

    algorithm2 = create_algorithm(
        seed=2,
        mode="random",
        num_patches=10,
    )

    positions1 = algorithm1._positions(192, 192, 64)
    positions2 = algorithm2._positions(192, 192, 64)

    assert positions1 != positions2


def test_checkerboard_positions():
    """Проверка шахматного расположения патчей."""

    algorithm = create_algorithm(
        mode="checkerboard",
        patch_size=64,
    )

    positions = algorithm._positions(
        height=192,
        width=192,
        size=64,
    )

    expected = [
        (0, 0),
        (128, 0),
        (64, 64),
        (0, 128),
        (128, 128),
    ]

    assert positions == expected


def test_random_positions_inside_image():
    """Случайные патчи не выходят за границы кадра."""

    algorithm = create_algorithm(
        mode="random",
        patch_size=64,
        num_patches=20,
    )

    positions = algorithm._positions(
        height=192,
        width=192,
        size=64,
    )

    assert len(positions) == 20

    for x, y in positions:
        assert 0 <= x <= 192 - 64
        assert 0 <= y <= 192 - 64


# ---------------------------------------------------------
# Проверка размера патчей
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "patch_size",
    [32, 48, 64, 96],
)
def test_valid_patch_size(patch_size):
    """Допустимые размеры патчей принимаются."""

    algorithm = create_algorithm(
        patch_size=patch_size,
    )

    assert algorithm.get_param(
        "patch_size", None
    ) == patch_size


@pytest.mark.parametrize(
    "patch_size",
    [0, 16, 31, 97, 128, -1, True],
)
def test_invalid_patch_size(patch_size):
    """Размеры вне диапазона 32–96 отклоняются."""

    with pytest.raises(ValueError):
        create_algorithm(
            patch_size=patch_size,
        )


# ---------------------------------------------------------
# Проверка alpha-смешивания
# ---------------------------------------------------------

def test_alpha_mask_shape():
    """Alpha-маска имеет правильные размеры."""

    mask = PatchMixing._alpha_mask(
        height=64,
        width=64,
        feather=8,
        alpha=0.8,
    )

    assert mask.shape == (64, 64, 1)


def test_alpha_mask_edges():
    """На краях патча alpha равна нулю."""

    mask = PatchMixing._alpha_mask(
        height=64,
        width=64,
        feather=8,
        alpha=0.8,
    )

    assert np.all(mask[0, :, :] == 0)
    assert np.all(mask[-1, :, :] == 0)
    assert np.all(mask[:, 0, :] == 0)
    assert np.all(mask[:, -1, :] == 0)


def test_alpha_mask_center():
    """В центре патча alpha достигает заданного значения."""

    mask = PatchMixing._alpha_mask(
        height=64,
        width=64,
        feather=8,
        alpha=0.8,
    )

    assert mask[32, 32, 0] == pytest.approx(0.8)


def test_alpha_mask_smooth_transition():
    """Alpha плавно увеличивается от края к центру."""

    mask = PatchMixing._alpha_mask(
        height=64,
        width=64,
        feather=8,
        alpha=0.8,
    )

    assert mask[0, 32, 0] == 0
    assert 0 < mask[4, 32, 0] < 0.8
    assert mask[8, 32, 0] == pytest.approx(0.8)


@pytest.mark.parametrize(
    "alpha",
    [0.2, 0.5, 0.8, 1.0],
)
def test_valid_alpha(alpha):
    """Допустимые значения alpha принимаются."""

    algorithm = create_algorithm(alpha=alpha)

    assert algorithm.get_param("alpha", None) == alpha


@pytest.mark.parametrize(
    "alpha",
    [-1, 0, 1.1, float("nan"), True],
)
def test_invalid_alpha(alpha):
    """Недопустимые значения alpha отклоняются."""

    with pytest.raises(ValueError):
        create_algorithm(alpha=alpha)


def test_alpha_changes_result():
    """Изменение alpha влияет на результат смешивания."""

    ir, rgb = create_test_data()

    weak = create_algorithm(
        mode="checkerboard",
        alpha=0.2,
        protect_objects=False,
    )

    strong = create_algorithm(
        mode="checkerboard",
        alpha=1.0,
        protect_objects=False,
    )

    _, result_weak = weak.apply(ir, rgb)
    _, result_strong = strong.apply(ir, rgb)

    assert not np.array_equal(
        result_weak.image,
        result_strong.image,
    )


# ---------------------------------------------------------
# Проверка защиты объектов
# ---------------------------------------------------------

def test_patch_intersects_bbox():
    """Проверка пересечения патча с bounding box."""

    markup = [{
        "x": 80,
        "y": 80,
        "width": 20,
        "height": 20,
    }]

    assert PatchMixing._intersects_markup(
        64, 64, 64, markup
    ) is True


def test_patch_does_not_intersect_bbox():
    """Патч вне bounding box не пересекается с объектом."""

    markup = [{
        "x": 80,
        "y": 80,
        "width": 20,
        "height": 20,
    }]

    assert PatchMixing._intersects_markup(
        0, 0, 64, markup
    ) is False


def test_protected_bbox_unchanged():
    """Пиксели размеченного объекта сохраняются."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="checkerboard",
        patch_size=64,
        protect_objects=True,
    )

    _, result = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        result.image[80:100, 80:100],
        rgb.image[80:100, 80:100],
    )


def test_protection_does_not_disable_all_patches():
    """Защита объектов не мешает обработке свободных областей."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm(
        mode="checkerboard",
        patch_size=64,
        protect_objects=True,
    )

    _, result = algorithm.apply(ir, rgb)

    assert not np.array_equal(
        result.image,
        rgb.image,
    )


# ---------------------------------------------------------
# Проверка IR, разметки и исходных данных
# ---------------------------------------------------------

def test_ir_unchanged():
    """IR-изображение не изменяется."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm()

    new_ir, _ = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_ir.image,
        ir.image,
    )


def test_markup_unchanged():
    """Разметка сохраняется."""

    ir, rgb = create_test_data()

    algorithm = create_algorithm()

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    assert new_ir.markup == ir.markup
    assert new_rgb.markup == rgb.markup


def test_input_images_unchanged():
    """Алгоритм не изменяет исходные массивы."""

    ir, rgb = create_test_data()

    original_ir = ir.image.copy()
    original_rgb = rgb.image.copy()

    algorithm = create_algorithm(
        protect_objects=False,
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


def test_donor_unchanged():
    """Изображение-донор не изменяется."""

    ir, rgb = create_test_data()

    donor = create_donor()
    original_donor = donor.copy()

    algorithm = PatchMixing(
        donor_image=donor,
        protect_objects=False,
    )

    algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        donor,
        original_donor,
    )


def test_donor_resizing():
    """Донор другого размера автоматически масштабируется."""

    ir, rgb = create_test_data()

    small_donor = np.full(
        (96, 96, 3),
        200,
        dtype=np.uint8,
    )

    algorithm = PatchMixing(
        donor_image=small_donor,
        protect_objects=False,
    )

    _, result = algorithm.apply(ir, rgb)

    assert result.image.shape == rgb.image.shape
    assert not np.array_equal(
        result.image,
        rgb.image,
    )


# ---------------------------------------------------------
# Проверка некорректных параметров
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "mode",
    ["unknown", "", "RANDOM"],
)
def test_invalid_mode(mode):
    """Неизвестный режим вызывает ValueError."""

    with pytest.raises(ValueError):
        create_algorithm(mode=mode)


@pytest.mark.parametrize(
    "feather",
    [0, -1, 33, True],
)
def test_invalid_feather(feather):
    """Недопустимая ширина перехода отклоняется."""

    with pytest.raises(ValueError):
        create_algorithm(
            patch_size=64,
            feather=feather,
        )


@pytest.mark.parametrize(
    "num_patches",
    [0, -1, 1.5, True],
)
def test_invalid_num_patches(num_patches):
    """Недопустимое количество патчей отклоняется."""

    with pytest.raises(ValueError):
        create_algorithm(
            num_patches=num_patches,
        )


@pytest.mark.parametrize(
    "protect_objects",
    [0, 1, "True", None],
)
def test_invalid_protect_objects(protect_objects):
    """Параметр защиты должен быть bool."""

    with pytest.raises(ValueError):
        create_algorithm(
            protect_objects=protect_objects,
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
def test_invalid_donor(image):
    """Некорректные изображения-доноры отклоняются."""

    with pytest.raises(ValueError):
        PatchMixing(donor_image=image)


def test_image_smaller_than_patch():
    """Слишком маленькое изображение вызывает ошибку."""

    algorithm = create_algorithm(
        patch_size=64,
    )

    small_image = np.zeros(
        (32, 32, 3),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        algorithm._apply_to_image(small_image)


def test_unknown_parameter():
    """Неизвестный параметр вызывает ValueError."""

    algorithm = create_algorithm()

    with pytest.raises(ValueError):
        algorithm.set_params(
            unknown_parameter=123,
        )


def test_set_params():
    """Параметры алгоритма можно изменять."""

    algorithm = create_algorithm()

    algorithm.set_params(
        mode="checkerboard",
        patch_size=96,
        alpha=0.5,
        feather=10,
        protect_objects=False,
    )

    assert algorithm.get_param("mode", None) == "checkerboard"
    assert algorithm.get_param("patch_size", None) == 96
    assert algorithm.get_param("alpha", None) == 0.5
    assert algorithm.get_param("feather", None) == 10
    assert algorithm.get_param("protect_objects", None) is False


def test_description():
    """Алгоритм возвращает текстовое описание."""

    algorithm = create_algorithm()

    description = algorithm.describe()

    assert isinstance(description, str)
    assert len(description) > 0
