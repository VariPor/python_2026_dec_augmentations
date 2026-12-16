
import numpy as np
import pytest

from algorithms.object_copy_paste import ObjectCopyPaste
from algorithms.abstract_algorithm import DataElement


def test_kmeans_multiple_colors():
    """
    Проверка кластеризации нескольких цветов.
    """

    samples = np.repeat(
        np.eye(3),
        20,
        axis=0,
    )

    centers = ObjectCopyPaste._kmeans(
        samples,
        3,
    )

    distances = (
        (samples[:, None] - centers) ** 2
    ).sum(axis=2).min(axis=1)

    assert np.all(distances < 1e-8)


def test_fill_holes():
    """
    Проверка заполнения внутренних
    отверстий бинарной маски.
    """

    mask = np.zeros(
        (20, 20),
        bool,
    )

    mask[3:17, 3:17] = True

    # Создаём отверстие внутри объекта.

    mask[8:12, 8:12] = False

    result = ObjectCopyPaste._fill_holes(
        mask
    )

    # Отверстие должно быть заполнено.

    assert result[9, 9]

    # Внешний фон должен сохраниться.

    assert not result[0, 0]


@pytest.mark.parametrize(
    "feather",
    [4, 8, 12],
)
def test_feather(feather):
    """
    Проверка альфа-смешивания
    при различных значениях feather.
    """

    mask = np.zeros(
        (60, 60),
        np.uint8,
    )

    mask[5:55, 5:55] = 255

    alpha = ObjectCopyPaste._feather_mask(
        mask,
        feather,
    )

    # Центральная часть непрозрачная.

    assert alpha[30, 30] == 1

    # На границе присутствует сглаживание.

    assert 0 < alpha[5, 30] < 1

    # За пределами маски прозрачность полная.

    assert np.all(
        alpha[mask == 0] == 0
    )

    # Проверка допустимого диапазона alpha.

    assert np.all(
        (alpha >= 0)
        & (alpha <= 1)
    )


def test_thin_mask():
    """
    Проверка сохранения непрозрачности
    центральной части тонкого объекта.
    """

    mask = np.zeros(
        (30, 30),
        np.uint8,
    )

    mask[4:26, 14:17] = 255

    alpha = ObjectCopyPaste._feather_mask(
        mask,
        12,
    )

    assert alpha[15, 15] == 1


def test_multicolor_segmentation():
    """
    Проверка сегментации объекта,
    состоящего из нескольких цветов.
    """

    image = np.full(
        (100, 100, 3),
        30,
        np.uint8,
    )

    # Верхняя часть объекта — красная.

    image[
        25:50,
        43:57,
    ] = [200, 30, 30]

    # Нижняя часть объекта — зелёная.

    image[
        50:75,
        43:57,
    ] = [30, 200, 30]

    box = dict(
        x=40,
        y=25,
        width=20,
        height=50,
    )

    algorithm = ObjectCopyPaste()

    mask = algorithm._numpy_mask(
        image,
        box,
    )

    assert mask is not None

    # Большая часть объекта должна
    # присутствовать в маске.

    assert np.mean(
        mask[:, 3:17] > 0
    ) > 0.9

    # Фон не должен попадать в маску.

    assert np.mean(
        mask[:, :2] > 0
    ) < 0.1


def test_three_paired_insertions():
    """
    Комплексная проверка:
    - трёх вставок одного объекта;
    - согласованности RGB и IR;
    - уникальности track_id;
    - сохранения pair_id;
    - ограничения IoU;
    - воспроизводимости.
    """

    rgb = np.zeros(
        (200, 200, 3),
        np.uint8,
    )

    rgb[20:40, 20:40] = 220

    ir = rgb[:, :, 0].copy()

    box = dict(
        x=20,
        y=20,
        width=20,
        height=20,
        track_id=1,
        class_id=1,
        image_n=1,
        pair_id="frame1",
    )

    algorithm = ObjectCopyPaste(
        mask_mode="rectangle",
        max_objects=3,
        seed=42,
    )

    ir_element = DataElement(
        ir,
        [box],
        True,
    )

    rgb_element = DataElement(
        rgb,
        [box],
        False,
    )

    a, b = algorithm.apply(
        ir_element,
        rgb_element,
    )

    # Один исходный объект и три копии.

    assert len(a.markup) == 4
    assert len(b.markup) == 4

    # Согласованная разметка.

    assert a.markup == b.markup

    # Уникальность идентификаторов.

    assert len({
        item["track_id"]
        for item in b.markup
    }) == 4

    # Проверка pair_id и IoU.

    for i in range(1, 4):

        assert (
            b.markup[i]["pair_id"]
            == "frame1"
        )

        for j in range(i):

            assert algorithm._iou(
                b.markup[i],
                b.markup[j],
            ) < 0.3

    # Проверка согласованности изображений.

    assert np.array_equal(
        a.image,
        b.image[:, :, 0],
    )

    # Повторный запуск с тем же seed.

    a2, b2 = algorithm.apply(
        DataElement(
            ir,
            [box],
            True,
        ),
        DataElement(
            rgb,
            [box],
            False,
        ),
    )

    assert np.array_equal(
        b.image,
        b2.image,
    )

    assert b.markup == b2.markup
