
import copy

import cv2
import numpy as np
import pytest

from algorithms.abstract_algorithm import DataElement
from algorithms.object_copy_paste import ObjectCopyPaste


# ============================================================
# 1. Тестовые данные
# ============================================================

@pytest.fixture
def images():
    """Парные RGB/IR изображения с одним объектом."""
    height, width = 240, 320

    rgb = np.full(
        (height, width, 3),
        30,
        dtype=np.uint8,
    )
    ir = np.full(
        (height, width),
        20,
        dtype=np.uint8,
    )

    # RGB-объект
    rgb[60:110, 80:120] = [220, 100, 50]

    # IR-объект с немного другими координатами
    ir[55:105, 82:122] = 190

    rgb_markup = [{
        "image_n": 1,
        "track_id": 1,
        "class_id": 1,
        "x": 80,
        "y": 60,
        "width": 40,
        "height": 50,
    }]

    ir_markup = [{
        "image_n": 1,
        "track_id": 1,
        "class_id": 1,
        "x": 82,
        "y": 55,
        "width": 40,
        "height": 50,
    }]

    return (
        DataElement(ir, ir_markup, True),
        DataElement(rgb, rgb_markup, False),
    )


@pytest.fixture
def algorithm():
    """
    Для основных тестов используем прямоугольную маску:
    она обеспечивает воспроизводимый результат.
    GrabCut проверяется отдельно.
    """
    return ObjectCopyPaste(
        seed=42,
        scale_factor=1.0,
        angle=0,
        feather=8,
        max_objects=1,
        max_iou=0.3,
        mask_mode="rectangle",
    )


def bbox_inside_image(bbox, image):
    height, width = image.shape[:2]

    return (
        bbox["x"] >= 0
        and bbox["y"] >= 0
        and bbox["width"] > 0
        and bbox["height"] > 0
        and bbox["x"] + bbox["width"] <= width
        and bbox["y"] + bbox["height"] <= height
    )


# ============================================================
# 2. Создание алгоритма
# ============================================================

def test_create_algorithm():
    alg = ObjectCopyPaste()

    assert alg.name == "ObjectCopyPaste"
    assert alg.get_param("scale_factor", None) == 1.0
    assert alg.get_param("angle", None) == 0.0
    assert alg.get_param("feather", None) == 8
    assert alg.get_param("max_objects", None) == 1
    assert alg.get_param("max_iou", None) == 0.3


def test_describe():
    alg = ObjectCopyPaste()

    description = alg.describe()

    assert isinstance(description, str)
    assert "Copy-Paste" in description
    assert "RGB/IR" in description


def test_params_are_accessible():
    alg = ObjectCopyPaste(
        seed=17,
        scale_factor=1.2,
        angle=15,
        feather=10,
        max_objects=2,
    )

    assert alg.get_param("scale_factor", None) == 1.2
    assert alg.get_param("angle", None) == 15
    assert alg.get_param("feather", None) == 10
    assert alg.get_param("max_objects", None) == 2


def test_update_parameters():
    alg = ObjectCopyPaste()

    returned = alg.set_params(
        scale_factor=1.3,
        angle=-20,
        feather=12,
        max_objects=3,
    )

    assert returned is alg
    assert alg.get_param("scale_factor", None) == 1.3
    assert alg.get_param("angle", None) == -20
    assert alg.get_param("feather", None) == 12
    assert alg.get_param("max_objects", None) == 3


# ============================================================
# 3. Проверка параметров
# ============================================================

@pytest.mark.parametrize(
    "scale",
    [0.7, 1.0, 1.2, 1.3],
)
def test_valid_scale(scale):
    alg = ObjectCopyPaste(scale_factor=scale)

    assert alg.get_param("scale_factor", None) == scale


@pytest.mark.parametrize(
    "scale",
    [-1, 0, 0.69, 1.31, 2, np.inf, np.nan, True],
)
def test_invalid_scale(scale):
    with pytest.raises(ValueError):
        ObjectCopyPaste(scale_factor=scale)


@pytest.mark.parametrize(
    "angle",
    [-20, -15, 0, 15, 20],
)
def test_valid_angle(angle):
    alg = ObjectCopyPaste(angle=angle)

    assert alg.get_param("angle", None) == angle


@pytest.mark.parametrize(
    "angle",
    [-21, 21, 90, np.nan, np.inf],
)
def test_invalid_angle(angle):
    with pytest.raises(ValueError):
        ObjectCopyPaste(angle=angle)


@pytest.mark.parametrize(
    "feather",
    [4, 6, 8, 10, 12],
)
def test_valid_feather(feather):
    alg = ObjectCopyPaste(feather=feather)

    assert alg.get_param("feather", None) == feather


@pytest.mark.parametrize(
    "feather",
    [0, 3, 13, -5, np.nan],
)
def test_invalid_feather(feather):
    with pytest.raises(ValueError):
        ObjectCopyPaste(feather=feather)


@pytest.mark.parametrize(
    "count",
    [1, 2, 3],
)
def test_valid_max_objects(count):
    alg = ObjectCopyPaste(max_objects=count)

    assert alg.get_param("max_objects", None) == count


@pytest.mark.parametrize(
    "count",
    [0, -1, 4, 10, 1.5, True],
)
def test_invalid_max_objects(count):
    with pytest.raises(ValueError):
        ObjectCopyPaste(max_objects=count)


@pytest.mark.parametrize(
    "iou",
    [0.01, 0.1, 0.2, 0.3],
)
def test_valid_max_iou(iou):
    alg = ObjectCopyPaste(max_iou=iou)

    assert alg.get_param("max_iou", None) == iou


@pytest.mark.parametrize(
    "iou",
    [-1, 0, 0.31, 1, np.nan],
)
def test_invalid_max_iou(iou):
    with pytest.raises(ValueError):
        ObjectCopyPaste(max_iou=iou)


@pytest.mark.parametrize(
    "attempts",
    [0, -1, 1.5, True],
)
def test_invalid_max_attempts(attempts):
    with pytest.raises(ValueError):
        ObjectCopyPaste(max_attempts=attempts)


@pytest.mark.parametrize(
    "mode",
    ["grabcut", "rectangle"],
)
def test_valid_mask_mode(mode):
    alg = ObjectCopyPaste(mask_mode=mode)

    assert alg.get_param("mask_mode", None) == mode


@pytest.mark.parametrize(
    "mode",
    ["unknown", "binary", "", None],
)
def test_invalid_mask_mode(mode):
    with pytest.raises(ValueError):
        ObjectCopyPaste(mask_mode=mode)


def test_unknown_parameter():
    alg = ObjectCopyPaste()

    with pytest.raises(ValueError):
        alg.set_params(unknown_parameter=123)


def test_invalid_parameter_does_not_change_existing():
    alg = ObjectCopyPaste(scale_factor=1.0)

    with pytest.raises(ValueError):
        alg.set_params(scale_factor=5.0)

    assert alg.get_param("scale_factor", None) == 1.0


# ============================================================
# 4. Bounding box и IoU
# ============================================================

def test_bounds():
    image = np.zeros((100, 120, 3), dtype=np.uint8)

    bbox = {
        "x": 10,
        "y": 20,
        "width": 30,
        "height": 40,
    }

    assert ObjectCopyPaste._bounds(
        bbox, image
    ) == (10, 20, 40, 60)


def test_fractional_bounds():
    image = np.zeros((100, 120, 3), dtype=np.uint8)

    bbox = {
        "x": 10.5,
        "y": 20.2,
        "width": 30.1,
        "height": 40.3,
    }

    assert ObjectCopyPaste._bounds(
        bbox, image
    ) == (10, 20, 41, 61)


def test_bounds_clipped():
    image = np.zeros((100, 120, 3), dtype=np.uint8)

    bbox = {
        "x": -10,
        "y": -5,
        "width": 30,
        "height": 20,
    }

    assert ObjectCopyPaste._bounds(
        bbox, image
    ) == (0, 0, 20, 15)


def test_bounds_outside_image():
    image = np.zeros((100, 120, 3), dtype=np.uint8)

    bbox = {
        "x": 200,
        "y": 200,
        "width": 20,
        "height": 20,
    }

    assert ObjectCopyPaste._bounds(
        bbox, image
    ) is None


@pytest.mark.parametrize(
    "value",
    [-1, 0, np.nan],
)
def test_invalid_bbox_width(value):
    image = np.zeros((100, 120, 3), dtype=np.uint8)

    bbox = {
        "x": 10,
        "y": 10,
        "width": value,
        "height": 20,
    }

    with pytest.raises(ValueError):
        ObjectCopyPaste._bounds(bbox, image)


def test_iou_identical():
    bbox = {
        "x": 10,
        "y": 10,
        "width": 30,
        "height": 40,
    }

    assert ObjectCopyPaste._iou(bbox, bbox) == 1.0


def test_iou_no_overlap():
    a = {
        "x": 0, "y": 0,
        "width": 10, "height": 10,
    }
    b = {
        "x": 50, "y": 50,
        "width": 10, "height": 10,
    }

    assert ObjectCopyPaste._iou(a, b) == 0.0


def test_iou_partial_overlap():
    a = {
        "x": 0, "y": 0,
        "width": 10, "height": 10,
    }
    b = {
        "x": 5, "y": 0,
        "width": 10, "height": 10,
    }

    expected = 50 / 150

    assert ObjectCopyPaste._iou(
        a, b
    ) == pytest.approx(expected)


def test_iou_symmetry():
    a = {
        "x": 10, "y": 20,
        "width": 40, "height": 50,
    }
    b = {
        "x": 30, "y": 40,
        "width": 40, "height": 50,
    }

    assert ObjectCopyPaste._iou(
        a, b
    ) == pytest.approx(
        ObjectCopyPaste._iou(b, a)
    )


# ============================================================
# 5. Маски объектов
# ============================================================

def test_rectangle_mask(images):
    _, rgb = images

    alg = ObjectCopyPaste(
        mask_mode="rectangle"
    )

    mask = alg._source_mask(
        rgb.image,
        rgb.markup[0],
    )

    assert mask.shape == (50, 40)
    assert mask.dtype == np.uint8
    assert np.all(mask == 255)


def test_set_external_mask(images):
    _, rgb = images

    alg = ObjectCopyPaste(
        mask_mode="rectangle"
    )

    mask = np.zeros(
        rgb.image.shape[:2],
        dtype=np.uint8,
    )

    mask[65:105, 85:115] = 255

    returned = alg.set_mask(mask)

    assert returned is alg

    extracted = alg._source_mask(
        rgb.image,
        rgb.markup[0],
    )

    assert extracted.shape == (50, 40)
    assert np.count_nonzero(extracted) == 40 * 30


def test_external_mask_is_copied(images):
    _, rgb = images

    alg = ObjectCopyPaste()

    mask = np.zeros(
        rgb.image.shape[:2],
        dtype=np.uint8,
    )
    mask[65:105, 85:115] = 255

    alg.set_mask(mask)

    mask[:] = 0

    extracted = alg._source_mask(
        rgb.image,
        rgb.markup[0],
    )

    assert np.count_nonzero(extracted) > 0


def test_clear_external_mask(images):
    _, rgb = images

    alg = ObjectCopyPaste(
        mask_mode="rectangle"
    )

    mask = np.ones(
        rgb.image.shape[:2],
        dtype=np.uint8,
    )

    alg.set_mask(mask)
    alg.set_mask(None)

    extracted = alg._source_mask(
        rgb.image,
        rgb.markup[0],
    )

    assert np.all(extracted == 255)


@pytest.mark.parametrize(
    "mask",
    [
        np.array([]),
        np.zeros((10, 10, 3), dtype=np.uint8),
        np.array([[np.nan]]),
        "invalid",
    ],
)
def test_invalid_external_mask(mask):
    alg = ObjectCopyPaste()

    with pytest.raises(ValueError):
        alg.set_mask(mask)


def test_external_mask_wrong_size(images):
    _, rgb = images

    alg = ObjectCopyPaste()

    alg.set_mask(
        np.ones((10, 10), dtype=np.uint8)
    )

    with pytest.raises(ValueError):
        alg._source_mask(
            rgb.image,
            rgb.markup[0],
        )


def test_use_mask_without_external_mask(images):
    _, rgb = images

    alg = ObjectCopyPaste(
        use_mask=True
    )

    with pytest.raises(ValueError):
        alg._source_mask(
            rgb.image,
            rgb.markup[0],
        )


def test_mask_bbox():
    mask = np.zeros((100, 120), dtype=np.uint8)

    mask[20:60, 30:80] = 255

    bbox = ObjectCopyPaste._mask_bbox(mask)

    assert bbox == {
        "x": 30,
        "y": 20,
        "width": 50,
        "height": 40,
    }


def test_empty_mask_bbox():
    mask = np.zeros((50, 60), dtype=np.uint8)

    assert ObjectCopyPaste._mask_bbox(mask) is None


def test_grabcut_mask_shape(images):
    _, rgb = images

    alg = ObjectCopyPaste(
        mask_mode="grabcut"
    )

    mask = alg._source_mask(
        rgb.image,
        rgb.markup[0],
    )

    assert mask.shape == (50, 40)
    assert mask.dtype == np.uint8
    assert np.count_nonzero(mask) > 0


def test_grabcut_mask_values(images):
    _, rgb = images

    alg = ObjectCopyPaste(
        mask_mode="grabcut"
    )

    mask = alg._source_mask(
        rgb.image,
        rgb.markup[0],
    )

    assert set(np.unique(mask)).issubset(
        {0, 255}
    )


# ============================================================
# 6. Масштабирование и поворот
# ============================================================

@pytest.mark.parametrize(
    "scale",
    [0.7, 1.0, 1.3],
)
def test_prepare_pair_scale(images, scale):
    ir, rgb = images

    alg = ObjectCopyPaste(
        scale_factor=scale,
        angle=0,
        mask_mode="rectangle",
    )

    prepared = alg._prepare_pair(
        ir.image,
        rgb.image,
        ir.markup[0],
        rgb.markup[0],
    )

    assert prepared is not None

    ir_patch, rgb_patch, mask, alpha = prepared

    expected_width = round(40 * scale)
    expected_height = round(50 * scale)

    assert rgb_patch.shape == (
        expected_height,
        expected_width,
        3,
    )

    assert ir_patch.shape == (
        expected_height,
        expected_width,
    )

    assert mask.shape == (
        expected_height,
        expected_width,
    )

    assert alpha.shape == mask.shape


@pytest.mark.parametrize(
    "angle",
    [-20, -10, 0, 10, 20],
)
def test_prepare_pair_rotation(images, angle):
    ir, rgb = images

    alg = ObjectCopyPaste(
        angle=angle,
        mask_mode="rectangle",
    )

    prepared = alg._prepare_pair(
        ir.image,
        rgb.image,
        ir.markup[0],
        rgb.markup[0],
    )

    assert prepared is not None

    ir_patch, rgb_patch, mask, alpha = prepared

    assert ir_patch.shape[:2] == rgb_patch.shape[:2]
    assert mask.shape == rgb_patch.shape[:2]
    assert alpha.shape == mask.shape


def test_alpha_range(images):
    ir, rgb = images

    alg = ObjectCopyPaste(
        angle=15,
        feather=8,
        mask_mode="rectangle",
    )

    prepared = alg._prepare_pair(
        ir.image,
        rgb.image,
        ir.markup[0],
        rgb.markup[0],
    )

    alpha = prepared[3]

    assert np.min(alpha) >= 0
    assert np.max(alpha) <= 1
    assert np.any(alpha > 0)


def test_prepare_pair_uses_different_source_boxes(images):
    ir, rgb = images

    alg = ObjectCopyPaste(
        scale_factor=1.0,
        angle=0,
        mask_mode="rectangle",
    )

    ir_patch, rgb_patch, _, _ = alg._prepare_pair(
        ir.image,
        rgb.image,
        ir.markup[0],
        rgb.markup[0],
    )

    # Значения внутри объектов различаются.
    assert rgb_patch[25, 20].tolist() == [220, 100, 50]
    assert ir_patch[25, 20] == 190


# ============================================================
# 7. Альфа-смешивание
# ============================================================

def test_paste_rgb():
    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    patch = np.full(
        (20, 30, 3),
        200,
        dtype=np.uint8,
    )

    alpha = np.ones(
        (20, 30),
        dtype=np.float32,
    )

    result = ObjectCopyPaste._paste(
        image, patch, alpha, 10, 15
    )

    assert np.all(
        result[15:35, 10:40] == 200
    )
    assert np.all(image == 0)


def test_paste_ir():
    image = np.zeros(
        (100, 100),
        dtype=np.uint8,
    )

    patch = np.full(
        (20, 30),
        180,
        dtype=np.uint8,
    )

    alpha = np.ones(
        (20, 30),
        dtype=np.float32,
    )

    result = ObjectCopyPaste._paste(
        image, patch, alpha, 10, 15
    )

    assert np.all(
        result[15:35, 10:40] == 180
    )


def test_paste_zero_alpha():
    image = np.full(
        (100, 100, 3),
        50,
        dtype=np.uint8,
    )

    patch = np.full(
        (20, 30, 3),
        200,
        dtype=np.uint8,
    )

    alpha = np.zeros(
        (20, 30),
        dtype=np.float32,
    )

    result = ObjectCopyPaste._paste(
        image, patch, alpha, 10, 15
    )

    assert np.array_equal(
        result, image
    )


def test_paste_half_alpha():
    image = np.zeros(
        (50, 50),
        dtype=np.uint8,
    )

    patch = np.full(
        (10, 10),
        200,
        dtype=np.uint8,
    )

    alpha = np.full(
        (10, 10),
        0.5,
        dtype=np.float32,
    )

    result = ObjectCopyPaste._paste(
        image, patch, alpha, 5, 5
    )

    assert np.all(
        result[5:15, 5:15] == 100
    )


# ============================================================
# 8. Основная функция apply()
# ============================================================

def test_apply_returns_data_elements(images, algorithm):
    ir, rgb = images

    result_ir, result_rgb = algorithm.apply(ir, rgb)

    assert isinstance(result_ir, DataElement)
    assert isinstance(result_rgb, DataElement)
    assert result_ir.is_ir is True
    assert result_rgb.is_ir is False


def test_apply_preserves_image_dimensions(images, algorithm):
    ir, rgb = images

    result_ir, result_rgb = algorithm.apply(ir, rgb)

    assert result_ir.image.shape == ir.image.shape
    assert result_rgb.image.shape == rgb.image.shape


def test_apply_preserves_uint8(images, algorithm):
    ir, rgb = images

    result_ir, result_rgb = algorithm.apply(ir, rgb)

    assert result_ir.image.dtype == np.uint8
    assert result_rgb.image.dtype == np.uint8


def test_apply_does_not_modify_original_images(images, algorithm):
    ir, rgb = images

    original_ir = ir.image.copy()
    original_rgb = rgb.image.copy()

    algorithm.apply(ir, rgb)

    assert np.array_equal(
        ir.image, original_ir
    )
    assert np.array_equal(
        rgb.image, original_rgb
    )


def test_apply_does_not_modify_original_markup(images, algorithm):
    ir, rgb = images

    original_ir_markup = copy.deepcopy(ir.markup)
    original_rgb_markup = copy.deepcopy(rgb.markup)

    algorithm.apply(ir, rgb)

    assert ir.markup == original_ir_markup
    assert rgb.markup == original_rgb_markup


def test_apply_adds_one_object(images, algorithm):
    ir, rgb = images

    result_ir, result_rgb = algorithm.apply(ir, rgb)

    assert len(result_rgb.markup) == 2
    assert len(result_ir.markup) == 2


def test_apply_changes_rgb_and_ir(images, algorithm):
    ir, rgb = images

    result_ir, result_rgb = algorithm.apply(ir, rgb)

    assert not np.array_equal(
        rgb.image, result_rgb.image
    )
    assert not np.array_equal(
        ir.image, result_ir.image
    )


def test_apply_new_bbox_inside_image(images, algorithm):
    ir, rgb = images

    result_ir, result_rgb = algorithm.apply(ir, rgb)

    new_rgb = result_rgb.markup[-1]
    new_ir = result_ir.markup[-1]

    assert bbox_inside_image(
        new_rgb, result_rgb.image
    )

    assert bbox_inside_image(
        new_ir, result_ir.image
    )


def test_apply_new_bbox_paired(images, algorithm):
    ir, rgb = images

    result_ir, result_rgb = algorithm.apply(ir, rgb)

    new_ir = result_ir.markup[-1]
    new_rgb = result_rgb.markup[-1]

    for key in ("x", "y", "width", "height"):
        assert new_ir[key] == new_rgb[key]


def test_apply_new_object_metadata(images, algorithm):
    ir, rgb = images

    result_ir, result_rgb = algorithm.apply(ir, rgb)

    for item in (
        result_ir.markup[-1],
        result_rgb.markup[-1],
    ):
        assert item["track_id"] == "copy_1"
        assert item["class_id"] == 1
        assert item["image_n"] == 1
        assert item["pair_id"] == 1
        assert item["iscrowd"] == 0
        assert item["is_occlured"] is False
        assert item["is_truncated"] is False
        assert isinstance(item["id"], int)


def test_apply_respects_iou(images, algorithm):
    ir, rgb = images

    result_ir, result_rgb = algorithm.apply(ir, rgb)

    new_bbox = result_rgb.markup[-1]

    for old_bbox in rgb.markup + ir.markup:
        assert ObjectCopyPaste._iou(
            new_bbox,
            old_bbox,
        ) < 0.3


def test_apply_is_deterministic(images):
    ir, rgb = images

    alg1 = ObjectCopyPaste(
        seed=123,
        mask_mode="rectangle",
    )
    alg2 = ObjectCopyPaste(
        seed=123,
        mask_mode="rectangle",
    )

    ir1, rgb1 = alg1.apply(ir, rgb)
    ir2, rgb2 = alg2.apply(ir, rgb)

    assert np.array_equal(rgb1.image, rgb2.image)
    assert np.array_equal(ir1.image, ir2.image)
    assert rgb1.markup == rgb2.markup
    assert ir1.markup == ir2.markup


def test_apply_empty_markup(images, algorithm):
    ir, rgb = images

    ir.markup = []
    rgb.markup = []

    result_ir, result_rgb = algorithm.apply(ir, rgb)

    assert result_ir.markup == []
    assert result_rgb.markup == []

    assert np.array_equal(
        result_ir.image, ir.image
    )
    assert np.array_equal(
        result_rgb.image, rgb.image
    )


def test_apply_no_matching_objects(images, algorithm):
    ir, rgb = images

    ir.markup[0]["track_id"] = 999

    result_ir, result_rgb = algorithm.apply(ir, rgb)

    assert len(result_ir.markup) == 1
    assert len(result_rgb.markup) == 1

    assert np.array_equal(
        result_ir.image, ir.image
    )
    assert np.array_equal(
        result_rgb.image, rgb.image
    )


def test_apply_rejects_mismatched_image_sizes(images, algorithm):
    ir, rgb = images

    ir.image = ir.image[:100, :100]

    with pytest.raises(ValueError):
        algorithm.apply(ir, rgb)


def test_apply_rejects_invalid_rgb(images, algorithm):
    ir, rgb = images

    rgb.image = np.zeros(
        (240, 320),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        algorithm.apply(ir, rgb)


def test_apply_rejects_invalid_ir(images, algorithm):
    ir, rgb = images

    ir.image = np.zeros(
        (240, 320, 3),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        algorithm.apply(ir, rgb)


def test_apply_rejects_invalid_dtype(images, algorithm):
    ir, rgb = images

    rgb.image = rgb.image.astype(np.float32)

    with pytest.raises(ValueError):
        algorithm.apply(ir, rgb)


def test_apply_preserves_existing_annotations(images, algorithm):
    ir, rgb = images

    result_ir, result_rgb = algorithm.apply(ir, rgb)

    assert result_ir.markup[0] == ir.markup[0]
    assert result_rgb.markup[0] == rgb.markup[0]


# ============================================================
# 9. Уникальные идентификаторы
# ============================================================

def test_new_id_empty():
    assert ObjectCopyPaste._new_id([]) == 1


def test_new_id_existing():
    markup = [
        {"id": 3},
        {"id": 7},
        {"id": 12},
    ]

    assert ObjectCopyPaste._new_id(markup) == 13


def test_new_id_ignores_invalid():
    markup = [
        {"id": "abc"},
        {"id": None},
        {"id": 5},
    ]

    assert ObjectCopyPaste._new_id(markup) == 6


# ============================================================
# 10. Поиск позиции для вставки
# ============================================================

def test_find_position_inside_frame():
    alg = ObjectCopyPaste(
        seed=42,
        max_iou=0.3,
    )

    rng = np.random.default_rng(42)

    local_bbox = {
        "x": 0,
        "y": 0,
        "width": 30,
        "height": 40,
    }

    position = alg._find_position(
        rng,
        30,
        40,
        320,
        240,
        local_bbox,
        [],
    )

    assert position is not None

    x, y, bbox = position

    assert 0 <= x <= 290
    assert 0 <= y <= 200
    assert bbox_inside_image(
        bbox,
        np.zeros((240, 320), dtype=np.uint8),
    )


def test_find_position_patch_too_large():
    alg = ObjectCopyPaste()

    rng = np.random.default_rng(42)

    local_bbox = {
        "x": 0,
        "y": 0,
        "width": 400,
        "height": 400,
    }

    position = alg._find_position(
        rng,
        400,
        400,
        320,
        240,
        local_bbox,
        [],
    )

    assert position is None


def test_find_position_no_available_space():
    alg = ObjectCopyPaste(
        max_attempts=10,
    )

    rng = np.random.default_rng(42)

    local_bbox = {
        "x": 0,
        "y": 0,
        "width": 30,
        "height": 40,
    }

    existing = [{
        "x": 0,
        "y": 0,
        "width": 320,
        "height": 240,
    }]

    position = alg._find_position(
        rng,
        30,
        40,
        320,
        240,
        local_bbox,
        existing,
    )

    # Здесь IoU с огромной рамкой может быть
    # меньше 0.3. Поэтому проверяем не запрет
    # вставки, а корректность результата.
    if position is not None:
        _, _, bbox = position
        assert ObjectCopyPaste._iou(
            bbox, existing[0]
        ) < 0.3


# ============================================================
# 11. Проверка GrabCut и OpenCV
# ============================================================

def test_opencv_available():
    assert hasattr(cv2, "grabCut")


def test_grabcut_with_realistic_synthetic_object():
    height, width = 180, 180

    rgb = np.full(
        (height, width, 3),
        [40, 80, 40],
        dtype=np.uint8,
    )

    # Светлый силуэт на тёмном фоне.
    cv2.ellipse(
        rgb,
        (90, 75),
        (20, 45),
        0,
        0,
        360,
        (220, 180, 130),
        -1,
    )

    bbox = {
        "x": 65,
        "y": 25,
        "width": 50,
        "height": 100,
    }

    alg = ObjectCopyPaste(
        mask_mode="grabcut",
    )

    mask = alg._source_mask(
        rgb,
        bbox,
    )

    assert mask is not None
    assert mask.shape == (100, 50)
    assert np.count_nonzero(mask) > 0


# ============================================================
# 12. Интеграционная проверка CAMEL-подобных данных
# ============================================================

def test_camel_different_rgb_ir_boxes(images):
    ir, rgb = images

    assert rgb.markup[0]["x"] != ir.markup[0]["x"]
    assert rgb.markup[0]["y"] != ir.markup[0]["y"]

    alg = ObjectCopyPaste(
        seed=42,
        scale_factor=1.2,
        angle=15,
        feather=8,
        max_objects=1,
        mask_mode="grabcut",
    )

    result_ir, result_rgb = alg.apply(
        ir,
        rgb,
    )

    assert len(result_ir.markup) == 2
    assert len(result_rgb.markup) == 2

    assert result_ir.image.shape == ir.image.shape
    assert result_rgb.image.shape == rgb.image.shape

    assert not np.array_equal(
        result_ir.image, ir.image
    )
    assert not np.array_equal(
        result_rgb.image, rgb.image
    )
