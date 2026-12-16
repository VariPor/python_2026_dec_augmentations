
import numpy as np
import pytest

from algorithms.abstract_algorithm import DataElement
from algorithms.geometric_transformations import (
    GeometricTransformations,
)


def bbox(x=20, y=20, w=20, h=20):
    return {
        "x": x,
        "y": y,
        "width": w,
        "height": h,
    }


def test_full_visibility():
    result = GeometricTransformations._transform_bbox(
        bbox(),
        np.eye(3),
        100,
        100,
        0.5,
    )

    assert result is not None
    assert result["width"] == 20
    assert result["height"] == 20


def test_half_visibility_allowed():
    matrix = GeometricTransformations._translate(70, 0)

    result = GeometricTransformations._transform_bbox(
        bbox(),
        matrix,
        100,
        100,
        0.5,
    )

    assert result is not None
    assert result["x"] == 90
    assert result["width"] == 10


def test_quarter_visibility_rejected():
    matrix = GeometricTransformations._translate(75, 0)

    assert GeometricTransformations._transform_bbox(
        bbox(),
        matrix,
        100,
        100,
        0.5,
    ) is None


def test_rotation_fully_inside():
    angle = np.deg2rad(30)

    matrix = np.array([
        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle), np.cos(angle), 0],
        [0, 0, 1],
    ])

    assert GeometricTransformations._transform_bbox(
        bbox(30, 30, 10, 10),
        matrix,
        100,
        100,
        0.99,
    ) is not None


def test_invalid_visibility():
    for value in (
        0,
        -0.1,
        1.1,
        float("nan"),
        True,
    ):
        with pytest.raises(ValueError):
            GeometricTransformations(
                min_visibility=value
            )


def test_rejected_pair_is_unchanged():
    algorithm = GeometricTransformations(
        mode="translate",
        dx=75,
        dy=0,
        min_visibility=0.5,
    )

    ir_image = np.full(
        (100, 100),
        80,
        dtype=np.uint8,
    )

    rgb_image = np.full(
        (100, 100, 3),
        120,
        dtype=np.uint8,
    )

    markup = [bbox()]

    new_ir, new_rgb = algorithm.apply(
        DataElement(
            ir_image,
            markup,
            True,
        ),
        DataElement(
            rgb_image,
            markup,
            False,
        ),
    )

    assert np.array_equal(
        new_ir.image,
        ir_image,
    )

    assert np.array_equal(
        new_rgb.image,
        rgb_image,
    )

    assert new_ir.markup == markup
    assert new_rgb.markup == markup
