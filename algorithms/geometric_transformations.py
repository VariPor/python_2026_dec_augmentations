
import math

import numpy as np
from PIL import Image

from algorithms.abstract_algorithm import (
    AbstractAlgorithm,
    DataElement,
)


class GeometricTransformations(AbstractAlgorithm):
    """
    Семь геометрических преобразований для пары RGB/IR.

    Режимы:
        horizontal_flip
        vertical_flip
        rotate
        translate
        scale
        shear
        crop

    Координаты bbox:
        x, y, width, height

    При невозможности сохранить объект достаточно
    крупным преобразование отменяется для всей пары.
    """

    MODES = (
        "horizontal_flip",
        "vertical_flip",
        "rotate",
        "translate",
        "scale",
        "shear",
        "crop",
    )

    def __init__(
        self,
        name="GeometricTransformations",
        seed=42,
        mode="horizontal_flip",
        angle=15.0,
        dx=15,
        dy=10,
        scale_factor=0.9,
        shear_factor=0.15,
        crop_fraction=0.9,
        min_bbox_size=4,
    ):
        super().__init__(
            name=name,
            seed=seed,
            mode=mode,
            angle=angle,
            dx=dx,
            dy=dy,
            scale_factor=scale_factor,
            shear_factor=shear_factor,
            crop_fraction=crop_fraction,
            min_bbox_size=min_bbox_size,
        )

    def set_params(self, **params):
        allowed = {
            "mode",
            "angle",
            "dx",
            "dy",
            "scale_factor",
            "shear_factor",
            "crop_fraction",
            "min_bbox_size",
        }

        for key in params:
            if key not in allowed:
                raise ValueError(
                    f"Неизвестный параметр: {key}"
                )

        updated = self.params
        updated.update(params)

        if updated.get("mode", "horizontal_flip") not in self.MODES:
            raise ValueError("Недопустимый режим")

        numeric = (
            "angle",
            "dx",
            "dy",
            "scale_factor",
            "shear_factor",
            "crop_fraction",
        )

        for key in numeric:
            value = updated.get(key)

            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"{key} должен быть конечным числом"
                )

        if updated["scale_factor"] <= 0:
            raise ValueError(
                "scale_factor должен быть положительным"
            )

        if not 0 < updated["crop_fraction"] <= 1:
            raise ValueError(
                "crop_fraction должен быть в диапазоне (0, 1]"
            )

        min_size = updated["min_bbox_size"]

        if (
            not isinstance(min_size, (int, float))
            or isinstance(min_size, bool)
            or not math.isfinite(min_size)
            or min_size <= 0
        ):
            raise ValueError(
                "min_bbox_size должен быть положительным"
            )

        self._params = updated
        return self

    @staticmethod
    def _validate_image(image):
        if not isinstance(image, np.ndarray):
            raise ValueError("Ожидается numpy-массив")

        if image.dtype != np.uint8 or image.size == 0:
            raise ValueError(
                "Ожидается непустое изображение uint8"
            )

        if image.ndim == 2:
            return image

        if image.ndim == 3 and image.shape[2] in (1, 3):
            return image

        raise ValueError(
            "Ожидается изображение (H,W), (H,W,1) "
            "или (H,W,3)"
        )

    @staticmethod
    def _translate(tx, ty):
        return np.array([
            [1.0, 0.0, tx],
            [0.0, 1.0, ty],
            [0.0, 0.0, 1.0],
        ])

    @staticmethod
    def _scale(sx, sy):
        return np.array([
            [sx, 0.0, 0.0],
            [0.0, sy, 0.0],
            [0.0, 0.0, 1.0],
        ])

    def _matrix(self, width, height):
        mode = self.get_param("mode", "horizontal_flip")

        if mode == "horizontal_flip":
            return np.array([
                [-1.0, 0.0, float(width)],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ])

        if mode == "vertical_flip":
            return np.array([
                [1.0, 0.0, 0.0],
                [0.0, -1.0, float(height)],
                [0.0, 0.0, 1.0],
            ])

        if mode == "translate":
            return self._translate(
                self.get_param("dx", 15),
                self.get_param("dy", 10),
            )

        cx = width / 2.0
        cy = height / 2.0

        to_center = self._translate(-cx, -cy)
        from_center = self._translate(cx, cy)

        if mode == "rotate":
            angle = math.radians(
                self.get_param("angle", 15.0)
            )

            c = math.cos(angle)
            s = math.sin(angle)

            # Положительный угол — визуально
            # против часовой стрелки.
            local = np.array([
                [c, s, 0.0],
                [-s, c, 0.0],
                [0.0, 0.0, 1.0],
            ])

        elif mode == "scale":
            factor = self.get_param(
                "scale_factor", 0.9
            )
            local = self._scale(factor, factor)

        elif mode == "shear":
            factor = self.get_param(
                "shear_factor", 0.15
            )
            local = np.array([
                [1.0, factor, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ])

        elif mode == "crop":
            fraction = self.get_param(
                "crop_fraction", 0.9
            )

            local = self._scale(
                1.0 / fraction,
                1.0 / fraction,
            )

        else:
            raise ValueError("Недопустимый режим")

        return from_center @ local @ to_center

    @staticmethod
    def _transform_image(image, matrix):
        """
        Pillow использует обратное преобразование:
        координаты результата -> координаты источника.
        """

        height, width = image.shape[:2]

        inverse = np.linalg.inv(matrix)

        coefficients = (
            float(inverse[0, 0]),
            float(inverse[0, 1]),
            float(inverse[0, 2]),
            float(inverse[1, 0]),
            float(inverse[1, 1]),
            float(inverse[1, 2]),
        )

        single_channel = (
            image.ndim == 3 and image.shape[2] == 1
        )

        source = (
            image[:, :, 0]
            if single_channel
            else image
        )

        pil_image = Image.fromarray(source)

        transformed = pil_image.transform(
            (width, height),
            Image.Transform.AFFINE,
            coefficients,
            resample=Image.Resampling.BILINEAR,
            fillcolor=0,
        )

        result = np.asarray(transformed).copy()

        if single_channel:
            result = result[:, :, None]

        return result

    @staticmethod
    def _transform_bbox(item, matrix, width, height):
        """
        Пересчитывает bbox через четыре угла.

        Для поворота и shear возвращает
        осевой прямоугольник, охватывающий
        преобразованный объект.
        """

        x = float(item["x"])
        y = float(item["y"])
        w = float(item["width"])
        h = float(item["height"])

        if not all(
            math.isfinite(v) for v in (x, y, w, h)
        ):
            raise ValueError(
                "Координаты bbox должны быть конечными"
            )

        if w <= 0 or h <= 0:
            raise ValueError(
                "Ширина и высота bbox должны быть положительными"
            )

        corners = np.array([
            [x, y, 1.0],
            [x + w, y, 1.0],
            [x, y + h, 1.0],
            [x + w, y + h, 1.0],
        ]).T

        transformed = matrix @ corners

        xs = transformed[0]
        ys = transformed[1]

        x1 = max(0.0, float(xs.min()))
        y1 = max(0.0, float(ys.min()))
        x2 = min(float(width), float(xs.max()))
        y2 = min(float(height), float(ys.max()))

        if x2 <= x1 or y2 <= y1:
            return None

        new_item = item.copy()

        new_item["x"] = x1
        new_item["y"] = y1
        new_item["width"] = x2 - x1
        new_item["height"] = y2 - y1

        return new_item

    def _transform_markup(
        self,
        markup,
        matrix,
        width,
        height,
    ):
        result = []
        min_size = self.get_param(
            "min_bbox_size", 4
        )

        for item in markup:
            transformed = self._transform_bbox(
                item,
                matrix,
                width,
                height,
            )

            if transformed is None:
                return None

            if (
                transformed["width"] < min_size
                or transformed["height"] < min_size
            ):
                return None

            result.append(transformed)

        return result

    def apply(
        self,
        ir: DataElement,
        rgb: DataElement,
    ) -> tuple[DataElement, DataElement]:

        self._validate_image(ir.image)
        self._validate_image(rgb.image)

        if ir.image.shape[:2] != rgb.image.shape[:2]:
            raise ValueError(
                "Размеры RGB и IR должны совпадать "
                "для согласованного преобразования"
            )

        height, width = rgb.image.shape[:2]

        matrix = self._matrix(width, height)

        ir_markup = self._transform_markup(
            ir.markup,
            matrix,
            width,
            height,
        )

        rgb_markup = self._transform_markup(
            rgb.markup,
            matrix,
            width,
            height,
        )

        # Если хотя бы один bbox исчез или стал
        # слишком маленьким, отменяем преобразование
        # для обеих модальностей.
        if ir_markup is None or rgb_markup is None:
            return (
                DataElement(
                    ir.image.copy(),
                    [item.copy() for item in ir.markup],
                    ir.is_ir,
                ),
                DataElement(
                    rgb.image.copy(),
                    [item.copy() for item in rgb.markup],
                    rgb.is_ir,
                ),
            )

        transformed_ir = self._transform_image(
            ir.image,
            matrix,
        )

        transformed_rgb = self._transform_image(
            rgb.image,
            matrix,
        )

        return (
            DataElement(
                transformed_ir,
                ir_markup,
                ir.is_ir,
            ),
            DataElement(
                transformed_rgb,
                rgb_markup,
                rgb.is_ir,
            ),
        )

    def describe(self):
        return (
            "Семь согласованных геометрических "
            "преобразований RGB/IR: отражения, "
            "поворот, сдвиг, масштабирование, "
            "shear и crop. Bounding box "
            "пересчитываются автоматически."
        )
