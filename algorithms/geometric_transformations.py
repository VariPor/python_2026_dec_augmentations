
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
        min_visibility=0.5,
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
            min_visibility=min_visibility,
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
            "min_visibility",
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

        visibility = updated.get("min_visibility", 0.5)
        if (
            not isinstance(visibility, (int, float))
            or isinstance(visibility, bool)
            or not math.isfinite(visibility)
            or not 0 < visibility <= 1
        ):
            raise ValueError(
                "min_visibility должен быть в диапазоне (0, 1]"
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
    def _polygon_area(points):
        """Площадь многоугольника по формуле Гаусса."""
        points = np.asarray(points, dtype=np.float64)

        if len(points) < 3:
            return 0.0

        x = points[:, 0]
        y = points[:, 1]

        return 0.5 * abs(
            np.dot(x, np.roll(y, -1))
            - np.dot(y, np.roll(x, -1))
        )

    @staticmethod
    def _clip_polygon(points, width, height):
        """Отсечение многоугольника границами кадра."""
        polygon = [
            np.asarray(p, dtype=np.float64)
            for p in points
        ]

        boundaries = (
            (0, 0.0, True),
            (0, float(width), False),
            (1, 0.0, True),
            (1, float(height), False),
        )

        for axis, boundary, keep_greater in boundaries:
            if not polygon:
                break

            def inside(point):
                return (
                    point[axis] >= boundary
                    if keep_greater
                    else point[axis] <= boundary
                )

            def intersection(a, b):
                delta = b[axis] - a[axis]

                if abs(delta) < 1e-12:
                    return a.copy()

                t = np.clip(
                    (boundary - a[axis]) / delta,
                    0.0,
                    1.0,
                )

                return a + t * (b - a)

            result = []
            previous = polygon[-1]

            for current in polygon:
                previous_inside = inside(previous)
                current_inside = inside(current)

                if current_inside:
                    if not previous_inside:
                        result.append(
                            intersection(previous, current)
                        )
                    result.append(current)

                elif previous_inside:
                    result.append(
                        intersection(previous, current)
                    )

                previous = current

            polygon = result

        return np.asarray(
            polygon,
            dtype=np.float64,
        ).reshape(-1, 2)

    @classmethod
    def _transform_bbox(
        cls,
        item,
        matrix,
        width,
        height,
        min_visibility=0.5,
    ):
        """Пересчёт bbox и проверка доли видимого многоугольника."""
        x = float(item["x"])
        y = float(item["y"])
        w = float(item["width"])
        h = float(item["height"])

        if not all(
            math.isfinite(v)
            for v in (x, y, w, h)
        ):
            raise ValueError(
                "Координаты bbox должны быть конечными"
            )

        if w <= 0 or h <= 0:
            raise ValueError(
                "Размеры bbox должны быть положительными"
            )

        corners = np.array([
            [x, y, 1.0],
            [x + w, y, 1.0],
            [x + w, y + h, 1.0],
            [x, y + h, 1.0],
        ], dtype=np.float64)

        transformed = (
            matrix @ corners.T
        ).T[:, :2]

        full_area = cls._polygon_area(transformed)

        if full_area <= 1e-12:
            return None

        visible_polygon = cls._clip_polygon(
            transformed,
            width,
            height,
        )

        visible_area = cls._polygon_area(
            visible_polygon
        )

        if (
            visible_area <= 1e-12
            or visible_area / full_area + 1e-12 < min_visibility
        ):
            return None

        x1 = max(
            0.0,
            float(visible_polygon[:, 0].min()),
        )
        y1 = max(
            0.0,
            float(visible_polygon[:, 1].min()),
        )
        x2 = min(
            float(width),
            float(visible_polygon[:, 0].max()),
        )
        y2 = min(
            float(height),
            float(visible_polygon[:, 1].max()),
        )

        if x2 <= x1 or y2 <= y1:
            return None

        new_item = item.copy()

        new_item.update(
            x=x1,
            y=y1,
            width=x2 - x1,
            height=y2 - y1,
        )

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
                min_visibility=self.get_param(
                    "min_visibility", 0.5
                ),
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
                    [
                        item.copy()
                        for item in ir.markup
                    ],
                    ir.is_ir,
                ),
                DataElement(
                    rgb.image.copy(),
                    [
                        item.copy()
                        for item in rgb.markup
                    ],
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
            "пересчитываются с контролем видимой площади."
        )
