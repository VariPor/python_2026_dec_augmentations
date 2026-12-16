
import numpy as np
from PIL import Image


class ObjectScaleNormalization:
    """
    Масштабная нормализация парных RGB/IR объектов
    перед вставкой в другую сцену.

    scale_factor: от 0.7 до 1.3.
    """

    def __init__(self, scale_factor=1.0):
        self.set_scale_factor(scale_factor)

    def set_scale_factor(self, scale_factor):
        if (
            isinstance(scale_factor, bool)
            or not isinstance(scale_factor, (int, float))
            or not np.isfinite(scale_factor)
            or not 0.7 <= scale_factor <= 1.3
        ):
            raise ValueError(
                "scale_factor должен быть в диапазоне [0.7, 1.3]"
            )

        self.scale_factor = float(scale_factor)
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
            return

        if image.ndim == 3 and image.shape[2] == 3:
            return

        raise ValueError(
            "Ожидается изображение (H, W) или (H, W, 3)"
        )

    @staticmethod
    def _extract(image, bbox):
        height, width = image.shape[:2]

        required = ("x", "y", "width", "height")

        if not isinstance(bbox, dict):
            raise ValueError("bbox должен быть словарём")

        if not all(key in bbox for key in required):
            raise ValueError("В bbox отсутствуют координаты")

        values = [bbox[key] for key in required]

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and np.isfinite(value)
            for value in values
        ):
            raise ValueError(
                "Координаты bbox должны быть конечными числами"
            )

        x, y, w, h = map(float, values)

        if w <= 0 or h <= 0:
            raise ValueError(
                "Размеры bbox должны быть положительными"
            )

        x1 = max(0, int(np.floor(x)))
        y1 = max(0, int(np.floor(y)))
        x2 = min(width, int(np.ceil(x + w)))
        y2 = min(height, int(np.ceil(y + h)))

        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                "bbox не пересекается с изображением"
            )

        return image[y1:y2, x1:x2].copy()

    @staticmethod
    def _resize(image, width, height):
        pil_image = Image.fromarray(image)

        resized = pil_image.resize(
            (width, height),
            resample=Image.Resampling.BILINEAR,
        )

        return np.asarray(resized).copy()

    def prepare(self, ir_image, rgb_image, bbox):
        """
        Подготавливает пару фрагментов для Copy-Paste.

        Возвращает:
            ir_patch
            rgb_patch
            new_bbox_size

        Исходные изображения не изменяются.
        """

        self._validate_image(ir_image)
        self._validate_image(rgb_image)

        if ir_image.shape[:2] != rgb_image.shape[:2]:
            raise ValueError(
                "Размеры RGB и IR должны совпадать"
            )

        if rgb_image.ndim != 3:
            raise ValueError(
                "RGB должен иметь форму (H, W, 3)"
            )

        ir_patch = self._extract(ir_image, bbox)
        rgb_patch = self._extract(rgb_image, bbox)

        original_height, original_width = (
            rgb_patch.shape[:2]
        )

        new_width = max(
            1,
            int(round(original_width * self.scale_factor)),
        )

        new_height = max(
            1,
            int(round(original_height * self.scale_factor)),
        )

        ir_patch = self._resize(
            ir_patch,
            new_width,
            new_height,
        )

        rgb_patch = self._resize(
            rgb_patch,
            new_width,
            new_height,
        )

        new_bbox_size = {
            "width": new_width,
            "height": new_height,
        }

        return ir_patch, rgb_patch, new_bbox_size

    def describe(self):
        return (
            "Нормализация масштаба парных RGB/IR объектов "
            "перед Copy-Paste. Коэффициент 0.7..1.3."
        )
