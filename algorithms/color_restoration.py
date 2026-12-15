
import numpy as np
from PIL import Image, ImageFilter

from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement


class ColorRestoration(AbstractAlgorithm):
    """
    Восстановление цвета по эталонному RGB-изображению.

    Использует:
    1. Индексную таблицу яркости.
    2. Среднюю яркость окрестности 9x9.
    3. Сглаживание цветовых компонент.

    IR и разметка не изменяются.
    """

    def __init__(
        self,
        reference_image,
        name="ColorRestoration",
        seed=0,
        neighborhood_size=9,
        smoothing_sigma=1.5,
    ):
        super().__init__(
            name=name,
            seed=seed,
            neighborhood_size=neighborhood_size,
            smoothing_sigma=smoothing_sigma,
        )

        self.reference_image = self._validate_image(
            reference_image
        ).copy()

    @staticmethod
    def _validate_image(image):
        if not isinstance(image, np.ndarray):
            raise ValueError("Ожидается numpy-массив")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                "Ожидается изображение (H, W, 3)"
            )

        if image.size == 0 or image.dtype != np.uint8:
            raise ValueError(
                "Изображение должно быть непустым uint8"
            )

        return image

    def set_params(self, **params):
        allowed = {
            "neighborhood_size",
            "smoothing_sigma",
        }

        for key in params:
            if key not in allowed:
                raise ValueError(
                    f"Неизвестный параметр: {key}"
                )

        updated = self.params
        updated.update(params)

        size = updated.get("neighborhood_size", 9)
        sigma = updated.get("smoothing_sigma", 1.5)

        if (
            not isinstance(size, int)
            or isinstance(size, bool)
            or size < 3
            or size % 2 == 0
        ):
            raise ValueError(
                "neighborhood_size должен быть нечётным >= 3"
            )

        if (
            not isinstance(sigma, (int, float))
            or isinstance(sigma, bool)
            or not np.isfinite(sigma)
            or sigma <= 0
        ):
            raise ValueError(
                "smoothing_sigma должен быть > 0"
            )

        self._params = updated
        return self

    @staticmethod
    def _to_gray(image):
        rgb = image.astype(np.float64)

        gray = (
            0.299 * rgb[:, :, 0]
            + 0.587 * rgb[:, :, 1]
            + 0.114 * rgb[:, :, 2]
        )

        return np.rint(gray).astype(np.uint8)

    @staticmethod
    def _local_mean(gray, size):
        """
        Средняя яркость в квадратной окрестности.
        Для size=9 используется окно 9x9.
        """

        pil_image = Image.fromarray(gray)

        filtered = pil_image.filter(
            ImageFilter.BoxBlur((size - 1) / 2)
        )

        return np.asarray(filtered, dtype=np.uint8)

    def _build_color_table(self):
        """
        Таблица [яркость, яркость окружения] -> цвет.

        Вторую характеристику делим на 16 интервалов.
        Цвет храним в YCbCr: восстанавливаем только Cb и Cr.
        """

        reference = self.reference_image

        gray = self._to_gray(reference)
        local = self._local_mean(
            gray,
            self.get_param("neighborhood_size", 9),
        )

        ycbcr = np.asarray(
            Image.fromarray(reference).convert("YCbCr")
        )

        chroma = ycbcr[:, :, 1:3].astype(np.float64)

        brightness = gray.ravel().astype(np.int32)
        context = (local.ravel() // 16).astype(np.int32)

        sums = np.zeros((256, 16, 2), dtype=np.float64)
        counts = np.zeros((256, 16), dtype=np.int64)

        np.add.at(
            counts,
            (brightness, context),
            1,
        )

        for channel in range(2):
            np.add.at(
                sums[:, :, channel],
                (brightness, context),
                chroma[:, :, channel].ravel(),
            )

        valid = counts > 0

        table = np.zeros((256, 16, 2), dtype=np.float64)

        table[valid] = (
            sums[valid] / counts[valid, None]
        )

        # Для отсутствующих сочетаний признаков
        # используем ближайшую заполненную ячейку.
        known = np.argwhere(valid)
        missing = np.argwhere(~valid)

        for y, context_bin in missing:
            distance = (
                (known[:, 0] - y) ** 2
                + (16 * (known[:, 1] - context_bin)) ** 2
            )

            nearest = known[np.argmin(distance)]

            table[y, context_bin] = table[
                nearest[0], nearest[1]
            ]

        return table

    def _apply_to_image(self, image):
        image = self._validate_image(image)

        gray = self._to_gray(image)

        local = self._local_mean(
            gray,
            self.get_param("neighborhood_size", 9),
        )

        table = self._build_color_table()

        context = local // 16

        # Восстанавливаем две цветовые компоненты.
        chroma = table[gray, context].copy()

        sigma = self.get_param("smoothing_sigma", 1.5)

        # Обязательное сглаживание восстановленного цвета.
        for channel in range(2):
            component = np.rint(
                np.clip(chroma[:, :, channel], 0, 255)
            ).astype(np.uint8)

            smoothed = Image.fromarray(component).filter(
                ImageFilter.GaussianBlur(radius=sigma)
            )

            chroma[:, :, channel] = np.asarray(smoothed)

        # Яркость берём из исходного серого изображения.
        ycbcr_result = np.dstack([
            gray,
            chroma[:, :, 0],
            chroma[:, :, 1],
        ])

        ycbcr_result = np.rint(
            np.clip(ycbcr_result, 0, 255)
        ).astype(np.uint8)

        result = Image.fromarray(
            ycbcr_result,
            mode="YCbCr",
        ).convert("RGB")

        return np.asarray(result).copy()

    def apply(
        self,
        ir: DataElement,
        rgb: DataElement,
    ) -> tuple[DataElement, DataElement]:

        restored = self._apply_to_image(rgb.image)

        new_ir = DataElement(
            ir.image.copy(),
            [item.copy() for item in ir.markup],
            ir.is_ir,
        )

        new_rgb = DataElement(
            restored,
            [item.copy() for item in rgb.markup],
            rgb.is_ir,
        )

        return new_ir, new_rgb

    def describe(self):
        return (
            "Восстановление цветности по эталонному RGB: "
            "индексная таблица яркости, статистика "
            "окрестности и обязательное сглаживание цвета."
        )
