
import numpy as np

from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement


class SobelPrewittUnsharp(AbstractAlgorithm):
    """
    Повышение резкости RGB-изображения.

    Режимы:
    - sobel: усиление границ по оператору Собеля;
    - prewitt: усиление границ по оператору Прюитта;
    - unsharp: нерезкое маскирование.

    IR и разметка сохраняются.
    """

    MODES = ("sobel", "prewitt", "unsharp")

    SOBEL_X = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1],
    ], dtype=np.float64)

    SOBEL_Y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1],
    ], dtype=np.float64)

    PREWITT_X = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1],
    ], dtype=np.float64)

    PREWITT_Y = np.array([
        [-1, -1, -1],
        [0, 0, 0],
        [1, 1, 1],
    ], dtype=np.float64)

    def __init__(
        self,
        name="SobelPrewittUnsharp",
        seed=0,
        mode="unsharp",
        k=0.4,
        sigma=1.0,
    ):
        super().__init__(
            name=name,
            seed=seed,
            mode=mode,
            k=k,
            sigma=sigma,
        )

    def set_params(self, **params):
        allowed = {"mode", "k", "sigma"}

        for key in params:
            if key not in allowed:
                raise ValueError(
                    f"Неизвестный параметр: {key}"
                )

        updated = self.params
        updated.update(params)

        mode = updated.get("mode", "unsharp")
        k = updated.get("k", 0.4)
        sigma = updated.get("sigma", 1.0)

        if mode not in self.MODES:
            raise ValueError(
                f"mode должен быть одним из {self.MODES}"
            )

        if (
            not isinstance(k, (int, float))
            or isinstance(k, bool)
            or not np.isfinite(k)
            or not 0.2 <= k <= 0.6
        ):
            raise ValueError(
                "k должен быть в диапазоне [0.2, 0.6]"
            )

        if (
            not isinstance(sigma, (int, float))
            or isinstance(sigma, bool)
            or not np.isfinite(sigma)
            or sigma <= 0
        ):
            raise ValueError(
                "sigma должен быть положительным числом"
            )

        self._params = updated
        return self

    @staticmethod
    def _validate_image(image):
        if not isinstance(image, np.ndarray):
            raise ValueError("Ожидается numpy-массив")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                "Ожидается RGB-изображение (H, W, 3)"
            )

        if image.size == 0:
            raise ValueError("Пустое изображение")

        if image.dtype != np.uint8:
            raise ValueError(
                "Ожидается изображение uint8"
            )

        return image

    @staticmethod
    def _gradient(image, kernel_x, kernel_y):
        """
        Вычисление градиента для каждого RGB-канала.

        Возвращает карту величины градиента,
        нормализованную в диапазон 0..255.
        """

        height, width, channels = image.shape

        padded = np.pad(
            image.astype(np.float64),
            ((1, 1), (1, 1), (0, 0)),
            mode="edge",
        )

        gx = np.zeros(
            (height, width, channels),
            dtype=np.float64,
        )

        gy = np.zeros_like(gx)

        for i in range(3):
            for j in range(3):
                region = padded[
                    i:i + height,
                    j:j + width,
                    :
                ]

                gx += kernel_x[i, j] * region
                gy += kernel_y[i, j] * region

        magnitude = np.hypot(gx, gy)

        # Нормализация на максимум, допустимый
        # для выбранного оператора.
        norm = max(
            np.sum(np.abs(kernel_x)),
            np.sum(np.abs(kernel_y)),
        ) * 255 * np.sqrt(2)

        magnitude = magnitude * 255.0 / norm

        return np.clip(magnitude, 0, 255)

    @staticmethod
    def _unsharp_mask(image, k, sigma):
        """
        Повышение резкости:
        result = original + k * (original - blurred)
        """

        # Разделимая гауссова свёртка, реализованная только на NumPy.
        # Границы расширяем крайними пикселями (mode="edge").
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma должен быть положительным числом")
        radius = max(1, int(np.ceil(3.0 * sigma)))
        positions = np.arange(-radius, radius + 1, dtype=np.float64)
        kernel = np.exp(-0.5 * (positions / sigma) ** 2)
        kernel /= kernel.sum()

        blurred = image.astype(np.float64)
        for axis in (0, 1):
            padding = [(0, 0)] * blurred.ndim
            padding[axis] = (radius, radius)
            padded = np.pad(blurred, padding, mode="edge")
            result_axis = np.zeros_like(blurred)
            for offset, weight in enumerate(kernel):
                slices = [slice(None)] * blurred.ndim
                slices[axis] = slice(offset, offset + blurred.shape[axis])
                result_axis += weight * padded[tuple(slices)]
            blurred = result_axis

        original = image.astype(np.float64)

        result = original + k * (original - blurred)

        return np.rint(
            np.clip(result, 0, 255)
        ).astype(np.uint8)

    @classmethod
    def _apply_to_image(
        cls,
        image,
        mode="unsharp",
        k=0.4,
        sigma=1.0,
    ):
        cls._validate_image(image)

        if mode not in cls.MODES:
            raise ValueError("Некорректный режим")

        if (
            not isinstance(k, (int, float))
            or isinstance(k, bool)
            or not np.isfinite(k)
            or not 0.2 <= k <= 0.6
        ):
            raise ValueError(
                "k должен быть в диапазоне [0.2, 0.6]"
            )

        if mode == "unsharp":
            return cls._unsharp_mask(image, k, sigma)

        if mode == "sobel":
            kernel_x = cls.SOBEL_X
            kernel_y = cls.SOBEL_Y
        else:
            kernel_x = cls.PREWITT_X
            kernel_y = cls.PREWITT_Y

        gradient = cls._gradient(
            image,
            kernel_x,
            kernel_y,
        )

        original = image.astype(np.float64)

        result = original + k * gradient

        return np.rint(
            np.clip(result, 0, 255)
        ).astype(np.uint8)

    def apply(
        self,
        ir: DataElement,
        rgb: DataElement,
    ) -> tuple[DataElement, DataElement]:

        processed_rgb = self._apply_to_image(
            image=rgb.image,
            mode=self.get_param("mode", "unsharp"),
            k=self.get_param("k", 0.4),
            sigma=self.get_param("sigma", 1.0),
        )

        new_ir = DataElement(
            image=ir.image.copy(),
            markup=[
                item.copy()
                for item in ir.markup
            ],
            is_ir=ir.is_ir,
        )

        new_rgb = DataElement(
            image=processed_rgb,
            markup=[
                item.copy()
                for item in rgb.markup
            ],
            is_ir=rgb.is_ir,
        )

        return new_ir, new_rgb

    def describe(self):
        return (
            "Повышение резкости RGB-изображения "
            "с использованием Sobel, Prewitt "
            "или Unsharp Masking. "
            "Коэффициент усиления k=0.2..0.6."
        )

    @property
    def mode(self):
        return self.get_param("mode", "unsharp")

    @property
    def k(self):
        return self.get_param("k", 0.4)

    @property
    def sigma(self):
        return self.get_param("sigma", 1.0)
