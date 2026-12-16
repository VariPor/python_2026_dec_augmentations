
import numpy as np

from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement


class RGBGrayBinary(AbstractAlgorithm):
    """
    Преобразование RGB-изображения:
    - gray: оттенки серого;
    - binary: пороговая бинаризация яркости;
    - contours: бинаризация градиента для выделения контуров.

    IR-изображение и разметка не изменяются.
    Результат RGB всегда имеет формат (H, W, 3), uint8.
    """

    MODES = ("gray", "binary", "contours")

    def __init__(
        self,
        name="RGBGrayBinary",
        seed=0,
        mode="gray",
        threshold=128,
    ):
        super().__init__(
            name=name,
            seed=seed,
            mode=mode,
            threshold=threshold,
        )

    def set_params(self, **params):
        allowed = {"mode", "threshold"}

        for key in params:
            if key not in allowed:
                raise ValueError(f"Неизвестный параметр: {key}")

        updated = self.params
        updated.update(params)

        mode = updated.get("mode", "gray")
        threshold = updated.get("threshold", 128)

        if mode not in self.MODES:
            raise ValueError(
                f"mode должен быть одним из {self.MODES}"
            )

        if (
            not isinstance(threshold, (int, np.integer))
            or isinstance(threshold, (bool, np.bool_))
            or not 0 <= threshold <= 255
        ):
            raise ValueError(
                "threshold должен быть целым числом от 0 до 255"
            )

        self._params = updated
        return self

    @staticmethod
    def _to_gray(image):
        """Перевод RGB в яркость по стандартным весам каналов."""

        if not isinstance(image, np.ndarray):
            raise ValueError("Ожидается numpy-массив")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                "Ожидается RGB-изображение формата (H, W, 3)"
            )

        if image.size == 0:
            raise ValueError("Пустое изображение")

        if image.dtype != np.uint8:
            raise ValueError("Ожидается изображение uint8")

        rgb = image.astype(np.float64)

        gray = (
            0.299 * rgb[:, :, 0]
            + 0.587 * rgb[:, :, 1]
            + 0.114 * rgb[:, :, 2]
        )

        return np.rint(gray).astype(np.uint8)

    @staticmethod
    def _extract_contours(gray, threshold):
        """
        Выделение границ по модулю градиента Собеля.

        Здесь Собель используется только для построения
        бинарной карты контуров. Усиление резкости
        относится к отдельному алгоритму №12.
        """

        height, width = gray.shape

        # Отражение краёв уменьшает искусственные границы.
        padded = np.pad(
            gray.astype(np.float64),
            pad_width=1,
            mode="edge",
        )

        gx_kernel = np.array([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1],
        ], dtype=np.float64)

        gy_kernel = np.array([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1],
        ], dtype=np.float64)

        gx = np.zeros((height, width), dtype=np.float64)
        gy = np.zeros((height, width), dtype=np.float64)

        for i in range(3):
            for j in range(3):
                region = padded[
                    i:i + height,
                    j:j + width,
                ]

                gx += gx_kernel[i, j] * region
                gy += gy_kernel[i, j] * region

        magnitude = np.hypot(gx, gy)

        # Нормализация к диапазону 0..255.
        # Делим на теоретический максимум Собеля,
        # чтобы порог имел одинаковый смысл на разных кадрах.
        max_magnitude = 4 * 255 * np.sqrt(2)
        normalized = magnitude * 255.0 / max_magnitude

        return np.where(
            normalized >= threshold,
            255,
            0,
        ).astype(np.uint8)

    @classmethod
    def _apply_to_image(
        cls,
        image,
        mode="gray",
        threshold=128,
    ):
        if mode not in cls.MODES:
            raise ValueError("Некорректный режим обработки")

        if (
            not isinstance(threshold, (int, np.integer))
            or isinstance(threshold, (bool, np.bool_))
            or not 0 <= threshold <= 255
        ):
            raise ValueError("Некорректный порог")

        gray = cls._to_gray(image)

        if mode == "gray":
            result = gray

        elif mode == "binary":
            result = np.where(
                gray >= threshold,
                255,
                0,
            ).astype(np.uint8)

        else:
            result = cls._extract_contours(
                gray,
                threshold,
            )

        # Возвращаем три канала для совместимости с GUI.
        return np.repeat(
            result[:, :, np.newaxis],
            3,
            axis=2,
        )

    def apply(
        self,
        ir: DataElement,
        rgb: DataElement,
    ) -> tuple[DataElement, DataElement]:

        processed_rgb = self._apply_to_image(
            image=rgb.image,
            mode=self.get_param("mode", "gray"),
            threshold=self.get_param("threshold", 128),
        )

        new_ir = DataElement(
            image=ir.image.copy(),
            markup=[item.copy() for item in ir.markup],
            is_ir=ir.is_ir,
        )

        new_rgb = DataElement(
            image=processed_rgb,
            markup=[item.copy() for item in rgb.markup],
            is_ir=rgb.is_ir,
        )

        return new_ir, new_rgb

    def describe(self):
        return (
            "Преобразование RGB в оттенки серого, "
            "бинарное изображение или карту контуров объектов. "
            "ИК-изображение и разметка сохраняются."
        )

    @property
    def mode(self):
        return self.get_param("mode", "gray")

    @property
    def threshold(self):
        return self.get_param("threshold", 128)
