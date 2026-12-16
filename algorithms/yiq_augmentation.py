
from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement
import numpy as np


class YIQAugmentation(AbstractAlgorithm):
    """
    Аугментация компонентов YIQ для RGB-изображения.

    k_y - коэффициент яркости Y
    k_i - коэффициент цветовой компоненты I
    k_q - коэффициент цветовой компоненты Q

    При слабой насыщенности влияние k_q уменьшается.
    ИК-изображение и геометрическая разметка не изменяются.
    """

    K_MIN = 0.5
    K_MAX = 1.5

    def __init__(
        self,
        name: str = "YIQAugmentation",
        seed: int = 0,
        k_y: float = 1.0,
        k_i: float = 1.0,
        k_q: float = 1.0,
        saturation_threshold: float = 0.12,
    ) -> None:
        super().__init__(
            name=name,
            seed=seed,
            k_y=k_y,
            k_i=k_i,
            k_q=k_q,
            saturation_threshold=saturation_threshold,
        )

    def set_params(self, **params) -> "YIQAugmentation":
        allowed = {
            "k_y", "k_i", "k_q", "saturation_threshold"
        }

        for key in params:
            if key not in allowed:
                raise ValueError(f"Неизвестный параметр: {key}")

        updated = self.params
        updated.update(params)

        for key in ("k_y", "k_i", "k_q"):
            value = updated.get(key, 1.0)

            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not np.isfinite(value)
                or not self.K_MIN <= value <= self.K_MAX
            ):
                raise ValueError(
                    f"{key} должен быть в диапазоне "
                    f"[{self.K_MIN}, {self.K_MAX}]"
                )

        threshold = updated.get("saturation_threshold", 0.12)

        if (
            not isinstance(threshold, (int, float))
            or isinstance(threshold, bool)
            or not np.isfinite(threshold)
            or not 0 < threshold <= 1
        ):
            raise ValueError(
                "saturation_threshold должен быть в диапазоне (0, 1]"
            )

        self._params = updated
        return self

    @staticmethod
    def _apply_to_image(
        image: np.ndarray,
        k_y: float,
        k_i: float,
        k_q: float,
        saturation_threshold: float,
    ) -> np.ndarray:
        """Преобразование RGB -> YIQ -> RGB."""

        if image is None or image.size == 0:
            raise ValueError("Пустое изображение")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                "Ожидается RGB-изображение формата (H, W, 3)"
            )

        if image.dtype != np.uint8:
            raise ValueError("Ожидается изображение uint8")

        # Нормализация RGB в диапазон [0, 1].
        rgb = image.astype(np.float64) / 255.0

        # Матрица преобразования RGB -> YIQ.
        rgb_to_yiq = np.array([
            [0.299,  0.587,  0.114],
            [0.596, -0.274, -0.322],
            [0.211, -0.523,  0.312],
        ], dtype=np.float64)

        # Преобразование в YIQ.
        yiq = rgb @ rgb_to_yiq.T

        # Разделение компонент.
        y = yiq[:, :, 0]
        i = yiq[:, :, 1]
        q = yiq[:, :, 2]

        # Оценка насыщенности по разбросу RGB-каналов.
        saturation = (
            np.max(rgb, axis=2) - np.min(rgb, axis=2)
        )

        # Плавное ограничение влияния k_q.
        weight = np.clip(
            saturation / saturation_threshold,
            0.0,
            1.0,
        )

        effective_k_q = 1.0 + (k_q - 1.0) * weight

        # Независимая аугментация компонент.
        y_new = y * k_y
        i_new = i * k_i
        q_new = q * effective_k_q

        yiq_new = np.stack(
            [y_new, i_new, q_new],
            axis=2,
        )

        # Обратное преобразование YIQ -> RGB.
        yiq_to_rgb = np.linalg.inv(rgb_to_yiq)
        rgb_new = yiq_new @ yiq_to_rgb.T

        # Возвращаем диапазон [0, 255].
        rgb_new = np.clip(rgb_new * 255.0, 0, 255)

        return np.rint(rgb_new).astype(np.uint8)

    def apply(
        self,
        ir: DataElement,
        rgb: DataElement,
    ) -> tuple[DataElement, DataElement]:

        processed_rgb = self._apply_to_image(
            image=rgb.image,
            k_y=self.get_param("k_y", 1.0),
            k_i=self.get_param("k_i", 1.0),
            k_q=self.get_param("k_q", 1.0),
            saturation_threshold=self.get_param(
                "saturation_threshold", 0.12
            ),
        )

        # Создаём новые контейнеры, не меняя входные.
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

    def describe(self) -> str:
        return (
            "Аугментация компонентов YIQ: "
            "независимое изменение яркости Y "
            "и цветовых компонент I, Q "
            "с ограничением k_q при слабой насыщенности."
        )

    @property
    def k_y(self) -> float:
        return self.get_param("k_y", 1.0)

    @property
    def k_i(self) -> float:
        return self.get_param("k_i", 1.0)

    @property
    def k_q(self) -> float:
        return self.get_param("k_q", 1.0)
