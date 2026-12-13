from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement
import numpy as np


class MedianFilter(AbstractAlgorithm):
    """
    Медианный фильтр 3×3.

    Особенности:
      * Предпочтителен для удаления шума с сохранением границ мелких объектов.
      * Применяется к обоим каналам (RGB и ИК).
      * Размер ядра фиксирован 3×3.
    """

    KERNEL_SIZE: int = 3

    def __init__(
        self,
        name: str = "MedianFilter",
        seed: int = 0,
    ) -> None:
        super().__init__(name, seed=seed)
        self._rng = np.random.default_rng(self._seed)
        
    def _apply_to_image(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("Пустое изображение")
        if image.ndim not in (2, 3):
            raise ValueError("Ожидается 2D (H,W) или 3D (H,W,C) массив")

        # Определяем, является ли изображение многоканальным
        is_multichannel = image.ndim == 3
        if is_multichannel:
            h, w, c = image.shape
        else:
            h, w = image.shape
            c = 1

        pad = self.KERNEL_SIZE // 2 

        # Паддинг
        if is_multichannel:
            padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode='edge')
        else:
            padded = np.pad(image, ((pad, pad), (pad, pad)), mode='edge')

        # Создаем скользящее окно 
        if is_multichannel:
            windows = np.lib.stride_tricks.sliding_window_view(
                padded, (self.KERNEL_SIZE, self.KERNEL_SIZE), axis=(0, 1)
            )
        else:
            windows = np.lib.stride_tricks.sliding_window_view(
                padded, (self.KERNEL_SIZE, self.KERNEL_SIZE)
            )

        # Вычисляем медиану по осям окна
        # Для 3D: оси (-2, -1) соответствуют K, K; для 2D: тоже (-2, -1)
        # np.median возвращает float64, поэтому приводим обратно к исходному типу
        filtered = np.median(windows, axis=(-2, -1))

        # Возвращаем исходный тип данных
        return filtered.astype(image.dtype)

    def apply(self, ir: DataElement, rgb: DataElement) -> tuple[DataElement, DataElement]:
        """Применяет медианный фильтр к ИК и RGB изображениям."""
        ir.image = self._apply_to_image(ir.image)
        rgb.image = self._apply_to_image(rgb.image)
        return ir, rgb

    def describe(self) -> str:
        return f"Медианный фильтр {self.KERNEL_SIZE}×{self.KERNEL_SIZE} (ИК + RGB, NumPy)"

    @property
    def kernel_size(self) -> int:
        return self.KERNEL_SIZE