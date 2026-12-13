from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement
import numpy as np
import cv2  # Для реализации свертки (или можно использовать scipy.ndimage)


class MeanFilter(AbstractAlgorithm):
    """
    Усредняющий (box) фильтр 3x3.
    
    Согласно заданию (Вариант 4, п.4):
      * Размер ядра: строго 3x3.
      * Применение: только при слабом зашумилении (риск потери мелких объектов).
      * Применяется к RGB и ИК каналам (или только к одному, зависит от логики пайплайна).
      
    Ограничения:
      * Если изображение слишком шумное (std > max_std), фильтр пропускается,
        чтобы не "замылить" мелкие объекты.
    """

    KERNEL_SIZE: int = 3
    DEFAULT_MAX_STD: float = 30.0  # Порог слабого зашумления, выбирается экспериментально

    def __init__(
        self,
        name: str = "MeanFilter",
        seed: int = 0,
        max_std: float = DEFAULT_MAX_STD
    ) -> None:
        super().__init__(
            name,
            seed=seed,
            max_std=max_std
        )


    def set_params(self, **params) -> "MeanFilter":
        super().set_params(**params)
        
        # Валидация max_std
        max_std = self.get_param("max_std", self.DEFAULT_MAX_STD)
        if max_std < 0:
            raise ValueError("max_std должен быть неотрицательным")
        self._params["max_std"] = float(max_std)
        
        return self

    def _is_weak_noise(self, image: np.ndarray) -> bool:
        """Проверка, является ли зашумление слабым (по стандартному отклонению)."""
        max_std = self.get_param("max_std", self.DEFAULT_MAX_STD)
        # Считаем std по всему изображению
        current_std = np.std(image)
        return current_std <= max_std

    def _apply_to_image(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("Пустое изображение")
        if image.ndim not in (2, 3):
            raise ValueError("Ожидается 2D (H,W) или 3D (H,W,C) массив")

        # Проверка, допустим ли уровень шума
        if not self._is_weak_noise(image):
            return image

        k = self.KERNEL_SIZE
        pad = k // 2
        image_f = image.astype(np.float32)

        # Паддинг (reflect, чтобы не терять края) и скользящее окно. Отдельно для RGB и ИК
        if image_f.ndim == 3:
            padded = np.pad(image_f, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
            windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(0, 1))
            filtered = windows.mean(axis=(-2, -1))
        else:
            padded = np.pad(image_f, ((pad, pad), (pad, pad)), mode="reflect")
            windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k))
            filtered = windows.mean(axis=(-2, -1))

        if image.dtype == np.uint8:
            filtered = np.clip(filtered, 0, 255).astype(np.uint8)
        else:
            filtered = filtered.astype(image.dtype, copy=False)

        return filtered


    def apply(self, ir: DataElement, rgb: DataElement) -> tuple[DataElement, DataElement]:
        ir.image = self._apply_to_image(ir.image)
        rgb.image = self._apply_to_image(rgb.image)
        return ir, rgb

    def describe(self) -> str:
        max_std = self.get_param("max_std", self.DEFAULT_MAX_STD)
        return (
            f"Усредняющий фильтр 3x3 (RGB + ИК), "
            f"только при слабом шуме (std<={max_std})"
        )
        
    @property
    def max_std(self) -> float:
        return self.get_param("max_std", self.DEFAULT_MAX_STD)

    @property
    def kernel_size(self) -> int:
        return self.KERNEL_SIZE