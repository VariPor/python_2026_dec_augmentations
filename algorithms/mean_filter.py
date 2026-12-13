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
        max_std: float = DEFAULT_MAX_STD,
        apply_to_ir: bool = True,
        apply_to_rgb: bool = True,
    ) -> None:
        super().__init__(
            name,
            seed=seed,
            max_std=max_std,
            apply_to_ir=apply_to_ir,
            apply_to_rgb=apply_to_rgb,
        )


    def apply(self, ir: DataElement, rgb: DataElement) -> tuple[DataElement, DataElement]:
        pass

    def describe(self) -> str:
        pass