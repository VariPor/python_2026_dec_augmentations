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
        
    def apply(self, ir: DataElement, rgb: DataElement) -> tuple[DataElement, DataElement]:
        pass

    def describe(self) -> str:
        pass