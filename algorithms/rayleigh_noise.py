from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement
import numpy as np


class RayleighNoise(AbstractAlgorithm):
    """
    Шум Рэлея для ИК-канала.

    Ограничения:
      * scale in [2.0, 10.0]
      * шум аддитивный, положительный (распределение Рэлея определено на [0, +inf))
      * применяется только к ИК-изображению, RGB не затрагивается
    """

    SCALE_MIN: float = 2.0
    SCALE_MAX: float = 10.0

    def __init__(
        self,
        name: str = "RayleighNoise",
        seed: int = 0,
        scale: float | None = None,
        scale_min: float = SCALE_MIN,
        scale_max: float = SCALE_MAX,
    ) -> None:
        super().__init__(
            name,
            seed=seed,
            scale=scale,
            scale_min=scale_min,
            scale_max=scale_max,
        )
        # Генератор случайных чисел для воспроизводимости
        self._rng = np.random.default_rng(self._seed)
        
    def apply(self, ir: DataElement, rgb: DataElement) -> tuple[DataElement]:
        pass
    
    def describe(self) -> str:
        pass
        