from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement
import numpy as np


class ExponentialNoise(AbstractAlgorithm):
    """
    Экспоненциальный шум для ИК-изображений.

    Ограничения (согласно ТЗ):
      * scale in [4, 14]
      * применяется только к IR (тепловизионному) каналу.
    """

    SCALE_MIN: float = 4.0
    SCALE_MAX: float = 14.0

    def __init__(
        self,
        name: str = "ExponentialNoise",
        seed: int = 0,
        scale: float = 4.0,
    ) -> None:
        super().__init__(
            name,
            seed=seed,
            scale=scale,
        )

    def apply(self, ir: DataElement, rgb: DataElement) -> tuple[DataElement]:
            pass 

    def describe(self) -> str:
        return "Экспоненциальный шум для ИК, scale в диапазоне 4..14"

    @property
    def scale(self) -> float:
        return self.get_param("scale", 4.0)