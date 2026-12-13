from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement
import numpy as np


class HistogramEqualizationY(AbstractAlgorithm):
    """
    Эквализация гистограммы по Y, с контролем контраста мелких объектов.
    
    Ограничения:
      * clip_limit in (0, 1] — доля от максимального значения гистограммы.
      * tile_grid_size — количество тайлов по каждой оси.
    """

    CLIP_LIMIT_MIN: float = 0.001
    CLIP_LIMIT_MAX: float = 1.0

    def __init__(
        self,
        name: str = "HistogramEqualizationY",
        seed: int = 0,
        clip_limit: float = 0.01,
        tile_grid_size: tuple[int, int] = (8, 8),
    ) -> None:
        super().__init__(
            name,
            seed=seed,
            clip_limit=clip_limit,
            tile_grid_size=tile_grid_size,
        )

    
    def apply(self, ir: DataElement, rgb: DataElement) -> tuple[DataElement, DataElement]:
        pass
    def describe(self) -> str:
        pass
    