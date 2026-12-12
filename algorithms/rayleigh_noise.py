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
        
    def _clamp_scale(self, scale: float) -> float:
        scale = max(self.SCALE_MIN, min(self.SCALE_MAX, float(scale)))
        return scale
    
    def set_params(self, **params) -> "RayleighNoise":
        super().set_params(**params)      
        
        # Проверяем диапазон на корректность
        s_min = float(self.get_param("scale_min", self.SCALE_MIN))
        s_max = float(self.get_param("scale_max", self.SCALE_MAX))
        if s_min <= 0 or s_max <= 0:
            raise ValueError("scale_min и scale_max должны быть положительными")
        if s_min > s_max:
            raise ValueError("scale_min не должен превышать scale_max")

        # Ограничиваем диапазон глобальными константами, если что-то пошло не так 
        s_min = self._clamp_scale(s_min)
        s_max = self._clamp_scale(s_max)
        self._params["scale_min"] = s_min
        self._params["scale_max"] = s_max

        # Теперь задаём используемый масштаб
        raw_scale = self.get_param("scale", None)
        if raw_scale is not None:
            if not isinstance(raw_scale, (int, float)) or raw_scale <= 0:
                raise ValueError("scale должен быть положительным числом")
            self._params["scale"] = self._clamp_scale(float(raw_scale))
        else:
            self._params["scale"] = None

        return self  
    
    def _sample_scale(self) -> float:
        """Возвращает scale: фиксированный, если задан, иначе случайный из диапазона."""
        fixed = self.get_param("scale", None)
        if fixed is not None:
            return float(fixed)
        s_min = self.get_param("scale_min", self.SCALE_MIN)
        s_max = self.get_param("scale_max", self.SCALE_MAX)
        return float(self._rng.uniform(s_min, s_max))
    
    def _apply_to_image(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("Пустое изображение")
        if image.ndim not in (2, 3):
            raise ValueError("Ожидается 2D (H,W) или 3D (H,W,C) массив")

        scale = self._sample_scale()

        # Генерируем шум Рэлея той же формы, что и изображение
        noise = self._rng.rayleigh(scale=scale, size=image.shape).astype(np.float32)

        noised_image = image.astype(np.float32, copy=False) + noise

        # сохраняем исходный диапазон/dtype
        if image.dtype == np.uint8:
            noised_image = np.clip(noised_image, 0, 255).astype(np.uint8)
        else:
            noised_image = noised_image.astype(image.dtype, copy=False)

        return noised_image
    
    
    def apply(self, ir: DataElement, rgb: DataElement) -> tuple[DataElement]:
        ir.image = self._apply_to_image(ir.image)
        return ir, rgb

    
    def describe(self) -> str:
        fixed = self.get_param("scale", None)
        if fixed is not None:
            return f"Шум Рэлея (ИК), фиксированный scale={fixed}"
        s_min = self.get_param("scale_min", self.SCALE_MIN)
        s_max = self.get_param("scale_max", self.SCALE_MAX)
        return f"Шум Рэлея (ИК), scale случайный из диапазона {s_min}..{s_max}"
        
    @property
    def scale(self) -> float | None:
        return self.get_param("scale", None)

    @property
    def scale_range(self) -> tuple[float, float]:
        return (
            self.get_param("scale_min", self.SCALE_MIN),
            self.get_param("scale_max", self.SCALE_MAX),
        )