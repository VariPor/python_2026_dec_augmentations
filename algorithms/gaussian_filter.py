from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement
import numpy as np


class GaussianFilter(AbstractAlgorithm):
    """
    Гауссово размытие.

    Ограничения:
      * sigma in [0.5, 1.5]
      * эффективный радиус 3*sigma не должен превышать половину min_object_size.
    """

    SIGMA_MIN: float = 0.5
    SIGMA_MAX: float = 1.5

    def __init__(
        self,
        name: str = "GaussianFilter",
        seed: int = 0,
        sigma: float = 1.0,
        kernel_size: int = 0,
    ) -> None:
        super().__init__(
            name,
            sigma=sigma,
            seed=seed,
            kernel_size=kernel_size,
        )

    def _clamp_sigma(self, sigma: float) -> float:
        sigma = max(self.SIGMA_MIN, min(self.SIGMA_MAX, float(sigma)))
        return sigma

    def set_params(self, **params) -> "GaussianFilter":
        super().set_params(**params)

        raw_sigma = self.get_param("sigma", 1.0)
        if not isinstance(raw_sigma, (int, float)) or raw_sigma <= 0:
            raise ValueError("sigma должна быть положительным числом")

        safe_sigma = self._clamp_sigma(raw_sigma)
        self._params["sigma"] = safe_sigma

        ks = self.get_param("kernel_size", 0)
        auto_ks = self._auto_kernel_size(safe_sigma)
        if ks == 0:
            ks = auto_ks
        else:
            if not isinstance(ks, int) or ks <= 0 or ks % 2 == 0:
                raise ValueError("kernel_size должен быть положительным нечётным целым")
            ks = min(auto_ks, ks)
        self._params["kernel_size"] = ks

        return self

    @staticmethod
    def _auto_kernel_size(sigma: float) -> int:
        """Размер ядра = 6 * sigma + 1, приведённый к нечётному."""
        ks = round(sigma * 6) | 1
        return max(3, ks)

    @staticmethod
    def _gaussian_kernel_1d(sigma: float, size: int) -> np.ndarray:
        """Нормированное 1D гауссово ядро (float64)."""
        half = size // 2
        x = np.arange(-half, half + 1, dtype=np.float64)
        kernel = np.exp(-(x**2) / (2.0 * sigma**2))
        kernel /= kernel.sum()
        return kernel

    @staticmethod
    def _convolve_along_axis(
        image: np.ndarray, kernel: np.ndarray, axis: int
    ) -> np.ndarray:
        """
        Одномерная свёртка вдоль оси axis с режимом 'reflect'.
        Поддерживает 2D (H,W) и 3D (H,W,C) изображения, float32 на выходе.
        """
        k = kernel.size
        r = k // 2
        x = np.asarray(image, dtype=np.float32)

        # паддинг по указанной оси
        pad = [(0, 0)] * x.ndim
        pad[axis] = (r, r)
        xp = np.pad(x, pad, mode="reflect")

        # окно: сдвигаем по оси axis через срезы и суммируем с весами
        n = x.shape[axis]
        out = np.zeros_like(x, dtype=np.float32)
        for i, w in enumerate(kernel):
            sl = [slice(None)] * x.ndim
            sl[axis] = slice(i, i + n)
            out += w * xp[tuple(sl)]
        return out
    
    def _apply_to_image(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("Пустое изображение")
        if image.ndim not in (2, 3):
            raise ValueError("Ожидается 2D (H,W) или 3D (H,W,C) массив")

        sigma = self.get_param("sigma", 1.0)
        ks = self.get_param("kernel_size", [1])
        kernel = self._gaussian_kernel_1d(sigma, ks)

        x = image.astype(np.float32, copy=False)

        # сепарабельно: сначала по строкам (axis=0), затем по столбцам (axis=1)
        x = self._convolve_along_axis(x, kernel, axis=0)
        x = self._convolve_along_axis(x, kernel, axis=1)

        # сохраняем исходный диапазон/dtype для uint8
        if image.dtype == np.uint8:
            x = np.clip(x, 0, 255).astype(np.uint8)
        else:
            x = x.astype(image.dtype, copy=False)

        return x

    def apply(self, ir: DataElement, rgb: DataElement) -> tuple[DataElement]:
        ir.image = self._apply_to_image(ir.image)
        rgb.image = self._apply_to_image(rgb.image)
        return ir, rgb
    
    def describe(self) -> str:
        return "Фильтр Гаусса, sigma в диапазоне 0.5..1.5"

    @property
    def sigma(self) -> float:
        return self.get_param("sigma", 1.0)

    @property
    def kernel_size(self) -> int:
        return self.get_param("kernel_size", [1])
