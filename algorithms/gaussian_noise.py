from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement
import numpy as np


class GaussianNoise(AbstractAlgorithm):
    """
    Аддитивный гауссов шум.

    * RGB: sigma_rgb (по умолчанию 3, ограничение [3..15], в единицах шкалы изображения)
    * IR:  sigma_ir_frac (по умолчанию 0.01, ограничение [0.01 ... 0.13] доля динамического диапазона)
    * В областях мелких объектов sigma домножается на small_obj_boost.
    """

    def __init__(
        self,
        name: str = "GaussianNoise",
        seed: int = 0,
        sigma_rgb: float = 3,
        sigma_ir_frac: float = 0.01,
        small_obj_area: int = 20 * 20,
        small_obj_boost: float = 2.0,
    ) -> None:
        super().__init__(
            name,
            seed=seed,
            sigma_rgb=sigma_rgb,
            sigma_ir_frac=sigma_ir_frac,
            small_obj_area=small_obj_area,
            small_obj_boost=small_obj_boost,
        )
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def _dtype_range(image: np.ndarray) -> float:
        """Динамический диапазон в единицах dtype."""
        if image.dtype == np.uint8:
            return 255.0
        if image.dtype == np.uint16:
            return 65535.0
        return float(image.max() - image.min()) or 1.0

    def _sigma_map(
        self,
        image: np.ndarray,
        base_sigma: float,
        markup: list[dict],
    ) -> np.ndarray:
        """
        Карта sigma (H, W) с усилением в областях мелких объектов.
        """
        h, w = image.shape[:2]
        sigma = np.full((h, w), base_sigma, dtype=np.float32)

        small_area = int(self.get_param("small_obj_area", 400))
        boost = float(self.get_param("small_obj_boost", 2.0))
        if boost <= 1.0:
            return sigma

        for b in markup:
            if b["width"] * b["height"] >= small_area:
                continue
            x0 = max(0, int(b["x"]))
            y0 = max(0, int(b["y"]))
            x1 = min(w, x0 + int(b["width"]))
            y1 = min(h, y0 + int(b["height"]))
            if x1 <= x0 or y1 <= y0:
                continue
            sigma[y0:y1, x0:x1] *= boost

        return sigma

    def _add_noise(self, image: np.ndarray, sigma_map: np.ndarray,
                   spatial_noise: np.ndarray) -> np.ndarray:
        """
        image: (H, W) или (H, W, C), uint8/float
        sigma_map: (H, W)
        spatial_noise: (H, W) N(0, 1)
        """
        x = image.astype(np.float32)
        if x.ndim == 2:
            noisy = x + spatial_noise * sigma_map
        else:
            # Один и тот же шумовой паттерн и одна и та же сигма применяются ко всем каналам пикселя
            noisy = x + spatial_noise[..., None] * sigma_map[..., None]

        # клиппинг по dtype
        if image.dtype == np.uint8:
            noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        elif image.dtype == np.uint16:
            noisy = np.clip(noisy, 0, 65535).astype(np.uint16)
        else:
            noisy = noisy.astype(image.dtype)
        return noisy

    # ------------------------------------------------------------------- public
    def apply(self, ir: DataElement, rgb: DataElement) -> tuple[DataElement]:
        h, w = rgb.image.shape[:2]
        if ir.image.shape[:2] != (h, w):
            raise ValueError("IR и RGB должны совпадать по H×W")

        # шумовой паттерн
        spatial = self._rng.standard_normal((h, w)).astype(np.float32)

        # шумовые карты 
        sigma_rgb = float(self.get_param("sigma_rgb", 3))
        sigma_ir_frac = float(self.get_param("sigma_ir_frac", 0.01))

        sigma_ir_base = sigma_ir_frac * self._dtype_range(ir.image)

        sigma_map_rgb = self._sigma_map(rgb.image, sigma_rgb, rgb.markup)
        sigma_map_ir = self._sigma_map(ir.image, sigma_ir_base, ir.markup)

        rgb.image = self._add_noise(rgb.image, sigma_map_rgb, spatial)
        ir.image = self._add_noise(ir.image, sigma_map_ir, spatial)

        return ir, rgb

    def describe(self) -> str:
        return (
            "Гауссов шум: RGB σ=3.15, IR 1.3% диапазона; "
            "усиление в областях мелких объектов"
        )

    @property
    def sigma_rgb(self) -> float:
        return float(self.get_param("sigma_rgb", 3.15))

    @property
    def sigma_ir_frac(self) -> float:
        return float(self.get_param("sigma_ir_frac", 0.013))