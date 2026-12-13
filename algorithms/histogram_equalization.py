from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement
import numpy as np


class HistogramEqualizationY(AbstractAlgorithm):
    """
    Пункт 7: Эквализация гистограммы по Y, с контролем контраста мелких объектов.

    Реализация:
      * RGB -> YIQ, эквализация только Y, обратно в RGB.
      * CLAHE (адаптивная эквализация с ограничением контраста) на NumPy.
      * Для ИК: работаем с одним каналом яркости (I = Q = 0).

    Ограничения:
      * clip_limit in (0, 1] — доля от общего числа пикселей тайла.
      * tile_grid_size — число тайлов по каждой оси (клампится по размеру изображения).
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

    # ------------------------------------------------------------------ #
    #  Параметры
    # ------------------------------------------------------------------ #
    def set_params(self, **params) -> "HistogramEqualizationY":
        super().set_params(**params)

        raw_clip = self.get_param("clip_limit", 0.01)
        if not isinstance(raw_clip, (int, float)) or raw_clip <= 0:
            raise ValueError("clip_limit должен быть положительным числом")
        safe_clip = max(self.CLIP_LIMIT_MIN, min(self.CLIP_LIMIT_MAX, float(raw_clip)))
        self._params["clip_limit"] = safe_clip

        raw_grid = self.get_param("tile_grid_size", (8, 8))
        if (
            not isinstance(raw_grid, (tuple, list))
            or len(raw_grid) != 2
            or not all(isinstance(v, int) and v > 0 for v in raw_grid)
        ):
            raise ValueError("tile_grid_size должен быть кортежем двух положительных целых")
        self._params["tile_grid_size"] = tuple(raw_grid)

        return self

    @property
    def clip_limit(self) -> float:
        return self.get_param("clip_limit", 0.01)

    @property
    def tile_grid_size(self) -> tuple[int, int]:
        return self.get_param("tile_grid_size", (8, 8))

    # ------------------------------------------------------------------ #
    #  Цветовые преобразования
    # ------------------------------------------------------------------ #
    @staticmethod
    def _rgb_to_yiq(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """RGB (H,W,3) float32 [0,1] -> Y, I, Q."""
        r, g, b = image[:, :, 0], image[:, :, 1], image[:, :, 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        i = 0.596 * r - 0.274 * g - 0.322 * b
        q = 0.211 * r - 0.523 * g + 0.312 * b
        return y, i, q

    @staticmethod
    def _yiq_to_rgb(y: np.ndarray, i: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Y, I, Q -> RGB float32 [0,1]."""
        r = y + 0.956 * i + 0.621 * q
        g = y - 0.272 * i - 0.647 * q
        b = y - 1.106 * i + 1.703 * q
        return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)

    # ------------------------------------------------------------------ #
    #  CLAHE на NumPy
    # ------------------------------------------------------------------ #
    def _clahe(self, y_channel: np.ndarray) -> np.ndarray:
        """
        Адаптивная эквализация гистограммы с ограничением контраста.
        y_channel: float32 (H,W) в [0,1] -> float32 (H,W) в [0,1].
        """
        h, w = y_channel.shape
        gy_req, gx_req = self.tile_grid_size
        clip_limit = self.clip_limit

        # Клампим число тайлов по размеру изображения
        gy = max(1, min(gy_req, h))
        gx = max(1, min(gx_req, w))

        # 8-бит для гистограмм
        y8 = np.clip(y_channel * 255.0, 0, 255).astype(np.uint8)

        # Границы тайлов (последняя граница = h / w)
        ys = np.linspace(0, h, gy + 1).astype(int)
        xs = np.linspace(0, w, gx + 1).astype(int)

        # LUT для каждого тайла: (gy, gx, 256), float32
        luts = np.empty((gy, gx, 256), dtype=np.float32)

        for ty in range(gy):
            y0, y1 = ys[ty], ys[ty + 1]
            for tx in range(gx):
                x0, x1 = xs[tx], xs[tx + 1]
                tile = y8[y0:y1, x0:x1]
                total = tile.size
                if total == 0:
                    luts[ty, tx] = np.arange(256, dtype=np.float32)
                    continue

                hist = np.bincount(tile.ravel(), minlength=256).astype(np.float32)

                # Клиппинг по порогу
                limit = max(1.0, clip_limit * total)
                excess = np.maximum(hist - limit, 0.0).sum()
                hist = np.minimum(hist, limit)

                # Равномерно распределяем избыток
                if excess > 0:
                    hist += excess / 256.0

                # CDF -> LUT (стандартная формула CLAHE)
                cdf = np.cumsum(hist)
                cdf_min = cdf[cdf > 0].min() if np.any(cdf > 0) else 0.0
                denom = cdf[-1] - cdf_min
                if denom <= 0:
                    lut = np.arange(256, dtype=np.float32)
                else:
                    lut = (cdf - cdf_min) / denom * 255.0
                luts[ty, tx] = np.clip(lut, 0, 255)

        
        # Центры тайлов по осям
        cy = (ys[:-1] + ys[1:] - 1) / 2.0  # (gy,)
        cx = (xs[:-1] + xs[1:] - 1) / 2.0  # (gx,)

        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32),
                             np.arange(w, dtype=np.float32),
                             indexing="ij")


        iy0 = np.searchsorted(cy, yy, side="right") - 1
        iy0 = np.clip(iy0, 0, gy - 1)
        iy1 = np.clip(iy0 + 1, 0, gy - 1)
        wy = np.where(
            iy1 != iy0,
            (yy - cy[iy0]) / np.maximum(cy[iy1] - cy[iy0], 1e-6),
            0.0,
        )
        wy = np.clip(wy, 0.0, 1.0).astype(np.float32)

        ix0 = np.searchsorted(cx, xx, side="right") - 1
        ix0 = np.clip(ix0, 0, gx - 1)
        ix1 = np.clip(ix0 + 1, 0, gx - 1)
        wx = np.where(
            ix1 != ix0,
            (xx - cx[ix0]) / np.maximum(cx[ix1] - cx[ix0], 1e-6),
            0.0,
        )
        wx = np.clip(wx, 0.0, 1.0).astype(np.float32)

        # Значения пикселей (индексы в LUT)
        v = y8.astype(np.int32)

        # Четыре соседних LUT
        lut00 = luts[iy0, ix0, v]
        lut01 = luts[iy0, ix1, v]
        lut10 = luts[iy1, ix0, v]
        lut11 = luts[iy1, ix1, v]

        # Билинейная интерполяция
        out = (
            (1 - wy) * (1 - wx) * lut00
            + (1 - wy) * wx * lut01
            + wy * (1 - wx) * lut10
            + wy * wx * lut11
        )

        return np.clip(out / 255.0, 0.0, 1.0).astype(np.float32)


    def _to_float01(self, img: np.ndarray) -> np.ndarray:
        """Приводит изображение к float32 [0,1]."""
        if img.dtype == np.uint8:
            return img.astype(np.float32) / 255.0
        img_f = img.astype(np.float32, copy=False)
        if img_f.max() > 1.5:  # похоже на [0,255]
            img_f = img_f / 255.0
        return np.clip(img_f, 0.0, 1.0)
    
    def _from_float01(self, img: np.ndarray, dtype: np.dtype) -> np.ndarray:
        """Возвращает изображение к исходному dtype."""
        if dtype == np.uint8:
            return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
        return img.astype(dtype, copy=False)

    def _apply_to_element(self, element: DataElement) -> DataElement:
        img = element.image
        if img is None or img.size == 0:
            raise ValueError("Пустое изображение")

        img_f = self._to_float01(img)

        if element.is_ir:
            # ИК: I = Q = 0, работаем с одним каналом яркости
            y = img_f[:, :, 0] if img_f.ndim == 3 else img_f
            y_eq = self._clahe(y)
            if img.ndim == 3:
                out = np.stack([y_eq, y_eq, y_eq], axis=-1)
            else:
                out = y_eq
        else:
            if img_f.ndim != 3 or img_f.shape[2] != 3:
                raise ValueError("RGB-изображение должно быть (H,W,3)")
            y, i, q = self._rgb_to_yiq(img_f)
            y_eq = self._clahe(y)
            out = self._yiq_to_rgb(y_eq, i, q)

        out = self._from_float01(out, img.dtype)
        return DataElement(image=out, markup=element.markup, is_ir=element.is_ir)

    def apply(self, ir: DataElement, rgb: DataElement) -> tuple[DataElement, DataElement]:
        """Эквализация независимо к ИК и RGB. Разметка не меняется."""
        return self._apply_to_element(ir), self._apply_to_element(rgb)

    def describe(self) -> str:
        return (
            f"Эквализация гистограммы по Y (CLAHE, NumPy) с контролем контраста. "
            f"clip_limit={self.clip_limit}, tile_grid_size={self.tile_grid_size}. "
            f"Применяется независимо к модальностям."
        )