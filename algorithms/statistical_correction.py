from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement
import numpy as np


class StatisticalColorCorrection(AbstractAlgorithm):
    """
    Статистическая цветокоррекция по эталонным сценам того же времени суток
    """

    PERCENTILE_MIN: float = 0.0
    PERCENTILE_MAX: float = 25.0

    def __init__(
        self,
        name: str = "StatisticalColorCorrection",
        seed: int = 0,
        reference_stats: dict | None = None,
        reference_elements: list | None = None,
        use_robust_stats: bool = True,
        outlier_percentile: float = 5.0,
        apply_to_ir: bool = False,
    ) -> None:
        super().__init__(
            name,
            seed=seed,
            reference_stats=reference_stats,
            reference_elements=reference_elements,
            use_robust_stats=use_robust_stats,
            outlier_percentile=outlier_percentile,
            apply_to_ir=apply_to_ir,
        )
        self._rng = np.random.default_rng(self._seed)

    def _clamp_percentile(self, value: float) -> float:
        return max(self.PERCENTILE_MIN, min(self.PERCENTILE_MAX, float(value)))

    def set_params(self, **params) -> "StatisticalColorCorrection":
        for flag in ("use_robust_stats", "apply_to_ir"):
            if flag in params and not isinstance(params[flag], (bool, np.bool_)):
                raise ValueError(f"{flag} должен быть типа bool")

        if "outlier_percentile" in params:
            p = params["outlier_percentile"]
            if not isinstance(p, (int, float)) or p < 0:
                raise ValueError("outlier_percentile должен быть неотрицательным числом")
            params["outlier_percentile"] = self._clamp_percentile(p)

        if "reference_stats" in params and params["reference_stats"] is not None:
            ref = params["reference_stats"]
            if not isinstance(ref, dict):
                raise ValueError("reference_stats должен быть словарём или None")
            for key in ("rgb_mean", "rgb_std"):
                if key not in ref:
                    raise ValueError(f"В reference_stats отсутствует ключ '{key}'")
                arr = np.asarray(ref[key], dtype=np.float32)
                if arr.ndim != 1 or arr.size not in (1, 3):
                    raise ValueError(f"{key} должен иметь размер 3 (для RGB) или 1")
                if key == "rgb_std" and np.any(arr <= 0):
                    raise ValueError("Все значения rgb_std должны быть > 0")

        super().set_params(**params)
        return self

    def _compute_stats(self, image: np.ndarray, is_ir: bool):
        """Вычисление среднего и СКО (робастно или по всей сцене)."""
        data = image.astype(np.float32)
        if data.ndim == 2:
            data = data[..., np.newaxis]

        flat = data.reshape(-1, data.shape[-1])

        if self.get_param("use_robust_stats", True):
            p = self.get_param("outlier_percentile", 5.0)
            if p > 0:
                low = np.percentile(flat, p, axis=0)
                high = np.percentile(flat, 100.0 - p, axis=0)
                mask = np.all((flat >= low) & (flat <= high), axis=1)
                if np.any(mask):
                    flat = flat[mask]

        mean = np.mean(flat, axis=0)
        std = np.std(flat, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return mean.astype(np.float32), std.astype(np.float32)

    def _full_stats(self, image: np.ndarray):
        """Полная статистика (без отсечения) — для тестов/диагностики."""
        data = image.astype(np.float32)
        if data.ndim == 2:
            data = data[..., np.newaxis]
        flat = data.reshape(-1, data.shape[-1])
        return flat.mean(axis=0), flat.std(axis=0)

    def _calibrate(self, image, target_mean, target_std):
        if image is None or image.size == 0:
            raise ValueError("Пустое изображение")
        if image.ndim not in (2, 3):
            raise ValueError("Ожидается 2D (H,W) или 3D (H,W,C) массив")

        cur_mean, cur_std = self._compute_stats(image, is_ir=(image.ndim == 2))
        orig_dtype = image.dtype
        max_val = 65535.0 if orig_dtype == np.uint16 else 255.0

        work = image.astype(np.float32)
        squeeze = False
        if work.ndim == 2:
            work = work[..., np.newaxis]
            squeeze = True

        scale = target_std / cur_std
        corrected = (work - cur_mean) * scale + target_mean
        corrected = np.clip(corrected, 0.0, max_val)

        if squeeze:
            corrected = corrected[..., 0]

        if orig_dtype == np.uint8:
            return np.clip(corrected, 0, 255).astype(np.uint8)
        return corrected.astype(orig_dtype, copy=False)

    def _get_reference_stats(self, ir: DataElement, rgb: DataElement) -> dict:
        ref = self.get_param("reference_stats", None)
        if ref is not None:
            return ref

        ref_elements = self.get_param("reference_elements", None)
        if ref_elements:
            rgb_means, rgb_stds, ir_means, ir_stds = [], [], [], []
            for elem_pair in ref_elements:
                if isinstance(elem_pair, tuple) or isinstance(elem_pair, list):
                    e0 = elem_pair[0]
                    e1 = elem_pair[1] if len(elem_pair) > 1 else None
                    if getattr(e0, "is_ir", False):
                        ref_ir, ref_rgb = e0, e1
                    else:
                        ref_rgb, ref_ir = e0, e1
                else:
                    ref_rgb = elem_pair
                    ref_ir = None

                m_rgb, s_rgb = self._compute_stats(ref_rgb.image, is_ir=False)
                rgb_means.append(m_rgb)
                rgb_stds.append(s_rgb)
                if ref_ir is not None:
                    m_ir, s_ir = self._compute_stats(ref_ir.image, is_ir=True)
                    ir_means.append(m_ir)
                    ir_stds.append(s_ir)

            stats = {
                "rgb_mean": np.mean(rgb_means, axis=0).astype(np.float32),
                "rgb_std": np.mean(rgb_stds, axis=0).astype(np.float32),
            }
            if ir_means:
                stats["ir_mean"] = np.mean(ir_means, axis=0).astype(np.float32)
                stats["ir_std"] = np.mean(ir_stds, axis=0).astype(np.float32)
            return stats

        m_rgb, s_rgb = self._compute_stats(rgb.image, is_ir=False)
        m_ir, s_ir = self._compute_stats(ir.image, is_ir=True)
        return {
            "rgb_mean": m_rgb,
            "rgb_std": s_rgb,
            "ir_mean": m_ir,
            "ir_std": s_ir,
        }

    def apply(self, ir: DataElement, rgb: DataElement) -> tuple[DataElement]:
        stats = self._get_reference_stats(ir, rgb)

        target_rgb_mean = np.asarray(stats["rgb_mean"], dtype=np.float32)
        target_rgb_std = np.asarray(stats["rgb_std"], dtype=np.float32)
        rgb.image = self._calibrate(rgb.image, target_rgb_mean, target_rgb_std)

        if self.get_param("apply_to_ir", False) and "ir_mean" in stats:
            target_ir_mean = np.asarray(stats["ir_mean"], dtype=np.float32).reshape(-1)
            target_ir_std = np.asarray(stats["ir_std"], dtype=np.float32).reshape(-1)
            ir.image = self._calibrate(ir.image, target_ir_mean, target_ir_std)

        return ir, rgb

    def describe(self) -> str:
        robust = self.get_param("use_robust_stats", True)
        p = self.get_param("outlier_percentile", 5.0)
        to_ir = self.get_param("apply_to_ir", False)
        return (
            f"Статистическая цветокоррекция (RGB{'+IR' if to_ir else ''}), "
            f"робастные оценки={robust} (отсечение {p}%), "
            f"по эталонным сценам того же времени суток"
        )

    @property
    def reference_stats(self):
        return self.get_param("reference_stats", None)

    @property
    def apply_to_ir(self) -> bool:
        return bool(self.get_param("apply_to_ir", False))

    @property
    def outlier_percentile(self) -> float:
        return float(self.get_param("outlier_percentile", 5.0))