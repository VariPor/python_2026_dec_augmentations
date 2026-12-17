
import numpy as np

from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement


class ColorRestoration(AbstractAlgorithm):
    """
    Восстановление цвета RGB по эталонному изображению.

    Использует:
    1. Индексную таблицу по яркости.
    2. Локальные гистограммы яркости.
    3. Сравнение гистограмм окрестностей.
    4. Пространственное соответствие для одинаковых сцен.
    5. Гауссово сглаживание цветности.

    Все вычисления реализованы на NumPy.
    IR и разметка не изменяются.
    """

    def __init__(
        self,
        reference_image,
        name="ColorRestoration",
        seed=0,
        neighborhood_size=9,
        smoothing_sigma=1.5,
    ):
        super().__init__(
            name=name,
            seed=seed,
            neighborhood_size=neighborhood_size,
            smoothing_sigma=smoothing_sigma,
        )

        self.reference_image = self._validate_image(reference_image).copy()
        self._reference_cache = None

    @staticmethod
    def _validate_image(image):
        if not isinstance(image, np.ndarray):
            raise ValueError("Ожидается numpy-массив")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Ожидается RGB (H, W, 3)")

        if image.size == 0 or image.dtype != np.uint8:
            raise ValueError("Ожидается непустое uint8 изображение")

        return image

    def set_params(self, **params):
        allowed = {"neighborhood_size", "smoothing_sigma"}

        for key in params:
            if key not in allowed:
                raise ValueError(f"Неизвестный параметр: {key}")

        updated = self.params
        updated.update(params)

        size = updated.get("neighborhood_size", 9)
        sigma = updated.get("smoothing_sigma", 1.5)

        if (
            not isinstance(size, (int, np.integer))
            or isinstance(size, (bool, np.bool_))
            or size < 3
            or size % 2 == 0
        ):
            raise ValueError(
                "neighborhood_size должен быть нечётным >= 3"
            )

        if (
            not isinstance(
                sigma,
                (int, float, np.integer, np.floating),
            )
            or isinstance(sigma, (bool, np.bool_))
            or not np.isfinite(sigma)
            or sigma <= 0
        ):
            raise ValueError("smoothing_sigma должен быть > 0")

        self._params = updated
        return self

    @staticmethod
    def _to_gray(image):
        rgb = image.astype(np.float64)

        gray = (
            0.299 * rgb[..., 0]
            + 0.587 * rgb[..., 1]
            + 0.114 * rgb[..., 2]
        )

        return np.rint(
            np.clip(gray, 0, 255)
        ).astype(np.uint8)

    @staticmethod
    def _local_mean(gray, size):
        """Средняя яркость окрестности size x size."""
        radius = size // 2

        padded = np.pad(
            gray.astype(np.float64),
            radius,
            mode="edge",
        )

        integral = np.pad(
            padded,
            ((1, 0), (1, 0)),
            mode="constant",
        ).cumsum(axis=0).cumsum(axis=1)

        sums = (
            integral[size:, size:]
            - integral[:-size, size:]
            - integral[size:, :-size]
            + integral[:-size, :-size]
        )

        return np.rint(
            np.clip(sums / (size * size), 0, 255)
        ).astype(np.uint8)

    @staticmethod
    def _local_histograms(gray, size, bins=8):
        """
        Нормированные локальные гистограммы яркости.

        Результат: массив (H, W, bins).
        Каждая гистограмма имеет сумму 1.
        """
        height, width = gray.shape
        radius = size // 2

        quantized = np.minimum(
            gray.astype(np.int32) * bins // 256,
            bins - 1,
        )

        histograms = np.empty(
            (height, width, bins),
            dtype=np.float32,
        )

        for bin_id in range(bins):
            mask = (quantized == bin_id).astype(np.float64)

            padded = np.pad(
                mask,
                radius,
                mode="edge",
            )

            integral = np.pad(
                padded,
                ((1, 0), (1, 0)),
                mode="constant",
            ).cumsum(axis=0).cumsum(axis=1)

            counts = (
                integral[size:, size:]
                - integral[:-size, size:]
                - integral[size:, :-size]
                + integral[:-size, :-size]
            )

            histograms[..., bin_id] = (
                counts / (size * size)
            )

        return histograms

    @staticmethod
    def _rgb_to_chroma(image):
        """Преобразование RGB в Cb, Cr по BT.601."""
        rgb = image.astype(np.float64)

        r = rgb[..., 0]
        g = rgb[..., 1]
        b = rgb[..., 2]

        cb = (
            128.0
            - 0.168736 * r
            - 0.331264 * g
            + 0.5 * b
        )

        cr = (
            128.0
            + 0.5 * r
            - 0.418688 * g
            - 0.081312 * b
        )

        return np.stack((cb, cr), axis=-1)

    @staticmethod
    def _ycbcr_to_rgb(y, chroma):
        y = y.astype(np.float64)

        cb = chroma[..., 0] - 128.0
        cr = chroma[..., 1] - 128.0

        r = y + 1.402 * cr
        g = y - 0.344136 * cb - 0.714136 * cr
        b = y + 1.772 * cb

        rgb = np.stack((r, g, b), axis=-1)

        return np.rint(
            np.clip(rgb, 0, 255)
        ).astype(np.uint8)

    @staticmethod
    def _gaussian_blur(image, sigma):
        """Разделимая гауссова свёртка на NumPy."""
        radius = max(1, int(np.ceil(3 * sigma)))

        x = np.arange(
            -radius,
            radius + 1,
            dtype=np.float64,
        )

        kernel = np.exp(
            -0.5 * (x / sigma) ** 2
        )

        kernel /= kernel.sum()

        blurred = image.astype(np.float64)

        for axis in (0, 1):
            padding = [(0, 0)] * blurred.ndim
            padding[axis] = (radius, radius)

            padded = np.pad(
                blurred,
                padding,
                mode="edge",
            )

            result = np.zeros_like(blurred)

            for offset, weight in enumerate(kernel):
                slices = [slice(None)] * blurred.ndim

                slices[axis] = slice(
                    offset,
                    offset + blurred.shape[axis],
                )

                result += weight * padded[tuple(slices)]

            blurred = result

        return blurred

    def _build_color_table(self):
        """
        Индексная таблица:
        [яркость, средняя яркость окружения] -> Cb, Cr.

        Используется как предварительная оценка цвета.
        """
        reference = self.reference_image
        gray = self._to_gray(reference)
        local = self._local_mean(gray, self.get_param("neighborhood_size", 9))
        chroma = self._rgb_to_chroma(reference)

        brightness = gray.ravel().astype(np.int32)
        context = (local.ravel() // 16).astype(np.int32)

        sums = np.zeros(
            (256, 16, 2),
            dtype=np.float64,
        )

        counts = np.zeros(
            (256, 16),
            dtype=np.int64,
        )

        np.add.at(
            counts,
            (brightness, context),
            1,
        )

        for channel in range(2):
            np.add.at(
                sums[..., channel],
                (brightness, context),
                chroma[..., channel].ravel(),
            )

        valid = counts > 0
        table = np.zeros_like(sums)

        table[valid] = (
            sums[valid] / counts[valid, None]
        )

        known = np.argwhere(valid)
        missing = np.argwhere(~valid)

        for y, context_bin in missing:
            distance = (
                (known[:, 0] - y) ** 2
                + 256 * (known[:, 1] - context_bin) ** 2
            )

            nearest = known[np.argmin(distance)]

            table[y, context_bin] = table[
                nearest[0],
                nearest[1],
            ]

        return table

    def _prepare_reference(self):
        """Кэш характеристик эталона с проверкой его содержимого."""
        reference = self._validate_image(self.reference_image)
        size = self.get_param("neighborhood_size", 9)
        cache = self._reference_cache
        if (cache is not None and cache["size"] == size
                and np.array_equal(cache["image"], reference)):
            return cache

        gray = self._to_gray(reference)
        local = self._local_mean(gray, size)
        hist = self._local_histograms(gray, size)
        chroma = self._rgb_to_chroma(reference)
        h, w = gray.shape
        stride = max(1, int(np.ceil(np.sqrt(h * w / 4096))))
        sy, sx = np.mgrid[0:h:stride, 0:w:stride]
        sy, sx = sy.ravel(), sx.ravel()
        sg = gray[sy, sx].astype(np.float64)
        sl = local[sy, sx].astype(np.float64)
        sh = hist[sy, sx].astype(np.float64)
        sc = chroma[sy, sx]
        groups = [np.flatnonzero(sg.astype(np.int32) // 16 == g)
                  for g in range(16)]
        candidates = [np.concatenate(groups[max(0, g-1):min(16, g+2)])
                      for g in range(16)]
        # Для каждой пары интервалов яркости и средней яркости
        # заранее выбираем до 64 ближайших образцов.
        shortlists = []
        for g, indices in enumerate(candidates):
            for k in range(16):
                distance = (2 * (sg[indices] - (16 * g + 7.5)) ** 2
                            + (sl[indices] - (16 * k + 7.5)) ** 2)
                order = np.argsort(distance, kind="stable")[:64]
                shortlists.append(indices[order])
        cache = dict(image=reference.copy(), size=size, gray=gray,
                     local=local, hist=hist, chroma=chroma,
                     sy=sy, sx=sx, sg=sg, sl=sl, sh=sh, sc=sc,
                     candidates=shortlists, table=self._build_color_table())
        self._reference_cache = cache
        return cache

    def _match_histograms(self, gray, local, histograms, initial_chroma):
        """Приближённый поиск по прежней метрике среди 64 кандидатов."""
        c = self._prepare_reference()
        h, w = gray.shape
        same_shape = gray.shape == c["gray"].shape
        g = gray.ravel().astype(np.float64)
        l = local.ravel().astype(np.float64)
        hist = histograms.reshape(-1, histograms.shape[-1])
        result = initial_chroma.copy().reshape(-1, 2)
        group_ids = (gray.ravel().astype(np.int32) // 16 * 16
                     + local.ravel().astype(np.int32) // 16)
        if same_shape:
            rg = c["gray"].ravel().astype(np.float64)
            rl = c["local"].ravel().astype(np.float64)
            rh = c["hist"].reshape(-1, hist.shape[1])
            rc = c["chroma"].reshape(-1, 2)

        for group_id, candidates in enumerate(c["candidates"]):
            if candidates.size == 0:
                continue
            pixels = np.flatnonzero(group_ids == group_id)
            sg = c["sg"][candidates]
            sl = c["sl"][candidates]
            sh = c["sh"][candidates]
            sc = c["sc"][candidates]
            sx = c["sx"][candidates]
            sy = c["sy"][candidates]

            for start in range(0, pixels.size, 1024):
                ids = pixels[start:start + 1024]
                bd = (sg[None, :] - g[ids, None]) / 255.0
                ld = (sl[None, :] - l[ids, None]) / 255.0
                hd = np.sum(np.abs(sh[None, :, :] - hist[ids, None, :]), axis=2) / 2.0
                score = 2.0 * bd ** 2 + ld ** 2 + 3.0 * hd ** 2
                if same_shape:
                    y, x = np.divmod(ids, w)
                    spatial = (((sx[None, :] - x[:, None]) / max(1, w)) ** 2
                               + ((sy[None, :] - y[:, None]) / max(1, h)) ** 2)
                    score += 2.0 * spatial

                best = np.argmin(score, axis=1)
                result[ids] = sc[best]
                if same_shape:
                    direct_hd = np.sum(np.abs(rh[ids] - hist[ids]), axis=1) / 2.0
                    direct = (2.0 * ((rg[ids] - g[ids]) / 255.0) ** 2
                              + ((rl[ids] - l[ids]) / 255.0) ** 2
                              + 3.0 * direct_hd ** 2)
                    use_direct = direct <= score[np.arange(ids.size), best]
                    result[ids[use_direct]] = rc[ids[use_direct]]

        return result.reshape(h, w, 2)

    def _apply_to_image(self, image):
        image = self._validate_image(image)

        size = self.get_param(
            "neighborhood_size", 9
        )

        sigma = self.get_param(
            "smoothing_sigma", 1.5
        )

        gray = self._to_gray(image)

        local = self._local_mean(
            gray, size
        )

        histograms = self._local_histograms(
            gray, size
        )

        table = self._prepare_reference()["table"]

        initial_chroma = table[
            gray,
            local // 16,
        ].copy()

        chroma = self._match_histograms(
            gray,
            local,
            histograms,
            initial_chroma,
        )

        chroma = self._gaussian_blur(
            chroma,
            sigma,
        )

        return self._ycbcr_to_rgb(
            gray,
            chroma,
        )

    def apply(
        self,
        ir: DataElement,
        rgb: DataElement,
    ) -> tuple[DataElement, DataElement]:

        restored = self._apply_to_image(
            rgb.image
        )

        new_ir = DataElement(
            ir.image.copy(),
            [item.copy() for item in ir.markup],
            ir.is_ir,
        )

        new_rgb = DataElement(
            restored,
            [item.copy() for item in rgb.markup],
            rgb.is_ir,
        )

        return new_ir, new_rgb

    def describe(self):
        return (
            "Восстановление цвета RGB по эталону: "
            "индексная таблица яркости, "
            "локальные гистограммы окрестности, "
            "поиск похожих областей (до 64 кандидатов) и "
            "гауссово сглаживание на NumPy."
        )
