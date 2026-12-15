
import math

import numpy as np
from PIL import Image

from algorithms.abstract_algorithm import (
    AbstractAlgorithm,
    DataElement,
)
from algorithms.object_scale_normalization import (
    ObjectScaleNormalization,
)


class ObjectCopyPaste(AbstractAlgorithm):
    """
    Copy-Paste парных RGB/IR объектов.

    Поддерживает:
    - независимые bbox для RGB и IR;
    - масштабирование 0.7..1.3;
    - поворот -20..20 градусов;
    - маску NumPy или пользовательскую маску;
    - альфа-смешивание;
    - IoU < 0.3;
    - до трёх новых объектов;
    - обновление разметки RGB и IR.
    """

    def __init__(
        self,
        name="ObjectCopyPaste",
        seed=42,
        scale_factor=1.0,
        angle=0.0,
        feather=8,
        max_objects=1,
        max_iou=0.3,
        max_attempts=100,
        use_mask=False,
        mask_mode="grabcut",
    ):
        super().__init__(name=name, seed=seed)

        self._mask = None

        self.set_params(
            scale_factor=scale_factor,
            angle=angle,
            feather=feather,
            max_objects=max_objects,
            max_iou=max_iou,
            max_attempts=max_attempts,
            use_mask=use_mask,
            mask_mode=mask_mode,
        )

    def set_params(self, **params):
        allowed = {
            "scale_factor",
            "angle",
            "feather",
            "max_objects",
            "max_iou",
            "max_attempts",
            "use_mask",
            "mask_mode",
        }

        if any(key not in allowed for key in params):
            raise ValueError("Неизвестный параметр алгоритма")

        values = self.params
        values.update(params)

        def number(value):
            return (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            )

        scale = values["scale_factor"]
        angle = values["angle"]
        feather = values["feather"]
        count = values["max_objects"]
        iou = values["max_iou"]
        attempts = values["max_attempts"]

        if not number(scale) or not 0.7 <= scale <= 1.3:
            raise ValueError("scale_factor: 0.7..1.3")

        if not number(angle) or not -20 <= angle <= 20:
            raise ValueError("angle: -20..20")

        if not number(feather) or not 4 <= feather <= 12:
            raise ValueError("feather: 4..12")

        if type(count) is not int or not 1 <= count <= 3:
            raise ValueError("max_objects: 1..3")

        if not number(iou) or not 0 < iou <= 0.3:
            raise ValueError("max_iou: (0, 0.3]")

        if type(attempts) is not int or attempts < 1:
            raise ValueError("max_attempts должен быть > 0")

        if type(values["use_mask"]) is not bool:
            raise ValueError("use_mask должен быть bool")

        if values["mask_mode"] not in (
            "grabcut",
            "numpy",
            "rectangle",
        ):
            raise ValueError(
                "mask_mode: grabcut или rectangle"
            )

        self._params = values
        return self

    def set_mask(self, mask):
        """
        Задаёт внешнюю маску полного RGB-кадра.
        Ненулевые пиксели соответствуют объекту.
        """
        if mask is None:
            self._mask = None
            return self

        if (
            not isinstance(mask, np.ndarray)
            or mask.ndim != 2
            or mask.size == 0
            or not np.issubdtype(mask.dtype, np.number)
            or not np.all(np.isfinite(mask))
        ):
            raise ValueError("Некорректная маска")

        self._mask = (
            (mask > 0).astype(np.uint8) * 255
        )

        return self

    @staticmethod
    def _bounds(bbox, image):
        """Получает границы bbox внутри изображения."""
        height, width = image.shape[:2]

        values = [
            bbox[key]
            for key in ("x", "y", "width", "height")
        ]

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in values
        ):
            raise ValueError("Некорректные координаты bbox")

        x, y, w, h = values

        if w <= 0 or h <= 0:
            raise ValueError("Некорректный размер bbox")

        x1 = max(0, math.floor(x))
        y1 = max(0, math.floor(y))
        x2 = min(width, math.ceil(x + w))
        y2 = min(height, math.ceil(y + h))

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    @staticmethod
    def _iou(a, b):
        ax1, ay1 = a["x"], a["y"]
        ax2 = ax1 + a["width"]
        ay2 = ay1 + a["height"]

        bx1, by1 = b["x"], b["y"]
        bx2 = bx1 + b["width"]
        by2 = by1 + b["height"]

        w = max(0, min(ax2, bx2) - max(ax1, bx1))
        h = max(0, min(ay2, by2) - max(ay1, by1))

        intersection = w * h
        union = (
            a["width"] * a["height"]
            + b["width"] * b["height"]
            - intersection
        )

        return intersection / union if union > 0 else 0.0

    @staticmethod
    def _new_id(markups):
        ids = [
            item["id"]
            for item in markups
            if type(item.get("id")) is int
        ]
        return max(ids, default=0) + 1

    @staticmethod
    def _resize(image, width, height, nearest=False):
        method = (
            Image.Resampling.NEAREST
            if nearest
            else Image.Resampling.BILINEAR
        )
        return np.asarray(
            Image.fromarray(image).resize(
                (width, height),
                resample=method,
            )
        ).copy()

    @staticmethod
    def _rotate(image, angle, nearest=False):
        method = (
            Image.Resampling.NEAREST
            if nearest
            else Image.Resampling.BILINEAR
        )
        return np.asarray(
            Image.fromarray(image).rotate(
                angle,
                resample=method,
                expand=True,
                fillcolor=0,
            )
        ).copy()

    @staticmethod
    def _mask_bbox(mask):
        """Находит минимальную рамку непустой маски."""
        ys, xs = np.where(mask > 0)

        if len(xs) == 0:
            return None

        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1

        return {
            "x": x1,
            "y": y1,
            "width": x2 - x1,
            "height": y2 - y1,
        }

    @staticmethod
    def _kmeans(samples, k=5):
        """Детерминированная кластеризация цветовых признаков."""
        samples = np.asarray(samples, dtype=np.float64)
        centers = [samples.mean(axis=0)]

        for _ in range(1, min(k, len(samples))):
            d = (
                (samples[:, None] - np.array(centers)) ** 2
            ).sum(axis=2)

            centers.append(
                samples[np.argmax(d.min(axis=1))]
            )

        centers = np.array(centers)

        for _ in range(15):
            labels = (
                (samples[:, None] - centers) ** 2
            ).sum(axis=2).argmin(axis=1)

            updated = centers.copy()

            for i in range(len(centers)):
                if np.any(labels == i):
                    updated[i] = samples[
                        labels == i
                    ].mean(axis=0)

            if np.allclose(updated, centers):
                break

            centers = updated

        return centers

    @staticmethod
    def _morph(mask, dilate):
        h, w = mask.shape

        padded = np.pad(
            mask,
            1,
            constant_values=False,
        )

        result = (
            np.zeros_like(mask)
            if dilate
            else np.ones_like(mask)
        )

        for y in range(3):
            for x in range(3):
                region = padded[
                    y:y + h,
                    x:x + w,
                ]

                if dilate:
                    result |= region
                else:
                    result &= region

        return result

    @staticmethod
    def _components(mask):
        visited = np.zeros_like(
            mask,
            dtype=bool,
        )

        h, w = mask.shape

        for y, x in np.argwhere(mask):

            if visited[y, x]:
                continue

            stack = [(int(y), int(x))]
            visited[y, x] = True
            points = []

            while stack:

                cy, cx = stack.pop()

                points.append((cy, cx))

                for dy, dx in (
                    (0, 1),
                    (0, -1),
                    (1, 0),
                    (-1, 0),
                ):
                    ny = cy + dy
                    nx = cx + dx

                    if (
                        0 <= ny < h
                        and 0 <= nx < w
                        and mask[ny, nx]
                        and not visited[ny, nx]
                    ):
                        visited[ny, nx] = True
                        stack.append((ny, nx))

            yield np.asarray(points)

    @classmethod
    def _fill_holes(cls, mask):
        result = mask.copy()

        h, w = mask.shape

        for points in cls._components(~mask):

            y, x = points.T

            if not np.any(
                (y == 0)
                | (x == 0)
                | (y == h - 1)
                | (x == w - 1)
            ):
                result[y, x] = True

        return result

    def _numpy_mask(
        self,
        rgb_image,
        bbox,
        ir_patch=None,
    ):
        bounds = self._bounds(
            bbox,
            rgb_image,
        )

        if bounds is None:
            return None

        x1, y1, x2, y2 = bounds

        h = y2 - y1
        w = x2 - x1

        if min(h, w) < 4:
            return None

        margin = max(4, min(h, w) // 4)

        a = max(0, x1 - margin)
        b = max(0, y1 - margin)

        c = min(
            rgb_image.shape[1],
            x2 + margin,
        )

        d = min(
            rgb_image.shape[0],
            y2 + margin,
        )

        roi = rgb_image[
            b:d,
            a:c,
        ].astype(float) / 255

        region = np.zeros(
            roi.shape[:2],
            bool,
        )

        region[
            y1 - b:y2 - b,
            x1 - a:x2 - a,
        ] = True

        patch = rgb_image[
            y1:y2,
            x1:x2,
        ].astype(float) / 255

        # Образцы фона.

        bg = roi[~region]

        if not len(bg):
            return None

        # Образцы переднего плана.

        fg = patch[
            :,
            w // 3:max(w // 3 + 1, 2 * w // 3),
        ].reshape(-1, 3)

        # Кластеризация переднего плана и фона.

        f = self._kmeans(
            fg[::max(1, len(fg) // 4000)]
        )

        g = self._kmeans(
            bg[::max(1, len(bg) // 4000)]
        )

        df = (
            (patch[:, :, None, :] - f) ** 2
        ).sum(axis=3).min(axis=2)

        db = (
            (patch[:, :, None, :] - g) ** 2
        ).sum(axis=3).min(axis=2)

        score = (
            (db - df)
            / (db + df + 0.01)
        )

        # Дополнительная информация
        # из инфракрасного изображения.

        if ir_patch is not None:

            thermal = self._resize(
                ir_patch,
                w,
                h,
            ).astype(float) / 255

            border = np.concatenate((
                thermal[:, 0],
                thermal[:, -1],
            ))

            center = thermal[
                :,
                w // 3:max(w // 3 + 1, 2 * w // 3),
            ]

            contrast = (
                np.median(center)
                - np.median(border)
            )

            if abs(contrast) > 0.08:

                score += 0.35 * np.clip(
                    (
                        thermal - np.median(border)
                    )
                    * np.sign(contrast)
                    / abs(contrast),
                    -1,
                    1,
                )

        # Формирование бинарной маски.

        mask = score > 0.03

        # Морфологическое замыкание.

        mask = self._morph(
            self._morph(mask, True),
            False,
        ) | mask

        # Выделение крупнейшей компоненты.

        components = list(
            self._components(mask)
        )

        if not components:
            return None

        points = max(
            components,
            key=len,
        )

        mask = np.zeros(
            (h, w),
            bool,
        )

        mask[tuple(points.T)] = True

        # Заполнение внутренних отверстий.

        mask = self._fill_holes(mask)

        # Проверка качества маски.

        ys, xs = np.where(mask)

        if (
            mask.mean() < 0.20
            or mask.mean() > 0.95
            or np.ptp(ys) + 1 < 0.75 * h
        ):
            return None

        return mask.astype(np.uint8) * 255

    def _grabcut_mask(self, rgb_image, bbox):
        """
        Название сохранено для совместимости с GUI.
        Фактически используется сегментация NumPy.
        """
        return self._numpy_mask(
            rgb_image,
            bbox,
        )

    @classmethod
    def _feather_mask(cls, mask, feather):

        binary = mask > 0
        current = binary.copy()

        distance = np.zeros(
            binary.shape,
            np.float32,
        )

        for _ in range(int(math.ceil(feather))):

            distance[current] += 1

            current = cls._morph(
                current,
                False,
            )

            if not current.any():
                break

        # Сохранение непрозрачности
        # тонких частей силуэта.

        radius = int(math.ceil(feather))

        h, w = binary.shape

        padded = np.pad(
            distance,
            radius,
        )

        peak = np.zeros_like(distance)

        for y in range(2 * radius + 1):
            for x in range(2 * radius + 1):

                np.maximum(
                    peak,
                    padded[
                        y:y + h,
                        x:x + w,
                    ],
                    out=peak,
                )

        return np.clip(
            distance / np.maximum(
                1,
                np.minimum(feather, peak),
            ),
            0,
            1,
        )

    def _source_mask(
        self,
        rgb_image,
        bbox,
        ir_patch=None,
    ):
        bounds = self._bounds(
            bbox,
            rgb_image,
        )

        if bounds is None:
            return None

        x1, y1, x2, y2 = bounds

        height = y2 - y1
        width = x2 - x1

        # Пользовательская маска.

        if self._mask is not None:

            if self._mask.shape != rgb_image.shape[:2]:
                raise ValueError(
                    "Размер маски не совпадает с RGB"
                )

            return self._mask[
                y1:y2,
                x1:x2,
            ].copy()

        if self.get_param("use_mask", False):
            raise ValueError(
                "use_mask=True, но маска не задана"
            )

        # Автоматическая сегментация.

        if self.get_param(
            "mask_mode",
            "grabcut",
        ) in ("grabcut", "numpy"):

            mask = (
                self._grabcut_mask(
                    rgb_image,
                    bbox,
                )
                if ir_patch is None
                else self._numpy_mask(
                    rgb_image,
                    bbox,
                    ir_patch,
                )
            )

            if mask is not None:
                return mask

        # Резервный режим:
        # прямоугольная маска.

        return np.full(
            (height, width),
            255,
            dtype=np.uint8,
        )

    def _prepare_pair(
        self,
        ir_image,
        rgb_image,
        ir_bbox,
        rgb_bbox,
    ):
        """
        Вырезает RGB и IR по независимым bbox.

        Нормализация выполняется с помощью №15.
        Затем обе модальности приводятся к единому
        размеру, поворачиваются и получают маску.
        """

        normalizer = ObjectScaleNormalization(
            self.get_param(
                "scale_factor",
                1.0,
            )
        )

        # Масштабная нормализация RGB.

        _, rgb_patch, _ = normalizer.prepare(
            rgb_image,
            rgb_image,
            rgb_bbox,
        )

        # Масштабная нормализация IR.

        ir_patch, _, _ = normalizer.prepare(
            ir_image,
            np.repeat(
                ir_image[:, :, None],
                3,
                axis=2,
            ),
            ir_bbox,
        )

        rgb_bounds = self._bounds(
            rgb_bbox,
            rgb_image,
        )

        mask = self._source_mask(
            rgb_image,
            rgb_bbox,
            ir_patch,
        )

        if mask is None:
            return None

        # Масштабирование исходной маски.

        rgb_height, rgb_width = (
            rgb_patch.shape[:2]
        )

        mask = self._resize(
            mask,
            rgb_width,
            rgb_height,
            nearest=True,
        )

        # Приведение IR к размеру RGB.

        ir_patch = self._resize(
            ir_patch,
            rgb_width,
            rgb_height,
        )

        # Согласованный поворот.

        angle = self.get_param(
            "angle",
            0.0,
        )

        rgb_patch = self._rotate(
            rgb_patch,
            angle,
        )

        ir_patch = self._rotate(
            ir_patch,
            angle,
        )

        mask = self._rotate(
            mask,
            angle,
            nearest=True,
        )

        if self._mask_bbox(mask) is None:
            return None

        # Формирование альфа-маски.

        alpha = self._feather_mask(
            mask,
            self.get_param("feather", 8),
        )

        return (
            ir_patch,
            rgb_patch,
            mask,
            alpha,
        )

    @staticmethod
    def _paste(
        image,
        patch,
        alpha,
        x,
        y,
    ):
        result = image.copy()

        h, w = patch.shape[:2]

        region = result[
            y:y + h,
            x:x + w,
        ].astype(np.float32)

        source = patch.astype(np.float32)

        weights = (
            alpha[:, :, None]
            if image.ndim == 3
            else alpha
        )

        # Альфа-смешивание.

        blended = (
            source * weights
            + region * (1 - weights)
        )

        result[
            y:y + h,
            x:x + w,
        ] = np.clip(
            np.rint(blended),
            0,
            255,
        ).astype(np.uint8)

        return result

    def _find_position(
        self,
        rng,
        patch_width,
        patch_height,
        frame_width,
        frame_height,
        local_bbox,
        existing,
    ):
        if (
            patch_width > frame_width
            or patch_height > frame_height
        ):
            return None

        for _ in range(
            self.get_param("max_attempts", 100)
        ):
            x = int(rng.integers(
                0,
                frame_width - patch_width + 1,
            ))

            y = int(rng.integers(
                0,
                frame_height - patch_height + 1,
            ))

            candidate = {
                "x": x + local_bbox["x"],
                "y": y + local_bbox["y"],
                "width": local_bbox["width"],
                "height": local_bbox["height"],
            }

            # Проверка IoU со всеми объектами.

            if all(
                self._iou(candidate, box)
                < self.get_param("max_iou", 0.3)
                for box in existing
            ):
                return x, y, candidate

        return None

    def apply(
        self,
        ir: DataElement,
        rgb: DataElement,
    ):
        """Выполняет парный Copy-Paste."""

        ObjectScaleNormalization._validate_image(
            ir.image
        )

        ObjectScaleNormalization._validate_image(
            rgb.image
        )

        if ir.image.ndim != 2:
            raise ValueError(
                "IR должен быть двумерным"
            )

        if rgb.image.ndim != 3:
            raise ValueError(
                "RGB должен быть трёхканальным"
            )

        if ir.image.shape[:2] != rgb.image.shape[:2]:
            raise ValueError(
                "Размеры RGB и IR должны совпадать"
            )

        # Копирование исходных изображений.

        result_ir = ir.image.copy()
        result_rgb = rgb.image.copy()

        ir_markup = [
            item.copy()
            for item in ir.markup
        ]

        rgb_markup = [
            item.copy()
            for item in rgb.markup
        ]

        def make_result():
            return (
                DataElement(
                    result_ir,
                    ir_markup,
                    ir.is_ir,
                ),
                DataElement(
                    result_rgb,
                    rgb_markup,
                    rgb.is_ir,
                ),
            )

        if not ir.markup or not rgb.markup:
            return make_result()

        height, width = rgb.image.shape[:2]

        # Сопоставление объектов RGB и IR
        # по track_id и class_id.

        ir_lookup = {
            (
                item.get("track_id"),
                item.get("class_id"),
            ): item

            for item in ir.markup
        }

        sources = []

        for rgb_item in rgb.markup:

            key = (
                rgb_item.get("track_id"),
                rgb_item.get("class_id"),
            )

            if key in ir_lookup:
                sources.append(
                    (
                        rgb_item,
                        ir_lookup[key],
                    )
                )

        if not sources:
            return make_result()

        # Воспроизводимость через seed.

        rng = np.random.default_rng(
            self._seed
        )

        existing = [
            item.copy()
            for item in rgb_markup + ir_markup
        ]

        next_id = self._new_id(existing)

        inserted = 0

        # Возможность повторного копирования
        # одного исходного объекта.

        source_indices = np.tile(
            rng.permutation(len(sources)),
            self.get_param("max_objects", 1),
        )

        for index in source_indices:

            if inserted >= self.get_param(
                "max_objects",
                1,
            ):
                break

            rgb_source, ir_source = sources[
                int(index)
            ]

            # Подготовка объекта.

            prepared = self._prepare_pair(
                ir.image,
                rgb.image,
                ir_source,
                rgb_source,
            )

            if prepared is None:
                continue

            (
                ir_patch,
                rgb_patch,
                mask,
                alpha,
            ) = prepared

            local_bbox = self._mask_bbox(mask)

            patch_h, patch_w = mask.shape

            # Поиск допустимого положения.

            position = self._find_position(
                rng,
                patch_w,
                patch_h,
                width,
                height,
                local_bbox,
                existing,
            )

            if position is None:
                continue

            x, y, new_bbox = position

            # Вставка в RGB.

            result_rgb = self._paste(
                result_rgb,
                rgb_patch,
                alpha,
                x,
                y,
            )

            # Вставка в IR.

            result_ir = self._paste(
                result_ir,
                ir_patch,
                alpha,
                x,
                y,
            )

            # Формирование уникального track_id
            # в пределах текущей пары кадров.

            while any(
                str(item.get("track_id"))
                == f"copy_{next_id}"
                for item in rgb_markup + ir_markup
            ):
                next_id += 1

            new_track_id = f"copy_{next_id}"

            # Формирование новой разметки.

            for source, target in (
                (rgb_source, rgb_markup),
                (ir_source, ir_markup),
            ):
                item = source.copy()

                item.update({
                    "id": next_id,
                    "track_id": new_track_id,

                    "x": new_bbox["x"],
                    "y": new_bbox["y"],

                    "width": new_bbox["width"],
                    "height": new_bbox["height"],

                    "iscrowd": 0,

                    "is_occlured": False,
                    "is_truncated": False,

                    "pair_id": rgb_source.get(
                        "pair_id",
                        rgb_source.get("image_n"),
                    ),
                })

                target.append(item)

            # Учитываем новый объект при
            # последующих проверках IoU.

            existing.append(new_bbox)

            next_id += 1
            inserted += 1

        return make_result()

    def describe(self):
        return (
            "Copy-Paste RGB/IR с независимыми bbox, "
            "маской NumPy, масштабированием 0.7..1.3, "
            "поворотом ±20°, альфа-смешиванием "
            "4..12 px и IoU < 0.3."
        )
