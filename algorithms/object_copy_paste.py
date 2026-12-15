
import math

import cv2
import numpy as np
from PIL import Image, ImageFilter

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
    - маску GrabCut или пользовательскую маску;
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

    def _grabcut_mask(self, rgb_image, bbox):
        """
        Строит приближённую маску объекта
        с помощью GrabCut.

        При неудаче возвращает None.
        """
        bounds = self._bounds(bbox, rgb_image)

        if bounds is None:
            return None

        x1, y1, x2, y2 = bounds
        height, width = rgb_image.shape[:2]

        # GrabCut требует фон вокруг объекта.
        margin = max(12, int(max(
            x2 - x1,
            y2 - y1,
        ) * 0.2))

        rx1 = max(0, x1 - margin)
        ry1 = max(0, y1 - margin)
        rx2 = min(width, x2 + margin)
        ry2 = min(height, y2 + margin)

        roi = rgb_image[
            ry1:ry2,
            rx1:rx2,
        ].copy()

        if roi.shape[0] < 4 or roi.shape[1] < 4:
            return None

        local_rect = (
            x1 - rx1,
            y1 - ry1,
            x2 - x1,
            y2 - y1,
        )

        # Маска: вне bbox — гарантированный фон,
        # внутри bbox — вероятный передний план.
        gc_mask = np.full(
            roi.shape[:2],
            cv2.GC_BGD,
            dtype=np.uint8,
        )

        lx, ly, lw, lh = local_rect

        gc_mask[
            ly:ly + lh,
            lx:lx + lw,
        ] = cv2.GC_PR_FGD

        # Центральную часть считаем передним планом.
        cx1 = lx + int(lw * 0.35)
        cx2 = lx + int(lw * 0.65)
        cy1 = ly + int(lh * 0.25)
        cy2 = ly + int(lh * 0.75)

        if cx2 <= cx1 or cy2 <= cy1:
            return None

        gc_mask[cy1:cy2, cx1:cx2] = cv2.GC_FGD

        bg_model = np.zeros((1, 65), np.float64)
        fg_model = np.zeros((1, 65), np.float64)

        try:
            cv2.grabCut(
                cv2.cvtColor(roi, cv2.COLOR_RGB2BGR),
                gc_mask,
                None,
                bg_model,
                fg_model,
                5,
                cv2.GC_INIT_WITH_MASK,
            )
        except cv2.error:
            return None

        binary = np.where(
            (gc_mask == cv2.GC_FGD)
            | (gc_mask == cv2.GC_PR_FGD),
            255,
            0,
        ).astype(np.uint8)

        # Убираем небольшие изолированные области.
        count, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                binary,
                connectivity=8,
            )
        )

        if count <= 1:
            return None

        largest = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        binary = (
            (labels == largest).astype(np.uint8) * 255
        )

        # Возвращаем маску именно bbox, не всего ROI.
        object_mask = binary[
            ly:ly + lh,
            lx:lx + lw,
        ].copy()

        if np.count_nonzero(object_mask) < 10:
            return None

        return object_mask

    def _source_mask(self, rgb_image, bbox):
        bounds = self._bounds(bbox, rgb_image)

        if bounds is None:
            return None

        x1, y1, x2, y2 = bounds
        height = y2 - y1
        width = x2 - x1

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

        if self.get_param("mask_mode", "grabcut") == "grabcut":
            mask = self._grabcut_mask(rgb_image, bbox)

            if mask is not None:
                return mask

        # Резервный режим: прямоугольная маска.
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
            self.get_param("scale_factor", 1.0)
        )

        # Для №15 передаём одно изображение дважды,
        # чтобы использовать его проверенную логику
        # извлечения и масштабирования.
        _, rgb_patch, _ = normalizer.prepare(
            rgb_image,
            rgb_image,
            rgb_bbox,
        )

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
            rgb_bbox, rgb_image
        )

        mask = self._source_mask(
            rgb_image, rgb_bbox
        )

        if mask is None:
            return None

        # Масштабируем исходную маску до RGB-фрагмента.
        rgb_height, rgb_width = rgb_patch.shape[:2]

        mask = self._resize(
            mask,
            rgb_width,
            rgb_height,
            nearest=True,
        )

        # Разные bbox имеют разные размеры.
        # Для согласованной вставки используем
        # размер RGB-фрагмента как общий холст.
        ir_patch = self._resize(
            ir_patch,
            rgb_width,
            rgb_height,
        )

        angle = self.get_param("angle", 0.0)

        rgb_patch = self._rotate(
            rgb_patch, angle
        )

        ir_patch = self._rotate(
            ir_patch, angle
        )

        mask = self._rotate(
            mask,
            angle,
            nearest=True,
        )

        if self._mask_bbox(mask) is None:
            return None

        alpha = np.asarray(
            Image.fromarray(mask).filter(
                ImageFilter.GaussianBlur(
                    radius=self.get_param("feather", 8) / 2
                )
            ),
            dtype=np.float32,
        ) / 255.0

        return ir_patch, rgb_patch, mask, alpha

    @staticmethod
    def _paste(image, patch, alpha, x, y):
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

        blended = (
            source * weights
            + region * (1 - weights)
        )

        result[
            y:y + h,
            x:x + w,
        ] = np.clip(
            np.rint(blended), 0, 255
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

            if all(
                self._iou(candidate, box)
                < self.get_param("max_iou", 0.3)
                for box in existing
            ):
                return x, y, candidate

        return None

    def apply(self, ir: DataElement, rgb: DataElement):
        """Выполняет парный Copy-Paste."""

        ObjectScaleNormalization._validate_image(
            ir.image
        )
        ObjectScaleNormalization._validate_image(
            rgb.image
        )

        if ir.image.ndim != 2:
            raise ValueError("IR должен быть двумерным")

        if rgb.image.ndim != 3:
            raise ValueError("RGB должен быть трёхканальным")

        if ir.image.shape[:2] != rgb.image.shape[:2]:
            raise ValueError(
                "Размеры RGB и IR должны совпадать"
            )

        result_ir = ir.image.copy()
        result_rgb = rgb.image.copy()

        ir_markup = [
            item.copy() for item in ir.markup
        ]
        rgb_markup = [
            item.copy() for item in rgb.markup
        ]

        def make_result():
            return (
                DataElement(
                    result_ir, ir_markup, ir.is_ir
                ),
                DataElement(
                    result_rgb, rgb_markup, rgb.is_ir
                ),
            )

        if not ir.markup or not rgb.markup:
            return make_result()

        height, width = rgb.image.shape[:2]

        # Сопоставляем объекты по track_id/class_id.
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
                    (rgb_item, ir_lookup[key])
                )

        if not sources:
            return make_result()

        rng = np.random.default_rng(self._seed)

        existing = [
            item.copy()
            for item in rgb_markup + ir_markup
        ]

        next_id = self._new_id(existing)

        inserted = 0

        for index in rng.permutation(len(sources)):
            if inserted >= self.get_param(
                "max_objects", 1
            ):
                break

            rgb_source, ir_source = sources[int(index)]

            prepared = self._prepare_pair(
                ir.image,
                rgb.image,
                ir_source,
                rgb_source,
            )

            if prepared is None:
                continue

            ir_patch, rgb_patch, mask, alpha = prepared

            local_bbox = self._mask_bbox(mask)

            patch_h, patch_w = mask.shape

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

            result_rgb = self._paste(
                result_rgb,
                rgb_patch,
                alpha,
                x,
                y,
            )

            result_ir = self._paste(
                result_ir,
                ir_patch,
                alpha,
                x,
                y,
            )

            new_track_id = f"copy_{next_id}"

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
                    "pair_id": source.get("image_n"),
                })

                target.append(item)

            existing.append(new_bbox)

            next_id += 1
            inserted += 1

        return make_result()

    def describe(self):
        return (
            "Copy-Paste RGB/IR с независимыми bbox, "
            "GrabCut-маской, масштабированием 0.7..1.3, "
            "поворотом ±20°, альфа-смешиванием "
            "4..12 px и IoU < 0.3."
        )
