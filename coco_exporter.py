"""Экспорт пар RGB/IR в единый COCO JSON (расширение pair_id/modality)."""

import json
import math
import os
import tempfile
from pathlib import Path


from camel_categories import CAMEL_CATEGORIES


class CocoExporter:
    """Один COCO-файл на набор данных; повторная обработка заменяет кадр."""

    def __init__(self, path, category_names=None, strict_categories=False, crowd_iou_threshold=0.5, crowd_min_objects=3):
        self.path = Path(path)
        self.category_names = dict(CAMEL_CATEGORIES if category_names is None else category_names)
        self.strict_categories = strict_categories
        if not (0 < crowd_iou_threshold <= 1) or crowd_min_objects < 2:
            raise ValueError("Некорректные параметры определения iscrowd")
        self.crowd_iou_threshold = float(crowd_iou_threshold)
        self.crowd_min_objects = int(crowd_min_objects)

    @staticmethod
    def _valid_bbox(item, width, height):
        values = [item.get(k) for k in ("x", "y", "width", "height")]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError(f"Некорректные координаты bbox: {item}")
        x, y, w, h = map(float, values)
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width + 1e-6 or y + h > height + 1e-6:
            raise ValueError(f"bbox вне изображения {width}x{height}: {[x, y, w, h]}")
        return [x, y, w, h]

    @staticmethod
    def _iou(a, b):
        left = max(a[0], b[0]); top = max(a[1], b[1])
        right = min(a[0] + a[2], b[0] + b[2])
        bottom = min(a[1] + a[3], b[1] + b[3])
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        union = a[2] * a[3] + b[2] * b[3] - intersection
        return intersection / union if union > 0 else 0.0

    def _mark_crowds(self, annotations):
        """Помечаем группы из >= N объектов одного класса, связанных сильным IoU.

        Уже установленный вручную iscrowd=1 никогда не сбрасываем.
        Это правило проекта, а не обязательный алгоритм стандарта COCO.
        """
        n = len(annotations)
        neighbors = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if (annotations[i]["category_id"] == annotations[j]["category_id"]
                    and self._iou(annotations[i]["bbox"], annotations[j]["bbox"]) >= self.crowd_iou_threshold):
                    neighbors[i].append(j)
                    neighbors[j].append(i)
        visited = set()
        for i in range(n):
            if i in visited:
                continue
            component, stack = [], [i]
            visited.add(i)
            while stack:
                current = stack.pop()
                component.append(current)
                for j in neighbors[current]:
                    if j not in visited:
                        visited.add(j)
                        stack.append(j)
            if len(component) >= self.crowd_min_objects:
                for j in component:
                    annotations[j]["iscrowd"] = 1

    @staticmethod
    def _read(path):
        if not path.exists():
            return {"info": {"description": "CAMEL RGB/IR augmentations"}, "images": [], "annotations": [], "categories": []}
        with path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not all(isinstance(data.get(k), list) for k in ("images", "annotations", "categories")):
            raise ValueError("Файл существует, но не является COCO JSON; он не будет перезаписан")
        return data

    def save_pair(self, pair_id, ir_element, rgb_element, ir_filename, rgb_filename):
        """Сохраняет обе модальности и их bbox; id назначаются заново детерминированно."""
        if isinstance(pair_id, bool) or not isinstance(pair_id, int) or pair_id < 1:
            raise ValueError("pair_id должен быть положительным целым числом")
        data = self._read(self.path)
        # Заменяем только эту пару, не добавляя её повторно.
        removed_ids = {img["id"] for img in data["images"] if img.get("pair_id") == pair_id}
        data["images"] = [img for img in data["images"] if img.get("pair_id") != pair_id]
        data["annotations"] = [a for a in data["annotations"] if a.get("image_id") not in removed_ids]
        existing_pairs = {img["pair_id"] for img in data["images"] if "pair_id" in img}
        if pair_id in existing_pairs:
            raise ValueError("Некорректные pair_id в существующем файле")
        # Не допускаем совпадения ID с уже сохранёнными изображениями.
        next_image_id = max((img["id"] for img in data["images"]), default=0) + 1
        next_annotation_id = max((a["id"] for a in data["annotations"]), default=0) + 1
        known_categories = {int(c["id"]): c for c in data["categories"]}
        if self.strict_categories:
            unknown_existing = set(known_categories) - set(self.category_names)
            if unknown_existing:
                raise ValueError(f"Неизвестные классы CAMEL в COCO: {sorted(unknown_existing)}")
        for modality, element, filename in (
            ("ir", ir_element, ir_filename),
            ("rgb", rgb_element, rgb_filename),
        ):
            height, width = element.image.shape[:2]
            image_id = next_image_id
            next_image_id += 1
            data["images"].append({
                "id": image_id,
                "file_name": f"{'IR' if modality == 'ir' else 'Visual'}/{Path(filename).name}",
                "width": int(width), "height": int(height),
                "pair_id": pair_id, "modality": modality,
            })
            modality_annotations = []
            for item in element.markup:
                bbox = self._valid_bbox(item, width, height)
                category_id = item.get("class_id")
                if isinstance(category_id, bool) or not isinstance(category_id, int):
                    raise ValueError(f"Некорректный class_id: {category_id}")
                if self.strict_categories and category_id not in self.category_names:
                    raise ValueError(f"Неизвестный класс CAMEL: {category_id}")
                if category_id not in known_categories:
                    known_categories[category_id] = {
                        "id": category_id,
                        "name": self.category_names.get(category_id, f"class_{category_id}"),
                        "supercategory": "object",
                    }
                iscrowd = item.get("iscrowd", 0)
                if iscrowd not in (0, 1):
                    raise ValueError("iscrowd должен быть 0 или 1")
                annotation = {
                    "id": next_annotation_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "iscrowd": int(iscrowd),
                    "pair_id": pair_id,
                    "track_id": item.get("track_id"),
                    "occluded": item.get("is_occlured", item.get("is_occluded")),
                    "truncated": item.get("is_truncated"),
                }
                # Сохраняем ID объекта из Copy-Paste как дополнительное поле.
                if item.get("id") is not None:
                    annotation["source_object_id"] = item["id"]
                modality_annotations.append(annotation)
                next_annotation_id += 1
            self._mark_crowds(modality_annotations)
            data["annotations"].extend(modality_annotations)
        # Обновляем устаревшие имена (например, class_1 -> person).
        for category_id, name in self.category_names.items():
            if category_id in known_categories:
                known_categories[category_id]["name"] = name
        data["categories"] = sorted(known_categories.values(), key=lambda c: c["id"])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Атомарная замена: не оставляем полузаписанный JSON при ошибке.
        fd, tmp = tempfile.mkstemp(prefix=".coco_", suffix=".json", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return data

    def import_pair(self, pair_id):
        """Обратный импорт аннотаций в исходный словарный формат, отдельно для IR и RGB."""
        data = self._read(self.path)
        output = {"ir": [], "rgb": []}
        modalities_seen = set()
        for img in data["images"]:
            if img.get("pair_id") != pair_id:
                continue
            modality = img.get("modality")
            if modality not in output:
                raise ValueError(f"Неизвестная модальность: {modality}")
            if modality in modalities_seen:
                raise ValueError(f"Дублирование модальности {modality} для pair_id={pair_id}")
            modalities_seen.add(modality)
            for ann in data["annotations"]:
                if ann.get("image_id") != img["id"]:
                    continue
                x, y, w, h = self._valid_bbox(dict(zip(("x", "y", "width", "height"), ann["bbox"])), img["width"], img["height"])
                restored = {
                    "image_n": pair_id,
                    "track_id": ann.get("track_id"),
                    "class_id": ann["category_id"],
                    "x": x, "y": y, "width": w, "height": h,
                    "is_occlured": ann.get("occluded"),
                    "is_truncated": ann.get("truncated"),
                    "iscrowd": ann.get("iscrowd", 0),
                    "pair_id": pair_id,
                }
                if "source_object_id" in ann:
                    restored["id"] = ann["source_object_id"]
                output[modality].append(restored)
        if modalities_seen != {"ir", "rgb"}:
            raise ValueError(f"Для pair_id={pair_id} необходимы обе модальности IR и RGB")
        return output
