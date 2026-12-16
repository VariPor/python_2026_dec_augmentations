import numpy as np
import pytest
from algorithms.abstract_algorithm import DataElement
from coco_exporter import CocoExporter


def element(class_id, ir):
    image = np.zeros((256, 336) if ir else (256, 336, 3), dtype=np.uint8)
    return DataElement(image, [{"class_id": class_id, "track_id": 1,
                                "x": 1.0, "y": 2.0, "width": 10.0, "height": 20.0}], ir)


def test_person_category(tmp_path):
    result = CocoExporter(tmp_path / "coco.json", strict_categories=True).save_pair(
        1, element(1, True), element(1, False), "1.jpg", "1.jpg")
    assert result["categories"] == [{"id": 1, "name": "person", "supercategory": "object"}]


def test_unknown_class_rejected_in_strict_mode(tmp_path):
    with pytest.raises(ValueError, match="Неизвестный класс"):
        CocoExporter(tmp_path / "coco.json", strict_categories=True).save_pair(
            1, element(99, True), element(99, False), "1.jpg", "1.jpg")


def test_existing_placeholder_updated(tmp_path):
    path = tmp_path / "coco.json"
    exporter = CocoExporter(path, strict_categories=True)
    exporter.save_pair(1, element(1, True), element(1, False), "1.jpg", "1.jpg")
    import json
    data = json.loads(path.read_text(encoding="utf-8"))
    data["categories"][0]["name"] = "class_1"
    path.write_text(json.dumps(data), encoding="utf-8")
    result = exporter.save_pair(1, element(1, True), element(1, False), "1.jpg", "1.jpg")
    assert result["categories"][0]["name"] == "person"
