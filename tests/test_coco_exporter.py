import json
from pathlib import Path
import numpy as np
import pytest
from coco_exporter import CocoExporter
from algorithms.abstract_algorithm import DataElement


def element(ir=False, x=10.125):
    image = np.zeros((80, 120), dtype=np.uint8) if ir else np.zeros((80, 120, 3), dtype=np.uint8)
    return DataElement(image, [{"image_n": 1, "track_id": "copy_1", "class_id": 1,
                                "x": x, "y": 20.25, "width": 30.5, "height": 40.125,
                                "is_occlured": False, "is_truncated": False,
                                "iscrowd": 0, "id": 12}], ir)


def test_coco_structure_and_roundtrip(tmp_path):
    ex = CocoExporter(tmp_path / "annotations_coco.json", {1: "pedestrian"})
    data = ex.save_pair(1, element(True), element(False), "0001.png", "0001.jpg")
    assert len(data["images"]) == 2
    assert len(data["annotations"]) == 2
    assert data["categories"][0]["name"] == "pedestrian"
    assert {i["modality"] for i in data["images"]} == {"rgb", "ir"}
    assert len({a["id"] for a in data["annotations"]}) == 2
    assert {a["pair_id"] for a in data["annotations"]} == {1}
    result = ex.import_pair(1)
    for mod in ("ir", "rgb"):
        assert result[mod][0]["x"] == pytest.approx(10.125, abs=1e-3)
        assert result[mod][0]["width"] == pytest.approx(30.5, abs=1e-3)


def test_repeat_replaces_instead_of_duplicating(tmp_path):
    ex = CocoExporter(tmp_path / "coco.json")
    ex.save_pair(1, element(True), element(False), "1.png", "1.png")
    data = ex.save_pair(1, element(True, x=12), element(False, x=12), "1.png", "1.png")
    assert len(data["images"]) == 2
    assert len(data["annotations"]) == 2
    assert all(a["bbox"][0] == 12 for a in data["annotations"])


def test_multiple_pairs_and_unique_ids(tmp_path):
    ex = CocoExporter(tmp_path / "coco.json")
    ex.save_pair(1, element(True), element(False), "1.png", "1.png")
    data = ex.save_pair(2, element(True), element(False), "2.png", "2.png")
    assert len(data["images"]) == 4
    assert len(data["annotations"]) == 4
    assert len({i["id"] for i in data["images"]}) == 4
    assert len({a["id"] for a in data["annotations"]}) == 4


def test_invalid_bbox_does_not_overwrite(tmp_path):
    ex = CocoExporter(tmp_path / "coco.json")
    ex.save_pair(1, element(True), element(False), "1.png", "1.png")
    previous = ex.path.read_bytes()
    with pytest.raises(ValueError, match="bbox"):
        ex.save_pair(1, element(True, x=119), element(False), "1.png", "1.png")
    assert ex.path.read_bytes() == previous


def test_refuses_legacy_json_list(tmp_path):
    path = tmp_path / "coco.json"
    path.write_text('[]', encoding='utf-8')
    with pytest.raises(ValueError, match="COCO"):
        CocoExporter(path).save_pair(1, element(True), element(False), "1.png", "1.png")
