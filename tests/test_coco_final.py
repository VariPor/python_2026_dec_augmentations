import json
import numpy as np
import pytest
from algorithms.abstract_algorithm import DataElement
from coco_exporter import CocoExporter


def element(items, ir):
    return DataElement(np.zeros((256, 336) if ir else (256, 336, 3), dtype=np.uint8), items, ir)


def obj(track, x, y, w=40.0, h=60.0, **extra):
    return {'track_id': track, 'class_id': 1, 'x': x, 'y': y, 'width': w, 'height': h, **extra}


def test_crowd_group_and_preserve_explicit_flag(tmp_path):
    path = tmp_path / 'coco.json'
    ir = [obj(1, 10, 10), obj(2, 12, 12), obj(3, 14, 14), obj(4, 200, 30, iscrowd=1)]
    rgb = [obj(1, 10, 10), obj(2, 12, 12), obj(3, 14, 14)]
    data = CocoExporter(path, strict_categories=True).save_pair(1, element(ir, True), element(rgb, False), '1.jpg', '1.jpg')
    anns = data['annotations']
    assert [a['iscrowd'] for a in anns] == [1, 1, 1, 1, 1, 1, 1]
    assert len({a['id'] for a in anns}) == 7
    assert {a['pair_id'] for a in anns} == {1}


def test_two_overlaps_are_not_crowd(tmp_path):
    a = [obj(1, 10, 10), obj(2, 12, 12)]
    data = CocoExporter(tmp_path / 'a.json').save_pair(1, element(a, True), element(a, False), '1.jpg', '1.jpg')
    assert all(ann['iscrowd'] == 0 for ann in data['annotations'])


def test_roundtrip_preserves_copy_source_id_and_no_duplicates(tmp_path):
    path = tmp_path / 'coco.json'
    exporter = CocoExporter(path, strict_categories=True)
    ir = [obj('copy_1', 29, 73, 69, 167, id=1, is_occlured=False, is_truncated=False)]
    rgb = [obj('copy_1', 29, 73, 69, 167, id=1, is_occlured=False, is_truncated=False)]
    exporter.save_pair(1, element(ir, True), element(rgb, False), '1.jpg', '1.jpg')
    restored = exporter.import_pair(1)
    assert restored['ir'][0]['id'] == restored['rgb'][0]['id'] == 1
    assert restored['ir'][0]['track_id'] == 'copy_1'
    exporter.save_pair(1, element(restored['ir'], True), element(restored['rgb'], False), '1.jpg', '1.jpg')
    data = json.loads(path.read_text(encoding='utf8'))
    assert len(data['images']) == 2 and len(data['annotations']) == 2
    assert data['categories'][0]['name'] == 'person'
    for ann in data['annotations']:
        assert ann['bbox'] == [29.0, 73.0, 69.0, 167.0]


def test_multiple_pairs_and_import_error(tmp_path):
    exporter = CocoExporter(tmp_path / 'coco.json')
    a = [obj(1, 1, 2)]
    exporter.save_pair(1, element(a, True), element(a, False), '1.jpg', '1.jpg')
    exporter.save_pair(2, element(a, True), element(a, False), '2.jpg', '2.jpg')
    data = json.loads(exporter.path.read_text(encoding='utf8'))
    assert len(data['images']) == 4 and len(data['annotations']) == 4
    assert len({a['id'] for a in data['annotations']}) == 4
    with pytest.raises(ValueError, match='обе модальности'):
        exporter.import_pair(99)


def test_reject_out_of_bounds_without_overwriting(tmp_path):
    exporter = CocoExporter(tmp_path / 'coco.json')
    a = [obj(1, 1, 2)]
    exporter.save_pair(1, element(a, True), element(a, False), '1.jpg', '1.jpg')
    original = exporter.path.read_bytes()
    bad = [obj(1, 330, 2)]
    with pytest.raises(ValueError, match='вне изображения'):
        exporter.save_pair(1, element(bad, True), element(a, False), '1.jpg', '1.jpg')
    assert exporter.path.read_bytes() == original
