import json
from pathlib import Path
import numpy as np
import pytest
from algorithms.abstract_algorithm import DataElement
from coco_exporter import CocoExporter


def _element(markup, ir):
    shape = (256, 336) if ir else (256, 336, 3)
    return DataElement(np.zeros(shape, dtype=np.uint8), markup, ir)


def test_real_copy_paste_roundtrip(tmp_path):
    fixture = Path(__file__).with_name('annotations_coco_copy_paste_fixture.json')
    data = json.loads(fixture.read_text(encoding='utf-8'))
    path = tmp_path / 'annotations_coco.json'
    path.write_text(json.dumps(data), encoding='utf-8')
    exporter = CocoExporter(path)
    imported = exporter.import_pair(1)
    assert len(imported['ir']) == len(imported['rgb']) == 2
    for modality in ('ir', 'rgb'):
        anns = [a for a in data['annotations'] if any(i['id'] == a['image_id'] and i['modality'] == modality for i in data['images'])]
        for original, restored in zip(anns, imported[modality]):
            for key, value in zip(('x','y','width','height'), original['bbox']):
                assert abs(restored[key] - value) <= 1e-3
            assert restored['track_id'] == original['track_id']
            assert restored['class_id'] == original['category_id']
            assert restored['iscrowd'] == original['iscrowd']
    assert {a['track_id'] for a in imported['ir']} == {1, 'copy_1'}
    assert {a['track_id'] for a in imported['rgb']} == {1, 'copy_1'}


def test_export_import_export_coordinates(tmp_path):
    fixture = Path(__file__).with_name('annotations_coco_copy_paste_fixture.json')
    original = json.loads(fixture.read_text(encoding='utf-8'))
    first = tmp_path / 'first.json'
    first.write_text(json.dumps(original), encoding='utf-8')
    restored = CocoExporter(first).import_pair(1)
    second = CocoExporter(tmp_path / 'second.json')
    result = second.save_pair(1, _element(restored['ir'], True), _element(restored['rgb'], False), '000001.jpg', '000001.jpg')
    def bboxes(data, modality):
        ids = {i['id'] for i in data['images'] if i['modality'] == modality}
        return sorted([(str(a['track_id']), a['bbox']) for a in data['annotations'] if a['image_id'] in ids])
    for mod in ('ir', 'rgb'):
        old, new = bboxes(original, mod), bboxes(result, mod)
        assert len(old) == len(new)
        for (old_track, old_bbox), (new_track, new_bbox) in zip(old, new):
            assert old_track == new_track
            assert max(abs(a-b) for a,b in zip(old_bbox,new_bbox)) <= 1e-3
