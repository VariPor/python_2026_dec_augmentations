from export import Exporter
import pytest


class TestExporterExport:
    """Тесты для метода Exporter.export"""

    def test_export_valid_line_returns_dict(self):
        """Корректная строка возвращает словарь с ожидаемыми значениями"""
        line = "1 2 3 10.5 20.5 30.0 40.0"
        result = Exporter.export(line)
        assert result == {
            "image_n": 1,
            "track_id": 2,
            "class_id": 3,
            "x": 10.5,
            "y": 20.5,
            "width": 30.0,
            "height": 40.0,
            "is_occlured": None,
            "is_truncated": None,
        }

    def test_export_returns_dict_type(self):
        """Метод всегда возвращает dict"""
        result = Exporter.export("1 2 3 4 5 6 7")
        assert isinstance(result, dict)

    def test_export_all_keys_present(self):
        """В результате присутствуют все 9 ключей"""
        result = Exporter.export("1 2 3 4 5 6 7")
        expected_keys = {
            "image_n", "track_id", "class_id",
            "x", "y", "width", "height",
            "is_occlured", "is_truncated",
        }
        assert set(result.keys()) == expected_keys

    def test_export_types_conversion(self):
        """int-поля приводятся к int, float-поля — к float"""
        result = Exporter.export("5 6 7 1 2 3 4")
        assert isinstance(result["image_n"], int)
        assert isinstance(result["track_id"], int)
        assert isinstance(result["class_id"], int)
        assert isinstance(result["x"], float)
        assert isinstance(result["y"], float)
        assert isinstance(result["width"], float)
        assert isinstance(result["height"], float)

    def test_export_is_occluded_and_truncated_are_none(self):
        """Флаги is_occlured и is_truncated по умолчанию None"""
        result = Exporter.export("1 2 3 4 5 6 7")
        assert result["is_occlured"] is None
        assert result["is_truncated"] is None

    def test_export_too_few_fields(self):
        """Слишком мало полей — возвращается словарь с None и печать ошибки (capsys)"""
        result = Exporter.export("1 2 3 4")
        assert all(v is None for v in result.values())

    def test_export_too_many_fields(self):
        """Слишком много полей — возвращается словарь с None"""
        result = Exporter.export("1 2 3 4 5 6 7 8 9")
        assert all(v is None for v in result.values())

    def test_export_empty_string(self):
        """Пустая строка — возвращается словарь с None"""
        result = Exporter.export("")
        assert all(v is None for v in result.values())

    def test_export_invalid_numeric_value_raises(self):
        """Нечисловые значения в числовых полях вызывают ValueError"""
        with pytest.raises(ValueError):
            Exporter.export("a b c d e f g")

    def test_export_with_extra_whitespace(self):
        """Лишние пробелы корректно обрабатываются split()"""
        result = Exporter.export("  1   2   3   4   5   6   7  ")
        assert result["image_n"] == 1
        assert result["height"] == 7.0