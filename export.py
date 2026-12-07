class Exporter:
    def __init__(self):
        pass

    @staticmethod
    def export(line: str) -> dict:
        """Исходный формат аннотации: строка, через пробел
        * номер кадра
        * ID трека
        * класс
        * верхний левый угол x
        * верхний левый угол y
        * ширина
        * высота

        Преобразованная аннотация: словарь
        * номер кадра - image_n
        * ID трека - track_id
        * класс - class_id
        * верхний левый угол x - x
        * верхний левый угол y - y
        * ширина - width
        * высота - height
        * признак occluded - is_occlured
        * признак truncated - is_truncated"""
        fields = line.split()
        fields_dict = {
            "image_n": None,
            "track_id": None,
            "class_id": None,
            "x": None,
            "y": None,
            "width": None,
            "height": None,
            "is_occlured": None,
            "is_truncated": None,
        }
        if len(fields) != len(fields_dict) - 2:
            print("Неверное количество элементов в строке:", line)
            return fields_dict
        fields_dict["image_n"] = int(fields[0])
        fields_dict["track_id"] = int(fields[1])
        fields_dict["class_id"] = int(fields[2])
        fields_dict["x"] = float(fields[3])
        fields_dict["y"] = float(fields[4])
        fields_dict["width"] = float(fields[5])
        fields_dict["height"] = float(fields[6])
        return fields_dict
        
