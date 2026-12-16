
import numpy as np

from algorithms.abstract_algorithm import DataElement
from algorithms.object_copy_paste import ObjectCopyPaste


# Размеры тестовых изображений
height = 240
width = 320

# Создаём изображения
rgb_image = np.zeros(
    (height, width, 3),
    dtype=np.uint8,
)

ir_image = np.zeros(
    (height, width),
    dtype=np.uint8,
)

# Рисуем исходный объект
rgb_image[60:110, 80:120] = [255, 100, 50]
ir_image[60:110, 80:120] = 220

# Разметка исходного объекта
markup = [{
    "image_n": 1,
    "track_id": 1,
    "class_id": 1,
    "x": 80,
    "y": 60,
    "width": 40,
    "height": 50,
}]

# Создаём DataElement
ir = DataElement(
    ir_image,
    [item.copy() for item in markup],
    True,
)

rgb = DataElement(
    rgb_image,
    [item.copy() for item in markup],
    False,
)

# Создаём алгоритм №16
algorithm = ObjectCopyPaste(
    seed=42,
    scale_factor=1.2,
    angle=15,
    feather=8,
    max_objects=1,
    max_iou=0.3,
)

# Выполняем Copy-Paste
new_ir, new_rgb = algorithm.apply(ir, rgb)

# Выводим результаты
print("Исходных объектов:", len(rgb.markup))
print("Объектов после Copy-Paste:", len(new_rgb.markup))

print("Размер RGB:", new_rgb.image.shape)
print("Размер IR:", new_ir.image.shape)

print("Новая разметка:")

for item in new_rgb.markup:
    print(item)

print(
    "Изменились ли RGB-пиксели:",
    not np.array_equal(rgb.image, new_rgb.image),
)

print(
    "Изменились ли IR-пиксели:",
    not np.array_equal(ir.image, new_ir.image),
)
