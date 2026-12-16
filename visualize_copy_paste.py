
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from algorithms.abstract_algorithm import DataElement
from algorithms.object_copy_paste import ObjectCopyPaste


# ============================================================
# 1. Настройки формата CAMEL
# ============================================================

DEFAULT_COLUMNS = (
    "image_n,track_id,class_id,x,y,width,height"
)

REQUIRED_COLUMNS = {
    "image_n",
    "track_id",
    "class_id",
    "x",
    "y",
    "width",
    "height",
}


# ============================================================
# 2. Чтение разметки
# ============================================================

def parse_number(value):
    """
    Преобразует строку в число.

    Целые значения сохраняются как int,
    дробные — как float.
    """
    number = float(value)

    if not np.isfinite(number):
        raise ValueError(
            f"Некорректное числовое значение: {value}"
        )

    if number.is_integer():
        return int(number)

    return number


def read_markup(path, frame_number, columns):
    """
    Читает разметку CAMEL для выбранного кадра.

    Поддерживаемые разделители:
    - пробелы;
    - табуляция;
    - запятые;
    - точка с запятой.

    Формат по умолчанию:
    image_n track_id class_id x y width height
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Файл разметки не найден: {path}"
        )

    names = [
        name.strip()
        for name in columns.split(",")
    ]

    missing = REQUIRED_COLUMNS - set(names)

    if missing:
        raise ValueError(
            "В описании столбцов отсутствуют поля: "
            + ", ".join(sorted(missing))
        )

    markup = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as file:

        for line_number, raw_line in enumerate(
            file,
            start=1,
        ):
            line = raw_line.strip()

            if not line or line.startswith("#"):
                continue

            if ";" in line:
                values = next(
                    csv.reader(
                        [line],
                        delimiter=";",
                    )
                )

            elif "," in line:
                values = next(
                    csv.reader(
                        [line],
                        delimiter=",",
                    )
                )

            else:
                values = line.split()

            values = [
                value.strip()
                for value in values
            ]

            if len(values) != len(names):
                raise ValueError(
                    f"\nОшибка разметки: {path.name}\n"
                    f"Строка: {line_number}\n"
                    f"Ожидалось столбцов: {len(names)}\n"
                    f"Получено: {len(values)}\n"
                    f"Содержимое: {line}"
                )

            item = dict(
                zip(names, values)
            )

            try:
                for key in REQUIRED_COLUMNS:
                    item[key] = parse_number(
                        item[key]
                    )

                if int(item["image_n"]) != frame_number:
                    continue

                for key in (
                    "is_occlured",
                    "is_truncated",
                ):
                    if key in item:
                        item[key] = bool(
                            int(float(item[key]))
                        )

                if (
                    item["width"] <= 0
                    or item["height"] <= 0
                ):
                    continue

                markup.append(item)

            except (ValueError, TypeError) as error:
                raise ValueError(
                    f"Ошибка в {path.name}, "
                    f"строка {line_number}: {error}"
                ) from error

    return markup


# ============================================================
# 3. Сопоставление RGB и IR объектов
# ============================================================

def match_objects(rgb_markup, ir_markup):
    """
    Сопоставляет объекты по:
    - track_id;
    - class_id.

    Координаты bbox могут различаться.

    Возвращает два списка одинаковой длины,
    в которых соответствующие объекты
    имеют одинаковые индексы.
    """

    ir_lookup = {}

    for item in ir_markup:
        key = (
            item["track_id"],
            item["class_id"],
        )

        ir_lookup.setdefault(
            key,
            [],
        ).append(item)

    paired_rgb = []
    paired_ir = []

    for rgb_item in rgb_markup:
        key = (
            rgb_item["track_id"],
            rgb_item["class_id"],
        )

        candidates = ir_lookup.get(
            key,
            [],
        )

        if not candidates:
            print(
                "Нет IR-пары для RGB объекта:",
                key,
            )
            continue

        ir_item = candidates.pop(0)

        paired_rgb.append(
            rgb_item.copy()
        )

        paired_ir.append(
            ir_item.copy()
        )

    return paired_rgb, paired_ir


# ============================================================
# 4. Загрузка реальных изображений CAMEL
# ============================================================

def load_camel_pair(args):
    """
    Загружает:
    - RGB-изображение;
    - IR-изображение;
    - разметку RGB;
    - разметку IR.

    Поддерживает разные bbox в двух модальностях.
    """

    frame_name = (
        f"{args.frame:06d}.jpg"
    )

    rgb_path = (
        args.dataset
        / "Visual"
        / frame_name
    )

    ir_path = (
        args.dataset
        / "IR"
        / frame_name
    )

    if not rgb_path.is_file():
        raise FileNotFoundError(
            f"RGB-изображение не найдено: {rgb_path}"
        )

    if not ir_path.is_file():
        raise FileNotFoundError(
            f"IR-изображение не найдено: {ir_path}"
        )

    rgb_image = np.asarray(
        Image.open(
            rgb_path
        ).convert("RGB")
    ).copy()

    ir_image = np.asarray(
        Image.open(
            ir_path
        ).convert("L")
    ).copy()

    if (
        rgb_image.shape[:2]
        != ir_image.shape[:2]
    ):
        raise ValueError(
            "Размеры RGB и IR не совпадают:\n"
            f"RGB: {rgb_image.shape}\n"
            f"IR: {ir_image.shape}"
        )

    rgb_markup = read_markup(
        args.rgb_labels,
        args.frame,
        args.columns,
    )

    ir_markup = read_markup(
        args.ir_labels,
        args.frame,
        args.columns,
    )

    print("\nЗАГРУЗКА CAMEL")
    print("-" * 50)

    print(
        "Номер кадра:",
        args.frame,
    )

    print(
        "RGB:",
        rgb_path,
    )

    print(
        "IR:",
        ir_path,
    )

    print(
        "Объектов RGB:",
        len(rgb_markup),
    )

    print(
        "Объектов IR:",
        len(ir_markup),
    )

    paired_rgb, paired_ir = match_objects(
        rgb_markup,
        ir_markup,
    )

    print(
        "Согласованных объектов:",
        len(paired_rgb),
    )

    if not paired_rgb:
        raise ValueError(
            "Не удалось сопоставить RGB/IR объекты "
            "по track_id и class_id."
        )

    if args.track_id is not None:
        selected = [
            index
            for index, item in enumerate(paired_rgb)
            if str(item["track_id"]) == args.track_id
        ]

        if not selected:
            raise ValueError(
                f"Объект с track_id={args.track_id} "
                "не найден."
            )

        # Оставляем только выбранный источник.
        # Для просмотра отдельного объекта.
        paired_rgb = [
            paired_rgb[selected[0]]
        ]

        paired_ir = [
            paired_ir[selected[0]]
        ]

    print("\nСОПОСТАВЛЕННЫЕ ОБЪЕКТЫ")

    for rgb_item, ir_item in zip(
        paired_rgb,
        paired_ir,
    ):
        print(
            "\ntrack_id:",
            rgb_item["track_id"],
        )

        print(
            "RGB bbox:",
            (
                rgb_item["x"],
                rgb_item["y"],
                rgb_item["width"],
                rgb_item["height"],
            ),
        )

        print(
            "IR bbox:",
            (
                ir_item["x"],
                ir_item["y"],
                ir_item["width"],
                ir_item["height"],
            ),
        )

    ir = DataElement(
        ir_image,
        paired_ir,
        True,
    )

    rgb = DataElement(
        rgb_image,
        paired_rgb,
        False,
    )

    return ir, rgb


# ============================================================
# 5. Генерация синтетических данных
# ============================================================

def create_synthetic_pair():
    """
    Создаёт тестовые RGB/IR изображения
    с тремя объектами.
    """

    height = 300
    width = 450

    rgb_image = np.full(
        (height, width, 3),
        [45, 55, 65],
        dtype=np.uint8,
    )

    ir_image = np.full(
        (height, width),
        35,
        dtype=np.uint8,
    )

    objects = [
        (60, 55, 38, 65),
        (180, 90, 45, 55),
        (310, 50, 35, 75),
    ]

    colors = [
        [230, 120, 60],
        [70, 180, 220],
        [220, 200, 80],
    ]

    markup = []

    for index, (
        (x, y, w, h),
        color,
    ) in enumerate(
        zip(objects, colors),
        start=1,
    ):
        rgb_image[
            y:y + h,
            x:x + w,
        ] = color

        ir_image[
            y:y + h,
            x:x + w,
        ] = 150 + index * 25

        markup.append({
            "image_n": 1,
            "track_id": index,
            "class_id": 1,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
        })

    ir = DataElement(
        ir_image,
        [
            item.copy()
            for item in markup
        ],
        True,
    )

    rgb = DataElement(
        rgb_image,
        [
            item.copy()
            for item in markup
        ],
        False,
    )

    return ir, rgb


# ============================================================
# 6. Отрисовка bounding box
# ============================================================

def draw_boxes(
    ax,
    markup,
    original_count,
):
    """
    Голубой: исходный объект.
    Зелёный: вставленный объект.
    """

    for index, item in enumerate(
        markup
    ):
        is_new = (
            index >= original_count
        )

        color = (
            "lime"
            if is_new
            else "deepskyblue"
        )

        label = (
            "COPY"
            if is_new
            else "ORIGINAL"
        )

        x = float(
            item["x"]
        )

        y = float(
            item["y"]
        )

        width = float(
            item["width"]
        )

        height = float(
            item["height"]
        )

        rectangle = Rectangle(
            (x, y),
            width,
            height,
            linewidth=2,
            edgecolor=color,
            facecolor="none",
        )

        ax.add_patch(
            rectangle
        )

        ax.text(
            x,
            max(0, y - 5),
            (
                f"{label} "
                f"{item.get('track_id', index)}"
            ),
            color=color,
            fontsize=8,
            weight="bold",
            bbox={
                "facecolor": "black",
                "alpha": 0.65,
                "pad": 2,
            },
        )


# ============================================================
# 7. Визуализация RGB/IR
# ============================================================

def visualize_results(
    original_ir,
    original_rgb,
    result_ir,
    result_rgb,
    algorithm,
    output_path,
):
    """
    Показывает четыре изображения:

    1. RGB до обработки.
    2. IR до обработки.
    3. RGB после Copy-Paste.
    4. IR после Copy-Paste.
    """

    original_rgb_count = len(
        original_rgb.markup
    )

    original_ir_count = len(
        original_ir.markup
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 10),
    )

    views = [
        (
            axes[0, 0],
            original_rgb.image,
            original_rgb.markup,
            original_rgb_count,
            "RGB — исходное",
            None,
        ),
        (
            axes[0, 1],
            original_ir.image,
            original_ir.markup,
            original_ir_count,
            "IR — исходное",
            "gray",
        ),
        (
            axes[1, 0],
            result_rgb.image,
            result_rgb.markup,
            original_rgb_count,
            "RGB — после Copy-Paste",
            None,
        ),
        (
            axes[1, 1],
            result_ir.image,
            result_ir.markup,
            original_ir_count,
            "IR — после Copy-Paste",
            "gray",
        ),
    ]

    for (
        ax,
        image,
        markup,
        original_count,
        title,
        cmap,
    ) in views:

        ax.imshow(
            image,
            cmap=cmap,
            vmin=0 if cmap else None,
            vmax=255 if cmap else None,
        )

        draw_boxes(
            ax,
            markup,
            original_count,
        )

        ax.set_title(
            title,
            fontsize=12,
        )

        ax.set_xlim(
            0,
            image.shape[1],
        )

        ax.set_ylim(
            image.shape[0],
            0,
        )

        ax.set_aspect(
            "equal"
        )

        ax.grid(
            False
        )

    inserted_count = (
        len(result_rgb.markup)
        - original_rgb_count
    )

    fig.suptitle(
        "CAMEL — Object Copy-Paste | "
        f"scale={algorithm.get_param('scale_factor', 1.0)} | "
        f"angle={algorithm.get_param('angle', 0)}° | "
        f"inserted={inserted_count}",
        fontsize=14,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    print(
        "\nВизуализация сохранена:",
        output_path,
    )

    plt.show()


# ============================================================
# 8. Карта изменённых пикселей
# ============================================================

def visualize_difference(
    original_ir,
    original_rgb,
    result_ir,
    result_rgb,
    output_path,
):
    """
    Показывает области, изменившиеся
    после Copy-Paste.
    """

    rgb_diff = np.any(
        original_rgb.image
        != result_rgb.image,
        axis=2,
    )

    ir_diff = (
        original_ir.image
        != result_ir.image
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
    )

    axes[0].imshow(
        rgb_diff,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[0].set_title(
        "Изменённые пиксели RGB"
    )

    axes[1].imshow(
        ir_diff,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[1].set_title(
        "Изменённые пиксели IR"
    )

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    print(
        "Карта изменений сохранена:",
        output_path,
    )

    plt.show()


# ============================================================
# 9. Главная функция
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Визуализация Object Copy-Paste "
            "на парных RGB/IR изображениях CAMEL"
        )
    )

    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Использовать синтетические данные",
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("dataset"),
    )

    parser.add_argument(
        "--frame",
        type=int,
        default=1,
        help="Номер кадра CAMEL",
    )

    parser.add_argument(
        "--rgb-labels",
        type=Path,
        default=Path(
            "dataset/Seq1-Vis.txt"
        ),
    )

    parser.add_argument(
        "--ir-labels",
        type=Path,
        default=Path(
            "dataset/Seq1-IR.txt"
        ),
    )

    parser.add_argument(
        "--columns",
        type=str,
        default=DEFAULT_COLUMNS,
    )

    parser.add_argument(
        "--track-id",
        type=str,
        default=None,
        help="ID объекта для копирования",
    )

    parser.add_argument(
        "--scale",
        type=float,
        default=1.2,
    )

    parser.add_argument(
        "--angle",
        type=float,
        default=15,
    )

    parser.add_argument(
        "--feather",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--count",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--mask-mode",
        choices=[
            "grabcut",
            "rectangle",
        ],
        default="grabcut",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/camel_copy_paste.png"
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Загружаем данные
    # --------------------------------------------------------

    if args.synthetic:
        ir, rgb = create_synthetic_pair()
    else:
        ir, rgb = load_camel_pair(
            args
        )

    # --------------------------------------------------------
    # Создаём алгоритм №16
    # --------------------------------------------------------

    algorithm = ObjectCopyPaste(
        seed=args.seed,
        scale_factor=args.scale,
        angle=args.angle,
        feather=args.feather,
        max_objects=args.count,
        max_iou=0.3,
        mask_mode=args.mask_mode,
    )

    # --------------------------------------------------------
    # Выполняем Copy-Paste
    # --------------------------------------------------------

    result_ir, result_rgb = algorithm.apply(
        ir,
        rgb,
    )

    # --------------------------------------------------------
    # Выводим результаты
    # --------------------------------------------------------

    inserted_count = (
        len(result_rgb.markup)
        - len(rgb.markup)
    )

    print("\nРЕЗУЛЬТАТ COPY-PASTE")
    print("-" * 50)

    print(
        "Исходных RGB объектов:",
        len(rgb.markup),
    )

    print(
        "Исходных IR объектов:",
        len(ir.markup),
    )

    print(
        "Добавлено объектов:",
        inserted_count,
    )

    print(
        "Объектов RGB после:",
        len(result_rgb.markup),
    )

    print(
        "Объектов IR после:",
        len(result_ir.markup),
    )

    print("\nНОВЫЕ RGB BOUNDING BOX")

    for item in result_rgb.markup[
        len(rgb.markup):
    ]:
        print(
            item
        )

    print("\nНОВЫЕ IR BOUNDING BOX")

    for item in result_ir.markup[
        len(ir.markup):
    ]:
        print(
            item
        )

    rgb_changed = not np.array_equal(
        rgb.image,
        result_rgb.image,
    )

    ir_changed = not np.array_equal(
        ir.image,
        result_ir.image,
    )

    print(
        "\nRGB изменился:",
        rgb_changed,
    )

    print(
        "IR изменился:",
        ir_changed,
    )

    rgb_pixels = int(
        np.count_nonzero(
            np.any(
                rgb.image != result_rgb.image,
                axis=2,
            )
        )
    )

    ir_pixels = int(
        np.count_nonzero(
            ir.image != result_ir.image
        )
    )

    print(
        "Изменённых RGB пикселей:",
        rgb_pixels,
    )

    print(
        "Изменённых IR пикселей:",
        ir_pixels,
    )

    # --------------------------------------------------------
    # Основная визуализация
    # --------------------------------------------------------

    visualize_results(
        ir,
        rgb,
        result_ir,
        result_rgb,
        algorithm,
        args.output,
    )

    # --------------------------------------------------------
    # Карта изменённых пикселей
    # --------------------------------------------------------

    difference_path = (
        args.output.parent
        / (
            args.output.stem
            + "_difference.png"
        )
    )

    visualize_difference(
        ir,
        rgb,
        result_ir,
        result_rgb,
        difference_path,
    )


if __name__ == "__main__":
    main()
