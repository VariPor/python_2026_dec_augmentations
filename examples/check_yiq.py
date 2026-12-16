
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from algorithms.abstract_algorithm import DataElement
from algorithms.yiq_augmentation import YIQAugmentation


# Номер кадра для проверки
FRAME = "000001"

RGB_PATH = ROOT / "dataset" / "Visual" / f"{FRAME}.jpg"
IR_PATH = ROOT / "dataset" / "IR" / f"{FRAME}.jpg"

OUTPUT_DIR = ROOT / "examples" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    # 1. Загружаем реальную пару RGB + IR
    rgb_image = np.array(Image.open(RGB_PATH).convert("RGB"))
    ir_image = np.array(Image.open(IR_PATH).convert("L"))

    print("RGB:", rgb_image.shape, rgb_image.dtype)
    print("IR:", ir_image.shape, ir_image.dtype)

    rgb = DataElement(
        image=rgb_image,
        markup=[],
        is_ir=False,
    )

    ir = DataElement(
        image=ir_image,
        markup=[],
        is_ir=True,
    )

    # 2. Проверяем различные коэффициенты
    variants = [
        ("Original", None),
        ("Y = 0.7", {"k_y": 0.7}),
        ("Y = 1.3", {"k_y": 1.3}),
        ("I = 0.5", {"k_i": 0.5}),
        ("I = 1.5", {"k_i": 1.5}),
        ("Q = 0.5", {"k_q": 0.5}),
        ("Q = 1.5", {"k_q": 1.5}),
        (
            "Combined",
            {"k_y": 1.1, "k_i": 1.2, "k_q": 0.8},
        ),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(16, 9))

    for ax, (title, params) in zip(axes.flat, variants):

        if params is None:
            result = rgb_image
        else:
            algorithm = YIQAugmentation(**params)
            new_ir, new_rgb = algorithm.apply(ir, rgb)
            result = new_rgb.image

            # Проверка сохранения IR
            assert np.array_equal(new_ir.image, ir_image)

            # Проверка размера RGB
            assert result.shape == rgb_image.shape

        difference = np.mean(
            np.abs(
                result.astype(np.float32)
                - rgb_image.astype(np.float32)
            )
        )

        ax.imshow(result)
        ax.set_title(title)
        ax.set_xlabel(f"Mean difference: {difference:.2f}")
        ax.set_xticks([])
        ax.set_yticks([])

        print(f"{title}: mean difference = {difference:.2f}")

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"yiq_comparison_{FRAME}.png"
    plt.savefig(output_path, dpi=150)
    plt.show()

    print(f"\nРезультат сохранён: {output_path}")


if __name__ == "__main__":
    main()
