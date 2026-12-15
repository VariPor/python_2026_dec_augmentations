
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms.abstract_algorithm import DataElement
from algorithms.rgb_gray_binary import RGBGrayBinary


def main():
    frame = "000001"

    rgb_path = ROOT / "dataset" / "Visual" / f"{frame}.jpg"
    ir_path = ROOT / "dataset" / "IR" / f"{frame}.jpg"

    rgb_image = np.array(
        Image.open(rgb_path).convert("RGB")
    )

    ir_image = np.array(
        Image.open(ir_path).convert("L")
    )

    rgb = DataElement(rgb_image, [], False)
    ir = DataElement(ir_image, [], True)

    variants = [
        ("Original RGB", None),
        ("Gray", {"mode": "gray"}),
        ("Binary (threshold=128)", {
            "mode": "binary",
            "threshold": 128,
        }),
        ("Contours (threshold=20)", {
            "mode": "contours",
            "threshold": 20,
        }),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    for ax, (title, params) in zip(axes.flat, variants):
        if params is None:
            result = rgb_image
        else:
            algorithm = RGBGrayBinary(**params)
            new_ir, new_rgb = algorithm.apply(ir, rgb)
            result = new_rgb.image

            np.testing.assert_array_equal(
                new_ir.image, ir_image
            )

            assert result.shape == rgb_image.shape
            assert result.dtype == np.uint8

            difference = np.mean(
                np.abs(
                    result.astype(np.float64)
                    - rgb_image.astype(np.float64)
                )
            )

            print(f"{title}: mean difference = {difference:.2f}")

        ax.imshow(result)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()

    output_dir = ROOT / "examples" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / f"rgb_gray_binary_comparison_{frame}.png"
    )

    plt.savefig(output_path, dpi=160)
    print(f"\nРезультат сохранён: {output_path}")

    plt.show()


if __name__ == "__main__":
    main()
