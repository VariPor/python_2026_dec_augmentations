
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms.abstract_algorithm import DataElement
from algorithms.color_restoration import ColorRestoration


def main():
    target_path = ROOT / "dataset" / "Visual" / "000001.jpg"
    reference_path = ROOT / "dataset" / "Visual" / "000002.jpg"
    ir_path = ROOT / "dataset" / "IR" / "000001.jpg"

    original = np.array(
        Image.open(target_path).convert("RGB")
    )

    reference = np.array(
        Image.open(reference_path).convert("RGB")
    )

    ir_image = np.array(
        Image.open(ir_path).convert("L")
    )

    # Создаём чёрно-белую версию целевого кадра.
    gray = ColorRestoration._to_gray(original)
    gray_rgb = np.repeat(gray[:, :, None], 3, axis=2)

    algorithm = ColorRestoration(
        reference_image=reference,
        neighborhood_size=9,
        smoothing_sigma=1.5,
    )

    ir = DataElement(ir_image, [], True)
    rgb = DataElement(gray_rgb, [], False)

    new_ir, new_rgb = algorithm.apply(ir, rgb)

    np.testing.assert_array_equal(
        new_ir.image, ir_image
    )

    images = [
        ("Original RGB", original),
        ("Input Gray", gray_rgb),
        ("Reference RGB", reference),
        ("Restored RGB", new_rgb.image),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    for ax, (title, image) in zip(axes.flat, images):
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()

    output_dir = ROOT / "examples" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "color_restoration_000001.png"

    plt.savefig(output_path, dpi=160)

    difference = np.mean(
        np.abs(
            original.astype(np.float64)
            - new_rgb.image.astype(np.float64)
        )
    )

    print(f"Mean absolute difference: {difference:.2f}")
    print(f"Result shape: {new_rgb.image.shape}")
    print(f"Result dtype: {new_rgb.image.dtype}")
    print(f"Saved to: {output_path}")

    plt.show()


if __name__ == "__main__":
    main()
