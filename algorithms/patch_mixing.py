
import numpy as np
from PIL import Image

from algorithms.abstract_algorithm import AbstractAlgorithm, DataElement


class PatchMixing(AbstractAlgorithm):
    """
    Смешивание RGB-изображений патчами с alpha-переходом.

    mode:
        random       - случайное размещение;
        checkerboard - шахматное размещение.

    IR не изменяется.
    """

    def __init__(
        self,
        donor_image,
        name="PatchMixing",
        seed=42,
        mode="random",
        patch_size=64,
        alpha=0.8,
        feather=8,
        num_patches=6,
        protect_objects=True,
    ):
        super().__init__(
            name=name,
            seed=seed,
            mode=mode,
            patch_size=patch_size,
            alpha=alpha,
            feather=feather,
            num_patches=num_patches,
            protect_objects=protect_objects,
        )

        self.donor_image = self._validate_image(
            donor_image
        ).copy()

    @staticmethod
    def _validate_image(image):
        if not isinstance(image, np.ndarray):
            raise ValueError("Ожидается numpy-массив")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                "Ожидается RGB-изображение (H, W, 3)"
            )

        if image.size == 0 or image.dtype != np.uint8:
            raise ValueError(
                "Изображение должно быть непустым uint8"
            )

        return image

    def set_params(self, **params):
        allowed = {
            "mode",
            "patch_size",
            "alpha",
            "feather",
            "num_patches",
            "protect_objects",
        }

        for key in params:
            if key not in allowed:
                raise ValueError(
                    f"Неизвестный параметр: {key}"
                )

        updated = self.params
        updated.update(params)

        mode = updated.get("mode", "random")
        size = updated.get("patch_size", 64)
        alpha = updated.get("alpha", 0.8)
        feather = updated.get("feather", 8)
        count = updated.get("num_patches", 6)
        protect = updated.get("protect_objects", True)

        if mode not in ("random", "checkerboard"):
            raise ValueError("Недопустимый режим")

        if (
            not isinstance(size, int)
            or isinstance(size, bool)
            or not 32 <= size <= 96
        ):
            raise ValueError(
                "patch_size должен быть от 32 до 96"
            )

        if (
            not isinstance(alpha, (int, float))
            or isinstance(alpha, bool)
            or not np.isfinite(alpha)
            or not 0 < alpha <= 1
        ):
            raise ValueError(
                "alpha должен быть в диапазоне (0, 1]"
            )

        if (
            not isinstance(feather, int)
            or isinstance(feather, bool)
            or not 1 <= feather <= size // 2
        ):
            raise ValueError(
                "feather должен быть от 1 до patch_size // 2"
            )

        if (
            not isinstance(count, int)
            or isinstance(count, bool)
            or count < 1
        ):
            raise ValueError(
                "num_patches должен быть положительным целым"
            )

        if not isinstance(protect, bool):
            raise ValueError(
                "protect_objects должен быть bool"
            )

        self._params = updated
        return self

    @staticmethod
    def _alpha_mask(height, width, feather, alpha):
        """
        Плавное нарастание alpha от краёв к центру.
        """

        y = np.minimum(
            np.arange(height),
            np.arange(height)[::-1],
        )

        x = np.minimum(
            np.arange(width),
            np.arange(width)[::-1],
        )

        yy, xx = np.meshgrid(y, x, indexing="ij")

        distance = np.minimum(yy, xx)

        mask = np.clip(
            distance / feather,
            0.0,
            1.0,
        )

        return (mask * alpha)[:, :, None]

    @staticmethod
    def _intersects_markup(x, y, size, markup):
        """
        Проверяет пересечение патча с bounding box.

        Разметка ожидается в формате:
        x, y, width, height.
        """

        for item in markup:
            bx = float(item["x"])
            by = float(item["y"])
            bw = float(item["width"])
            bh = float(item["height"])

            if (
                x < bx + bw
                and x + size > bx
                and y < by + bh
                and y + size > by
            ):
                return True

        return False

    def _positions(self, height, width, size):
        mode = self.get_param("mode", "random")

        if mode == "checkerboard":
            positions = []

            for row, y in enumerate(
                range(0, height - size + 1, size)
            ):
                for col, x in enumerate(
                    range(0, width - size + 1, size)
                ):
                    if (row + col) % 2 == 0:
                        positions.append((x, y))

            return positions

        rng = np.random.default_rng(self._seed)

        count = self.get_param("num_patches", 6)

        return [
            (
                int(rng.integers(0, width - size + 1)),
                int(rng.integers(0, height - size + 1)),
            )
            for _ in range(count)
        ]

    def _apply_to_image(self, image, markup=None):
        image = self._validate_image(image)

        if markup is None:
            markup = []

        height, width = image.shape[:2]

        size = self.get_param("patch_size", 64)
        alpha = self.get_param("alpha", 0.8)
        feather = self.get_param("feather", 8)
        protect = self.get_param("protect_objects", True)

        if height < size or width < size:
            raise ValueError(
                "Размер изображения меньше размера патча"
            )

        donor = self.donor_image

        if donor.shape[:2] != image.shape[:2]:
            donor = np.asarray(
                Image.fromarray(donor).resize(
                    (width, height),
                    Image.Resampling.BILINEAR,
                )
            )

        result = image.astype(np.float64).copy()

        mask = self._alpha_mask(
            size,
            size,
            feather,
            alpha,
        )

        for x, y in self._positions(height, width, size):
            if protect and self._intersects_markup(
                x, y, size, markup
            ):
                continue

            original_patch = result[
                y:y + size,
                x:x + size,
            ]

            donor_patch = donor[
                y:y + size,
                x:x + size,
            ].astype(np.float64)

            result[y:y + size, x:x + size] = (
                original_patch * (1.0 - mask)
                + donor_patch * mask
            )

        return np.rint(
            np.clip(result, 0, 255)
        ).astype(np.uint8)

    def apply(
        self,
        ir: DataElement,
        rgb: DataElement,
    ) -> tuple[DataElement, DataElement]:

        processed = self._apply_to_image(
            rgb.image,
            rgb.markup,
        )

        new_ir = DataElement(
            ir.image.copy(),
            [item.copy() for item in ir.markup],
            ir.is_ir,
        )

        new_rgb = DataElement(
            processed,
            [item.copy() for item in rgb.markup],
            rgb.is_ir,
        )

        return new_ir, new_rgb

    def describe(self):
        return (
            "Смешивание RGB-изображений патчами "
            "размером 32–96 пикселей с плавным "
            "alpha-переходом. Режимы: random "
            "и checkerboard."
        )
