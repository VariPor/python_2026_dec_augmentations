
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from PIL import Image, ImageTk, ImageDraw

from algorithms.object_scale_normalization import (
    ObjectScaleNormalization,
)


class ScaleNormalizationDemo(tk.Toplevel):
    """
    Отдельное окно демонстрации алгоритма №15.

    Показывает исходные RGB/IR объекты
    и результат масштабирования.
    """

    def __init__(self, master, ir, rgb):
        super().__init__(master)

        self.title(
            "Алгоритм №15 — Object Scale Normalization"
        )
        self.geometry("1050x720")

        self.ir = ir
        self.rgb = rgb

        self.scale_var = tk.DoubleVar(value=1.0)

        self.object_pairs = self._match_objects()

        if not self.object_pairs:
            messagebox.showerror(
                "Ошибка",
                "Не найдены соответствующие объекты RGB/IR.",
                parent=self,
            )
            self.destroy()
            return

        self.track_ids = [
            str(rgb_item["track_id"])
            for rgb_item, _ in self.object_pairs
        ]

        self.track_var = tk.StringVar(
            value=self.track_ids[0]
        )

        self._photos = []

        self._create_widgets()
        self._update_preview()

    def _match_objects(self):
        """
        Сопоставляет объекты RGB и IR
        по track_id и class_id.
        """
        ir_lookup = {}

        for item in self.ir.markup:
            key = (
                item.get("track_id"),
                item.get("class_id"),
            )
            ir_lookup.setdefault(key, []).append(item)

        pairs = []

        for rgb_item in self.rgb.markup:
            key = (
                rgb_item.get("track_id"),
                rgb_item.get("class_id"),
            )

            candidates = ir_lookup.get(key, [])

            if candidates:
                pairs.append(
                    (rgb_item, candidates.pop(0))
                )

        return pairs

    def _create_widgets(self):
        controls = ttk.Frame(self, padding=12)
        controls.pack(fill="x")

        ttk.Label(
            controls,
            text="Объект (track_id):",
        ).pack(side="left", padx=5)

        self.object_combo = ttk.Combobox(
            controls,
            textvariable=self.track_var,
            values=self.track_ids,
            state="readonly",
            width=12,
        )
        self.object_combo.pack(
            side="left", padx=5
        )

        self.object_combo.bind(
            "<<ComboboxSelected>>",
            lambda event: self._update_preview(),
        )

        ttk.Label(
            controls,
            text="Коэффициент:",
        ).pack(side="left", padx=(20, 5))

        self.scale_slider = ttk.Scale(
            controls,
            from_=0.7,
            to=1.3,
            variable=self.scale_var,
            orient="horizontal",
            length=220,
            command=lambda value: self._update_preview(),
        )
        self.scale_slider.pack(
            side="left", padx=5
        )

        self.scale_label = ttk.Label(
            controls,
            text="1.00",
            width=6,
        )
        self.scale_label.pack(
            side="left", padx=5
        )

        self.info_label = ttk.Label(
            self,
            text="",
            padding=10,
        )
        self.info_label.pack(fill="x")

        self.preview_frame = ttk.Frame(
            self, padding=10
        )
        self.preview_frame.pack(
            fill="both", expand=True
        )

        self.preview_labels = []

        for row in range(2):
            self.preview_frame.rowconfigure(
                row, weight=1
            )

        for col in range(2):
            self.preview_frame.columnconfigure(
                col, weight=1
            )

        titles = [
            "RGB — исходный объект",
            "IR — исходный объект",
            "RGB — после масштабирования",
            "IR — после масштабирования",
        ]

        for index, title in enumerate(titles):
            frame = ttk.LabelFrame(
                self.preview_frame,
                text=title,
                padding=10,
            )

            frame.grid(
                row=index // 2,
                column=index % 2,
                sticky="nsew",
                padx=5,
                pady=5,
            )

            label = ttk.Label(frame)
            label.pack(
                expand=True,
                fill="both",
            )

            self.preview_labels.append(label)

    @staticmethod
    def _extract(image, bbox):
        """
        Извлекает фрагмент по bbox.
        """
        height, width = image.shape[:2]

        x1 = max(0, int(np.floor(bbox["x"])))
        y1 = max(0, int(np.floor(bbox["y"])))

        x2 = min(
            width,
            int(np.ceil(
                bbox["x"] + bbox["width"]
            )),
        )

        y2 = min(
            height,
            int(np.ceil(
                bbox["y"] + bbox["height"]
            )),
        )

        return image[y1:y2, x1:x2].copy()

    @staticmethod
    def _make_photo(image, max_size=(430, 260)):
        """
        Преобразует numpy-изображение
        в PhotoImage для Tkinter.
        """
        pil_image = Image.fromarray(image)

        pil_image.thumbnail(
            max_size,
            Image.Resampling.LANCZOS,
        )

        return ImageTk.PhotoImage(
            pil_image
        )

    def _update_preview(self):
        scale = float(
            self.scale_var.get()
        )

        self.scale_label.configure(
            text=f"{scale:.2f}"
        )

        selected_index = (
            self.object_combo.current()
        )

        if selected_index < 0:
            selected_index = 0

        rgb_bbox, ir_bbox = (
            self.object_pairs[selected_index]
        )

        try:
            # Исходные фрагменты каждой модальности.
            original_rgb = self._extract(
                self.rgb.image,
                rgb_bbox,
            )

            original_ir = self._extract(
                self.ir.image,
                ir_bbox,
            )

            # Нормализация масштаба RGB.
            normalizer = ObjectScaleNormalization(
                scale_factor=scale
            )

            _, scaled_rgb, rgb_size = normalizer.prepare(
                self.rgb.image,
                self.rgb.image,
                rgb_bbox,
            )

            # Нормализация масштаба IR.
            scaled_ir, _, ir_size = normalizer.prepare(
                self.ir.image,
                np.repeat(
                    self.ir.image[:, :, None],
                    3,
                    axis=2,
                ),
                ir_bbox,
            )

            images = [
                original_rgb,
                original_ir,
                scaled_rgb,
                scaled_ir,
            ]

            self._photos = [
                self._make_photo(image)
                for image in images
            ]

            for label, photo in zip(
                self.preview_labels,
                self._photos,
            ):
                label.configure(
                    image=photo
                )

            self.info_label.configure(
                text=(
                    f"RGB: {original_rgb.shape[1]}×"
                    f"{original_rgb.shape[0]} → "
                    f"{rgb_size['width']}×"
                    f"{rgb_size['height']} px     |     "
                    f"IR: {original_ir.shape[1]}×"
                    f"{original_ir.shape[0]} → "
                    f"{ir_size['width']}×"
                    f"{ir_size['height']} px"
                )
            )

        except Exception as error:
            messagebox.showerror(
                "Ошибка масштабирования",
                str(error),
                parent=self,
            )
