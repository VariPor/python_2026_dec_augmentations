import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
import re
import numpy as np
from PIL import Image, ImageTk, ImageDraw
from gui.scale_normalization_demo import ScaleNormalizationDemo
from gui.copy_paste_settings import CopyPasteSettings
from algorithms import (
    GaussianFilter,
    YIQAugmentation,
    RGBGrayBinary,
    ColorRestoration,
    SobelPrewittUnsharp,
    PatchMixing,
    GeometricTransformations,
    ObjectCopyPaste,
    DataElement,
)
from export import Exporter
import json

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


class ImageApp:
    def __init__(self, root):
        self.root = root

        self.dataset_path = None
        self.ir_files = []
        self.visual_files = []
        self.save_path = None
        self.reference_image = None
        self.reference_path = None
        self.patch_donor_image = None
        self.patch_donor_path = None
        self._setup_gui()

        self.algorithms = [
                    GaussianFilter("Фильтр Гаусса"),

                    YIQAugmentation(
                        name="Аугментация YIQ",
                        k_y=1.1,
                        k_i=1.2,
                        k_q=0.8,
                        saturation_threshold=0.12,
                    ),

                    RGBGrayBinary(
                        name="RGB → Gray",
                        mode="gray",
                    ),

                    RGBGrayBinary(
                        name="RGB → Binary",
                        mode="binary",
                        threshold=128,
                    ),

                    RGBGrayBinary(
                        name="RGB → Contours",
                        mode="contours",
                        threshold=20,
                    ),

                    ColorRestoration(
                        reference_image=np.zeros(
                            (3, 3, 3),
                            dtype=np.uint8,
                        ),
                        name="Восстановление цветности",
                        neighborhood_size=9,
                        smoothing_sigma=1.5,
                    ),

                    SobelPrewittUnsharp(
                    name="Sobel — повышение резкости",
                    mode="sobel",
                    k=0.4,
                    ),

                    SobelPrewittUnsharp(
                        name="Prewitt — повышение резкости",
                        mode="prewitt",
                        k=0.4,
                    ),

                    SobelPrewittUnsharp(
                        name="Unsharp Masking",
                        mode="unsharp",
                        k=0.4,
                        sigma=1.0,
                    ),

                    
                    PatchMixing(
                        donor_image=np.zeros((3, 3, 3), dtype=np.uint8),
                        name="Patch Mixing — Random",
                        mode="random",
                        patch_size=64,
                        alpha=0.8,
                        feather=8,
                        num_patches=20,
                        protect_objects=True,
                    ),
                    PatchMixing(
                        donor_image=np.zeros((3, 3, 3), dtype=np.uint8),
                        name="Patch Mixing — Checkerboard",
                        mode="checkerboard",
                        patch_size=64,
                        alpha=0.8,
                        feather=8,
                        protect_objects=True,
                    ),


                    GeometricTransformations(
                        name="Geometry — Horizontal Flip",
                        mode="horizontal_flip",
                        min_bbox_size=4,
                    ),

                    GeometricTransformations(
                        name="Geometry — Vertical Flip",
                        mode="vertical_flip",
                        min_bbox_size=4,
                    ),

                    GeometricTransformations(
                        name="Geometry — Rotate",
                        mode="rotate",
                        angle=15.0,
                        min_bbox_size=4,
                    ),

                    GeometricTransformations(
                        name="Geometry — Translate",
                        mode="translate",
                        dx=15,
                        dy=10,
                        min_bbox_size=4,
                    ),

                    GeometricTransformations(
                        name="Geometry — Scale",
                        mode="scale",
                        scale_factor=0.9,
                        min_bbox_size=4,
                    ),

                    GeometricTransformations(
                        name="Geometry — Shear",
                        mode="shear",
                        shear_factor=0.15,
                        min_bbox_size=4,
                    ),

                    GeometricTransformations(
                        name="Geometry — Crop",
                        mode="crop",
                        crop_fraction=0.9,
                        min_bbox_size=4,
                    ),
                    ObjectCopyPaste(
                            name="Object Copy-Paste — №16",
                            seed=42,
                            scale_factor=1.0,
                            angle=0.0,
                            feather=8,
                            max_objects=1,
                            max_iou=0.3,
                            max_attempts=100,
                            use_mask=False,
                            mask_mode="grabcut",
                        ),

        ]
        for alg in self.algorithms:
            self.listbox.insert("end", alg.name)

    def _setup_gui(self):
        self.root.title("Аугментация изображений")
        self.root.geometry("520x700")

        self.btn_folder = tk.Button(
            self.root, text="Выбрать папку датасета", command=self.choose_dataset
        )
        self.btn_folder.pack(pady=(15, 5), fill="x", padx=20)
        self.btn_reference = tk.Button(self.root,
                                    text="Выбрать цветной эталон для алгоритма №11",
                                    command=self.choose_reference_image,)
        self.btn_patch_donor = tk.Button(
                                    self.root,
                                    text="Выбрать RGB-донор для алгоритма №13",
                                    command=self.choose_patch_donor,
                                )
        self.btn_patch_donor.pack(pady=5, fill="x", padx=20)

        self.patch_donor_var = tk.StringVar(
                value="Донор не выбран"
            )

        tk.Label(
                self.root,
                textvariable=self.patch_donor_var,
                wraplength=460,
            ).pack(padx=20)
                                    
        self.btn_reference.pack(pady=(5, 5),
                                fill="x",
                                padx=20,)

        self.reference_path_var = tk.StringVar(
            value="Эталон не выбран"
        )
        row = tk.Frame(self.root)
        row.pack(fill="x", padx=20, pady=(10, 5))

        tk.Label(row, text="Номер изображения (с 1):").pack(side="left")
        self.number_var = tk.StringVar()

        tk.Entry(row, textvariable=self.number_var, width=8).pack(side="left", padx=5)
        self.btn_one = tk.Button(
            row, text="Обработать по номеру", command=self.process_by_number
        )
        self.btn_one.pack(side="left", padx=5)
        self.btn_scale_demo = ttk.Button(
                                        self.root,
                                        text="Демонстрация №15 — масштабирование объекта",
                                        command=self.open_scale_normalization_demo,
                                    )
        self.btn_scale_demo.pack(
                                        pady=5,
                                        fill="x",
                                        padx=20,
                                    )
        self.btn_copy_paste_settings = ttk.Button(
                                        self.root,
                                        text="Настройки №16 — Object Copy-Paste",
                                        command=self.open_copy_paste_settings,
                                    )

        self.btn_copy_paste_settings.pack(
            pady=5,
            fill="x",
            padx=20,
        )
        self.btn_all = tk.Button(
            self.root, text="Обработать весь датасет", command=self.process_dataset
        )
        self.btn_all.pack(pady=(10, 5), fill="x", padx=20)
        
        self.progress = ttk.Progressbar(
            self.root, orient="horizontal", mode="determinate", maximum=100
        )
        self.progress.pack(fill="x", padx=20, pady=(0, 5))

        self.btn_save_folder = tk.Button(
            self.root, text="Выбрать папку сохранения", command=self.choose_save_folder
        )
        self.btn_save_folder.pack(pady=(5, 5), fill="x", padx=20)

        tk.Label(self.root, text="Путь сохранения:").pack(
            anchor="w", padx=20, pady=(5, 0)
        )
        self.save_path_var = tk.StringVar(value="(не выбран)")
        tk.Entry(
            self.root,
            textvariable=self.save_path_var,
            state="readonly",
            readonlybackground="#f0f0f0",
        ).pack(fill="x", padx=20, pady=(0, 5))

        tk.Label(self.root, text="Путь к датасету:").pack(
            anchor="w", padx=20, pady=(10, 0)
        )
        self.path_var = tk.StringVar(value="(не выбран)")
        tk.Entry(
            self.root,
            textvariable=self.path_var,
            state="readonly",
            readonlybackground="#f0f0f0",
        ).pack(fill="x", padx=20, pady=(0, 5))

        self.info_var = tk.StringVar(value="")
        tk.Label(self.root, textvariable=self.info_var, fg="gray").pack(
            anchor="w", padx=20
        )

        tk.Label(self.root, text="Алгоритмы (Ctrl/Shift — выбор нескольких):").pack(
            anchor="w", padx=20, pady=(10, 0)
        )
        list_frame = tk.Frame(self.root)
        list_frame.pack(pady=5, padx=20, fill="both", expand=True)

        self.scrollbar = tk.Scrollbar(list_frame, orient="vertical")
        self.scrollbar.pack(side="right", fill="y")

        self.listbox = tk.Listbox(
            list_frame,
            selectmode="extended",
            yscrollcommand=self.scrollbar.set,
            height=6,
            exportselection=False,
        )
        self.listbox.pack(side="left", fill="both", expand=True)
        self.scrollbar.config(command=self.listbox.yview)
        
        self.listbox.bind("<Motion>", self._on_listbox_motion)
        self.listbox.bind("<Leave>", self._hide_tooltip)
        self._tooltip = None

        self.status = tk.Label(
            self.root, text="", fg="gray", wraplength=480, justify="left"
        )
        self.status.pack(pady=5, padx=20)


        self.status.pack(pady=5, padx=20)

    
    
    def open_scale_normalization_demo(self):
        """Демонстрация алгоритма №15 для выбранного кадра."""

        if not self.dataset_path:
            messagebox.showerror(
                "Ошибка",
                "Сначала выберите папку датасета."
            )
            return

        try:
            n = int(self.number_var.get().strip())
        except ValueError:
            messagebox.showerror(
                "Ошибка",
                "Введите корректный номер изображения."
            )
            return

        n_pairs = min(
            len(self.ir_files),
            len(self.visual_files)
        )

        if not 1 <= n <= n_pairs:
            messagebox.showerror(
                "Ошибка",
                f"Номер изображения должен быть от 1 до {n_pairs}."
            )
            return

        try:
            # Загружаем реальную пару изображений.
            with Image.open(self.ir_files[n - 1]) as image:
                ir_image = np.array(image.convert("L"))

            with Image.open(self.visual_files[n - 1]) as image:
                rgb_image = np.array(image.convert("RGB"))

            # Читаем разметку CAMEL.
            ir_lines = self._read_seq_lines(
                os.path.join(self.dataset_path, self.seqn_ir)
            )
            rgb_lines = self._read_seq_lines(
                os.path.join(self.dataset_path, self.seqn_vis)
            )

            ir_markup = [
                Exporter.export(line)
                for line in ir_lines
                if line.strip() and int(line.split()[0]) == n
            ]

            rgb_markup = [
                Exporter.export(line)
                for line in rgb_lines
                if line.strip() and int(line.split()[0]) == n
            ]

            ir_element = DataElement(
                image=ir_image,
                markup=ir_markup,
                is_ir=True
            )

            rgb_element = DataElement(
                image=rgb_image,
                markup=rgb_markup,
                is_ir=False
            )

            ScaleNormalizationDemo(
                self.root,
                ir_element,
                rgb_element
            )

        except Exception as error:
            messagebox.showerror(
                "Ошибка демонстрации №15",
                str(error)
            )

    def open_copy_paste_settings(self):
        """
        Открывает окно настройки алгоритма №16.
        """

        # Находим алгоритм №16 в общем списке.
        algorithm = next(
            (
                alg
                for alg in self.algorithms
                if isinstance(alg, ObjectCopyPaste)
            ),
            None
        )

        if algorithm is None:
            messagebox.showerror(
                "Ошибка",
                "Алгоритм №16 не найден."
            )
            return

        # Получаем текущие параметры алгоритма.
        initial = {
            "scale_factor": algorithm.get_param(
                "scale_factor", 1.0
            ),
            "angle": algorithm.get_param(
                "angle", 0.0
            ),
            "feather": algorithm.get_param(
                "feather", 8
            ),
            "max_objects": algorithm.get_param(
                "max_objects", 1
            ),
            "mask_mode": algorithm.get_param(
                "mask_mode", "grabcut"
            ),
        }

        # Открываем отдельное окно настройки.
        CopyPasteSettings(
            self.root,
            on_apply=self.apply_copy_paste_settings,
            initial=initial
        )

    def apply_copy_paste_settings(self, settings):
        """
        Применяет выбранные пользователем параметры
        к алгоритму №16 Object Copy-Paste.
        """

        for index, algorithm in enumerate(self.algorithms):

            if isinstance(algorithm, ObjectCopyPaste):

                # Создаём новый экземпляр алгоритма
                # с обновлёнными параметрами.
                self.algorithms[index] = ObjectCopyPaste(
                    name=algorithm.name,
                    seed=42,
                    scale_factor=settings["scale_factor"],
                    angle=settings["angle"],
                    feather=settings["feather"],
                    max_objects=settings["max_objects"],
                    max_iou=0.3,
                    max_attempts=100,
                    use_mask=False,
                    mask_mode=settings["mask_mode"],
                )

                # Показываем сообщение в основном GUI.
                self.status.config(
                    text=(
                        "Параметры алгоритма №16 "
                        "успешно обновлены."
                    ),
                    fg="green"
                )

                return

    def _prepare_patch_mixing(self, algorithms):
            for algorithm in algorithms:
                if isinstance(algorithm, PatchMixing):
                    if self.patch_donor_image is None:
                        messagebox.showerror(
                            "Не выбран донор",
                            "Для Patch Mixing сначала "
                            "выберите RGB-изображение-донор.",
                        )
                        return False

                    algorithm.donor_image = (
                        self.patch_donor_image.copy()
                    )

            return True     
    def _prepare_color_restoration(self, algorithms):
                for algorithm in algorithms:
                    if isinstance(algorithm, ColorRestoration):
                        if self.reference_image is None:
                            messagebox.showerror(
                                "Не выбран эталон",
                                "Для восстановления цветности "
                                "сначала выберите эталонное RGB-изображение.",
                            )
                            return False

                        algorithm.reference_image = (
                            self.reference_image.copy()
                        )

                return True

    def choose_dataset(self):
        path = filedialog.askdirectory(title="Выберите папку датасета")
        if not path:
            return

        ir_dir = os.path.join(path, "IR")
        vis_dir = os.path.join(path, "Visual")

        self.seqn_ir = ""
        self.seqn_vis = ""
        for file_name in os.listdir(path):
            pattern = r"Seq\d+-IR\.txt"
            match = re.search(pattern, file_name)
            if match:
                self.seqn_ir = file_name
            pattern = r"Seq\d+-Vis\.txt"
            match = re.search(pattern, file_name)
            if match:
                self.seqn_vis = file_name

        missing = []
        if not os.path.isdir(ir_dir):
            missing.append("IR/")
        if not os.path.isdir(vis_dir):
            missing.append("Visual/")
        if len(self.seqn_ir) == 0:
            missing.append("Seqn-IR.txt")
        if len(self.seqn_vis) == 0:
            missing.append("Seqn-Vis.txt")

        if missing:
            messagebox.showerror(
                "Неверная структура",
                "В папке отсутствуют:\n" + "\n".join("• " + m for m in missing),
            )
            return

        self.dataset_path = path
        self.path_var.set(path)

        self.ir_files = self._list_images(ir_dir)
        self.visual_files = self._list_images(vis_dir)

        self.info_var.set(
            f"IR: {len(self.ir_files)} шт. | Visual: {len(self.visual_files)} шт."
        )

        n_pairs = min(len(self.ir_files), len(self.visual_files))
        if n_pairs == 0:
            messagebox.showwarning("Пусто", "В папках IR/Visual нет изображений")
        else:
            self.status.config(
                text=f"Доступно пар: {n_pairs}. Введите номер от 1 до {n_pairs}.",
                fg="gray",
            )
    def choose_reference_image(self):
        path = filedialog.askopenfilename(
            title="Выберите эталонное RGB-изображение",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png"),
            ],
        )

        if not path:
            return

        try:
            with Image.open(path) as image:
                reference = np.array(image.convert("RGB"))

            self.reference_image = reference
            self.reference_path = path
            self.reference_path_var.set(path)

            self.status.config(
                text="Эталонное изображение загружено",
                fg="green",
            )

        except Exception as e:
            messagebox.showerror(
                "Ошибка",
                f"Не удалось загрузить эталон:\n{e}",
            )

    def choose_save_folder(self):
        path = filedialog.askdirectory(title="Выберите папку для сохранения")
        if not path:
            return
        self.save_path = path
        self.save_path_var.set(path)
        self.status.config(text="Папка сохранения выбрана", fg="gray")

    def _save_pair(self, n, ir_element, vis_element):
        if not self.save_path:
            messagebox.showerror("Ошибка", "Сначала выберите папку сохранения")
            return

        ir_dir = os.path.join(self.save_path, "IR")
        vis_dir = os.path.join(self.save_path, "Visual")
        os.makedirs(ir_dir, exist_ok=True)
        os.makedirs(vis_dir, exist_ok=True)

        ir_name = os.path.basename(self.ir_files[n - 1])
        vis_name = os.path.basename(self.visual_files[n - 1])

        Image.fromarray(ir_element.image).save(os.path.join(ir_dir, ir_name))
        Image.fromarray(vis_element.image).save(os.path.join(vis_dir, vis_name))

    def _list_images(self, folder):
        files = [f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS)]
        files.sort()
        return [os.path.join(folder, f) for f in files]

    def get_selected_algorithms(self):
        return [self.algorithms[i] for i in self.listbox.curselection()]

    def choose_patch_donor(self):
        path = filedialog.askopenfilename(
            title="Выберите RGB-изображение-донор",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png"),
            ],
        )

        if not path:
            return

        try:
            with Image.open(path) as image:
                donor = np.array(image.convert("RGB"))

            self.patch_donor_image = donor
            self.patch_donor_path = path
            self.patch_donor_var.set(
                f"Донор: {path}"
            )

            self.status.config(
                text="Изображение-донор загружено",
                fg="green",
            )

        except Exception as error:
            messagebox.showerror(
                "Ошибка",
                f"Не удалось загрузить донор:\n{error}",
            )

    def _process_pair(self, n, show_preview=False):
        # 1. Проверяем номер пары изображений
        n_pairs = min(len(self.ir_files), len(self.visual_files))

        if not (1 <= n <= n_pairs):
            self.status.config(
                text=f"Номер должен быть от 1 до {n_pairs}",
                fg="red",
            )
            return None

        # 2. Получаем выбранные алгоритмы
        algorithms = self.get_selected_algorithms()

        # 3. Подготавливаем эталон для алгоритма №11
        if not self._prepare_color_restoration(algorithms):
            return None

        # 4. Подготавливаем донор для алгоритма №13
        if not self._prepare_patch_mixing(algorithms):
            return None

        # 5. Получаем пути к изображениям
        ir_path = self.ir_files[n - 1]
        vis_path = self.visual_files[n - 1]

        # 6. Читаем файлы разметки
        try:
            ir_lines = self._read_seq_lines(
                os.path.join(self.dataset_path, self.seqn_ir)
            )

            vis_lines = self._read_seq_lines(
                os.path.join(self.dataset_path, self.seqn_vis)
            )

            # 7. Формируем разметку для текущего кадра
            ir_markup = []

            for line in ir_lines:
                if int(line.split()[0]) == n:
                    ir_markup.append(Exporter.export(line))

            vis_markup = []

            for line in vis_lines:
                if int(line.split()[0]) == n:
                    vis_markup.append(Exporter.export(line))

        except Exception as e:
            messagebox.showerror(
                "Ошибка разметки",
                f"Не удалось прочитать разметку:\n{e}",
            )
            return None

        # 8. Загружаем изображения
        try:
            with Image.open(ir_path) as image:
                ir_orig = image.convert("L")

            with Image.open(vis_path) as image:
                vis_orig = image.convert("RGB")

            ir_element = DataElement(
                image=np.array(ir_orig),
                markup=ir_markup,
                is_ir=True,
            )

            vis_element = DataElement(
                image=np.array(vis_orig),
                markup=vis_markup,
                is_ir=False,
            )

        except Exception as e:
            messagebox.showerror(
                "Ошибка",
                f"Не удалось открыть изображение:\n{e}",
            )
            return None
                # Сохраняем исходную разметку для предпросмотра.
        ir_markup_before = [
            item.copy() for item in ir_element.markup
        ]

        rgb_markup_before = [
            item.copy() for item in vis_element.markup
        ]
        # 9. Применяем выбранные алгоритмы
       
        try:
            ir_element, vis_element = self._process_image(
                ir_element,
                vis_element,
                algorithms,
            )

            # Проверка алгоритма №13
            if any(
                isinstance(a, PatchMixing)
                for a in algorithms
            ):
                before = np.array(vis_orig)
                after = vis_element.image

                changed_pixels = np.count_nonzero(
                    np.any(before != after, axis=2)
                )

                total_pixels = (
                    before.shape[0] * before.shape[1]
                )

                percentage = (
                    100 * changed_pixels / total_pixels
                )

                print(
                    f"Patch Mixing: изменено "
                    f"{changed_pixels} из {total_pixels} "
                    f"пикселей ({percentage:.2f}%)"
                )

        except Exception as e:
            messagebox.showerror(
                "Ошибка обработки",
                str(e),
            )
            return None


        # 10. Сохраняем результаты и разметку
        try:
            self._save_pair(
                n,
                ir_element,
                vis_element,
            )

            self._append_labels(
                ir_element,
                vis_element,
            )

        except Exception as e:
            messagebox.showerror(
                "Ошибка сохранения",
                f"Не удалось сохранить результат:\n{e}",
            )
            return None

        
        # 11. Показываем результат
        if show_preview:
            self._show_preview(
                ir_orig,
                ir_element.image,
                vis_orig,
                vis_element.image,
                title=f"Пара #{n}",
                subtitle=(
                    f"IR: {os.path.basename(ir_path)}"
                    f"   |   "
                    f"Visual: {os.path.basename(vis_path)}"
                ),
                ir_markup_before=ir_markup_before,
                ir_markup_after=ir_element.markup,
                rgb_markup_before=rgb_markup_before,
                rgb_markup_after=vis_element.markup,
            )


        # 12. Возвращаем пути к исходным изображениям
        return ir_path, vis_path


    def process_by_number(self):
        if not self._validate_ready():
            return

        try:
            n = int(self.number_var.get().strip())
        except ValueError:
            self.status.config(text="Номер должен быть целым числом", fg="red")
            return

        result = self._process_pair(n, True)

        if result is None:
            return

        ir_path, vis_path = result

        self.status.config(
            text=f"Пара #{n} обработана ({os.path.basename(ir_path)} / "
            f"{os.path.basename(vis_path)})",
            fg="green",
        )

    def process_dataset(self):
        if not self._validate_ready():
            return

        n_pairs = min(len(self.ir_files), len(self.visual_files))

        processed_count = 0
        errors = []
        
        self.progress["value"] = 0
        self.progress["maximum"] = n_pairs
        self.root.update_idletasks()

        for i in range(n_pairs):
            try:
                self._process_pair(i + 1, i == 0)
            except Exception as e:
                errors.append(f"#{i + 1}: {e}")
                continue

            processed_count += 1
            
            self.progress["value"] = i + 1
            self.status.config(
                text=f"Обработка: {i + 1}/{n_pairs}",
                fg="gray",
            )
            self.root.update_idletasks()

        self.progress["value"] = n_pairs

        if processed_count == 0:
            messagebox.showerror(
                "Ошибка", "Ни одна пара не обработана.\n" + "\n".join(errors[:5])
            )
            return

        self.status.config(
            text=f"Обработано пар: {processed_count}/{n_pairs}",
            fg="green",
        )

        if errors:
            messagebox.showwarning(
                "Некоторые пары не обработаны", "\n".join(errors[:10])
            )

    def _read_seq_lines(self, file_path):
        if not os.path.isfile(file_path):
            return []
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return [line.rstrip("\n") for line in f]

    def _append_labels(self, ir_element, vis_element):
        if not self.save_path:
            return

        out_path = os.path.join(self.save_path, "Seqn-IR.json")
        data = []
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            try:
                with open(out_path, "r", encoding="utf-8-sig") as f:
                    data = json.load(f)
            except json.JSONDecodeError as e:
                print(f"Файл повреждён ({e}), начинаю с пустого списка")
                data = []
        data += ir_element.markup
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        out_path = os.path.join(self.save_path, "Seqn-Visual.json")
        data = []
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            try:
                with open(out_path, "r", encoding="utf-8-sig") as f:
                    data = json.load(f)
            except json.JSONDecodeError as e:
                print(f"Файл повреждён ({e}), начинаю с пустого списка")
                data = []
        data += vis_element.markup
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _process_image(self, data_ir, data_vis, algorithms):
        for alg in algorithms:
            data_ir, data_vis = self._apply_algorithm(alg, data_ir, data_vis)
        return data_ir, data_vis

    def _validate_ready(self):
        if not self.dataset_path:
            self.status.config(text="Сначала выберите папку датасета", fg="red")
            return False
        if not self.ir_files or not self.visual_files:
            self.status.config(text="В папках IR/Visual нет изображений", fg="red")
            return False
        if not self.get_selected_algorithms():
            self.status.config(text="Выберите хотя бы один алгоритм", fg="red")
            return False
        if not self.save_path:
            self.status.config(text="Сначала выберите папку сохранения", fg="red")
            return False
        return True

    def apply_algorithms(self):
        if not self.selected_path:
            self.status.config(
                text="Сначала выберите изображение или датасет", fg="red"
            )
            return

        selected_algorithms = self.get_selected_algorithms()
        if not selected_algorithms:
            self.status.config(text="Выберите хотя бы один алгоритм", fg="red")
            return

        # Определяем картинку для предпросмотра
        if os.path.isdir(self.selected_path):
            image_path = self._first_image_in_folder(self.selected_path)
            if image_path is None:
                self.status.config(text="В папке не найдено изображений", fg="red")
                return
        else:
            image_path = self.selected_path

        # Открываем исходник и применяем алгоритмы по очереди
        try:
            original = Image.open(image_path)
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось открыть изображение:\n{e}")
            return

        processed = original.copy()
        try:
            for alg in selected_algorithms:
                processed = self._apply_algorithm(alg, processed)
        except Exception as e:
            messagebox.showerror("Ошибка обработки", str(e))
            return

        names = ", ".join(a.name for a in selected_algorithms)
        self.status.config(text=f"Применено: {names}", fg="green")

        self._show_preview(
            original,
            processed,
            image_path,
            is_dataset=os.path.isdir(self.selected_path),
        )

    def _first_image_in_folder(self, folder):
        exts = (".png", ".jpg", ".jpeg")
        for name in sorted(os.listdir(folder)):
            if name.lower().endswith(exts):
                return os.path.join(folder, name)
        return None

    def _apply_algorithm(self, alg, element_ir, element_rgb):

        if isinstance(alg, ColorRestoration):
            # Демонстрационный режим:
            # преобразуем RGB в Gray перед восстановлением.
            gray = ColorRestoration._to_gray(
                element_rgb.image
            )

            gray_rgb = np.repeat(
                gray[:, :, np.newaxis],
                3,
                axis=2,
            )

            element_rgb = DataElement(
                image=gray_rgb,
                markup=[
                    item.copy()
                    for item in element_rgb.markup
                ],
                is_ir=False,
            )

        element_ir, element_rgb = alg.apply(
            element_ir,
            element_rgb,
        )

        return element_ir, element_rgb

    
    def _draw_bounding_boxes(self, image, markup):
        """
        Рисует bounding box поверх копии изображения.

        Синий — исходный объект.
        Зелёный — объект, добавленный Copy-Paste.
        """

        if isinstance(image, np.ndarray):
            result = Image.fromarray(image).copy()
        else:
            result = image.copy()

        # Для цветных рамок переводим изображение в RGB.
        result = result.convert("RGB")

        draw = ImageDraw.Draw(result)

        for item in markup:
            try:
                x = float(item["x"])
                y = float(item["y"])
                width = float(item["width"])
                height = float(item["height"])
            except (KeyError, TypeError, ValueError):
                continue

            if width <= 0 or height <= 0:
                continue

            x1 = round(x)
            y1 = round(y)
            x2 = round(x + width)
            y2 = round(y + height)

            # Новые объекты имеют track_id вида copy_1.
            is_copy = str(
                item.get("track_id", "")
            ).startswith("copy_")

            color = (
                "#16a34a" if is_copy else "#2563eb"
            )

            draw.rectangle(
                (x1, y1, x2, y2),
                outline=color,
                width=3,
            )

            label = (
                "COPY" if is_copy else "ORIGINAL"
            )

            label_y = max(0, y1 - 17)

            draw.text(
                (x1 + 2, label_y),
                label,
                fill=color,
            )

        return result

    
    @staticmethod
    def _fit_image(image, max_w, max_h):
        """
        Уменьшает изображение для предпросмотра,
        сохраняя исходные пропорции.
        """

        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        result = image.copy()

        result.thumbnail(
            (max_w, max_h),
            Image.Resampling.LANCZOS
        )

        return result

    def _show_preview(
        self,
        ir_orig,
        ir_proc,
        vis_orig,
        vis_proc,
        title="Предпросмотр",
        subtitle="",
        ir_markup_before=None,
        ir_markup_after=None,
        rgb_markup_before=None,
        rgb_markup_after=None,
    ):
        """
        Показывает RGB/IR до и после обработки.

        При наличии разметки отображает bounding box:
        синий — исходный объект,
        зелёный — объект Copy-Paste.
        """

        win = tk.Toplevel(self.root)
        win.title(title)
        win.resizable(False, False)

        max_w, max_h = 320, 280

        # Создаём изображения для предпросмотра.
        # Оригинальные массивы не изменяются.
        ir_before = self._draw_bounding_boxes(
            ir_orig,
            ir_markup_before or [],
        )

        ir_after = self._draw_bounding_boxes(
            ir_proc,
            ir_markup_after or [],
        )

        rgb_before = self._draw_bounding_boxes(
            vis_orig,
            rgb_markup_before or [],
        )

        rgb_after = self._draw_bounding_boxes(
            vis_proc,
            rgb_markup_after or [],
        )

        pairs = [
            ("IR — до", ir_before),
            ("IR — после", ir_after),
            ("Visual — до", rgb_before),
            ("Visual — после", rgb_after),
        ]

        photos = []

        frame = tk.Frame(win)
        frame.pack(padx=15, pady=(15, 5))

        for col, (label, img) in enumerate(pairs):
            tk.Label(
                frame,
                text=label,
                font=("TkDefaultFont", 10, "bold"),
            ).grid(
                row=0,
                column=col,
                padx=6,
                pady=(0, 4),
            )

            photo = ImageTk.PhotoImage(
                self._fit_image(img, max_w, max_h)
            )

            photos.append(photo)

            tk.Label(
                frame,
                image=photo,
                relief="solid",
                bd=1,
            ).grid(
                row=1,
                column=col,
                padx=6,
            )

        # Сохраняем ссылки на изображения.
        win._photos = photos

        # Легенда цветов.
        legend = tk.Frame(win)
        legend.pack(pady=(5, 5))

        tk.Label(
            legend,
            text="■ Исходный объект",
            fg="#2563eb",
        ).pack(side="left", padx=12)

        tk.Label(
            legend,
            text="■ Добавленный объект",
            fg="#16a34a",
        ).pack(side="left", padx=12)

        if subtitle:
            tk.Label(
                win,
                text=subtitle,
                fg="gray",
            ).pack(pady=(0, 10))

    
    def _on_listbox_motion(self, event):
        index = self.listbox.nearest(event.y)
        bbox = self.listbox.bbox(index)
        if bbox is None:
            self._hide_tooltip()
            return

        x, y, w, h = bbox
        # курсор должен быть реально над элементом списка
        if not (0 <= event.x < self.listbox.winfo_width()
                and y <= event.y <= y + h):
            self._hide_tooltip()
            return

        if index < 0 or index >= len(self.algorithms):
            self._hide_tooltip()
            return

        alg = self.algorithms[index]
        try:
            text = alg.describe()
        except Exception:
            self._hide_tooltip()
            return

        if not text:
            self._hide_tooltip()
            return

        self._show_tooltip(text, event.x_root, event.y_root)

    def _show_tooltip(self, text, x_root, y_root):
        if self._tooltip is not None:
            # обновляем текст, если tooltip уже показан
            try:
                self._tooltip_label.config(text=text)
                self._tooltip.geometry(f"+{x_root + 12}+{y_root + 12}")
                return
            except tk.TclError:
                self._tooltip = None

        self._tooltip = tk.Toplevel(self.root)
        self._tooltip.wm_overrideredirect(True)
        self._tooltip.wm_geometry(f"+{x_root + 12}+{y_root + 12}")
        self._tooltip_label = tk.Label(
            self._tooltip,
            text=text,
            justify="left",
            background="#ffffe0",
            relief="solid",
            borderwidth=1,
            wraplength=300,
        )
        self._tooltip_label.pack()

    def _hide_tooltip(self, event=None):
        if self._tooltip is not None:
            try:
                self._tooltip.destroy()
            except tk.TclError:
                pass
            self._tooltip = None
    