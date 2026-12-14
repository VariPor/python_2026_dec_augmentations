import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
import re

from PIL import Image, ImageTk

from algorithms import GaussianFilter, GaussianNoise, RayleighNoise, ExponentialNoise, MeanFilter, MedianFilter, HistogramEqualizationY, StatisticalColorCorrection, DataElement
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

        self._setup_gui()

        self.algorithms = [GaussianFilter("Фильтр Гаусса"), GaussianNoise("Шум Гаусса"), RayleighNoise("Шум Рэлея"), 
                           ExponentialNoise("Экспоненциальнй шум"), MeanFilter("Усредняющий фильтр"), MedianFilter("Медианный фильтр"), HistogramEqualizationY("Эквализация гистограммы"), StatisticalColorCorrection("Статистическая цветокоррекция")]
        for alg in self.algorithms:
            self.listbox.insert("end", alg.name)

    def _setup_gui(self):
        self.root.title("Аугментация изображений")
        self.root.geometry("520x600")

        self.btn_folder = tk.Button(
            self.root, text="Выбрать папку датасета", command=self.choose_dataset
        )
        self.btn_folder.pack(pady=(15, 5), fill="x", padx=20)

        row = tk.Frame(self.root)
        row.pack(fill="x", padx=20, pady=(10, 5))

        tk.Label(row, text="Номер изображения (с 1):").pack(side="left")
        self.number_var = tk.StringVar()

        tk.Entry(row, textvariable=self.number_var, width=8).pack(side="left", padx=5)
        self.btn_one = tk.Button(
            row, text="Обработать по номеру", command=self.process_by_number
        )
        self.btn_one.pack(side="left", padx=5)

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

        self.status = tk.Label(
            self.root, text="", fg="gray", wraplength=440, justify="left"
        )
        self.status.pack(pady=5, padx=20)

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

    def _process_pair(self, n, show_preview=False):
        n_pairs = min(len(self.ir_files), len(self.visual_files))
        if not (1 <= n <= n_pairs):
            self.status.config(text=f"Номер должен быть от 1 до {n_pairs}", fg="red")
            return

        algorithms = self.get_selected_algorithms()

        ir_path = self.ir_files[n - 1]
        vis_path = self.visual_files[n - 1]

        ir_lines = self._read_seq_lines(os.path.join(self.dataset_path, self.seqn_ir))
        vis_lines = self._read_seq_lines(os.path.join(self.dataset_path, self.seqn_vis))

        # преобразовать разметку, взяв те строки, где номер кадра нужный
        ir_markup = []
        for line in ir_lines:
            if int(line.split()[0]) == n:
                ir_markup.append(Exporter.export(line))
        vis_markup = []
        for line in vis_lines:
            if int(line.split()[0]) == n:
                vis_markup.append(Exporter.export(line))

        try:
            ir_orig = Image.open(ir_path)
            vis_orig = Image.open(vis_path).convert("RGB")

            import numpy as np

            ir_element = DataElement(np.array(ir_orig), ir_markup, is_ir=True)
            vis_element = DataElement(np.array(vis_orig), vis_markup, is_ir=False)
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось открыть изображение:\n{e}")
            return

        try:
            ir_element, vis_element = self._process_image(
                ir_element, vis_element, algorithms
            )
        except Exception as e:
            messagebox.showerror("Ошибка обработки", str(e))
            return

        # Дописываем разметку
        self._append_labels(ir_element, vis_element)
        self._save_pair(n, ir_element, vis_element)
        if show_preview:
            self._show_preview(
                ir_orig,
                ir_element.image,
                vis_orig,
                vis_element.image,
                title=f"Пара #{n}",
                subtitle=f"IR: {os.path.basename(ir_path)}   |   Visual: {os.path.basename(vis_path)}",
            )
        return ir_path, vis_path

    def process_by_number(self):
        if not self._validate_ready():
            return

        try:
            n = int(self.number_var.get().strip())
        except ValueError:
            self.status.config(text="Номер должен быть целым числом", fg="red")
            return

        ir_path, vis_path = self._process_pair(n, True)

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
        element_ir, element_rgb = alg.apply(element_ir, element_rgb)
        return element_ir, element_rgb

    def _show_preview(
        self, ir_orig, ir_proc, vis_orig, vis_proc, title="Предпросмотр", subtitle=""
    ):
        win = tk.Toplevel(self.root)
        win.title(title)
        win.resizable(False, False)

        max_w, max_h = 320, 280

        pairs = [
            ("IR — до", ir_orig),
            ("IR — после", Image.fromarray(ir_proc)),
            ("Visual — до", vis_orig),
            ("Visual — после", Image.fromarray(vis_proc)),
        ]
        photos = []
        frame = tk.Frame(win)
        frame.pack(padx=15, pady=(15, 5))

        for col, (label, img) in enumerate(pairs):
            tk.Label(frame, text=label, font=("TkDefaultFont", 10, "bold")).grid(
                row=0, column=col, padx=6, pady=(0, 4)
            )

            photo = ImageTk.PhotoImage(self._fit_image(img, max_w, max_h))
            photos.append(photo)
            tk.Label(frame, image=photo, relief="solid", bd=1).grid(
                row=1, column=col, padx=6
            )

        win._photos = photos  # чтобы не собрались GC

        if subtitle:
            tk.Label(win, text=subtitle, fg="gray").pack(pady=(0, 10))

    def _fit_image(self, pil_image, max_w, max_h):
        w, h = pil_image.size
        scale = min(max_w / w, max_h / h, 1.0)
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        return pil_image.resize(new_size, Image.LANCZOS)
    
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
