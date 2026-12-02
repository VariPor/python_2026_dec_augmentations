import tkinter as tk
from tkinter import filedialog, messagebox
import os

from PIL import Image, ImageTk

from algorithms import GaussianFilter


class ImageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Аугментация изображений")
        self.root.geometry("480x420")
        self.root.resizable(False, False)

        self.selected_path = None

        # --- Кнопка выбора изображения ---
        self.btn_image = tk.Button(
            root, text="Выбрать изображение", command=self.choose_image
        )
        self.btn_image.pack(pady=(15, 5), fill="x", padx=20)

        # --- Кнопка выбора датасета ---
        self.btn_folder = tk.Button(
            root, text="Выбрать датасет", command=self.choose_folder
        )
        self.btn_folder.pack(pady=5, fill="x", padx=20)

        # --- Отображение выбранного пути ---
        tk.Label(root, text="Выбранный путь:").pack(anchor="w", padx=20, pady=(10, 0))
        self.path_var = tk.StringVar(value="(не выбран)")
        self.path_entry = tk.Entry(
            root, textvariable=self.path_var, state="readonly",
            readonlybackground="#f0f0f0",
        )
        self.path_entry.pack(fill="x", padx=20, pady=(0, 5))

        # --- Список алгоритмов ---
        tk.Label(root, text="Алгоритмы (Ctrl/Shift — выбор нескольких):").pack(
            anchor="w", padx=20, pady=(10, 0)
        )
        list_frame = tk.Frame(root)
        list_frame.pack(pady=5, padx=20, fill="both", expand=True)

        self.scrollbar = tk.Scrollbar(list_frame, orient="vertical")
        self.scrollbar.pack(side="right", fill="y")

        self.listbox = tk.Listbox(
            list_frame, selectmode="extended",
            yscrollcommand=self.scrollbar.set, height=7, exportselection=False,
        )
        self.listbox.pack(side="left", fill="both", expand=True)
        self.scrollbar.config(command=self.listbox.yview)

        self.algorithms = [
            GaussianFilter("фильтр гаусса", sigma=500),
        ]
        for alg in self.algorithms:
            self.listbox.insert("end", alg.name)

        # --- Кнопка применения ---
        self.btn_apply = tk.Button(
            root, text="Применить выбранные алгоритмы", command=self.apply_algorithms
        )
        self.btn_apply.pack(pady=(10, 5), fill="x", padx=20)

        # --- Статус ---
        self.status = tk.Label(
            root, text="", fg="gray", wraplength=440, justify="left"
        )
        self.status.pack(pady=5, padx=20)

    # ================== Выбор пути ==================
    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[
                ("Изображения", "*.png *.jpg *.jpeg *.bmp *.gif *.tif *.tiff"),
                ("Все файлы", "*.*"),
            ],
        )
        if path:
            self.selected_path = path
            self.path_var.set(path)
            self.status.config(
                text=f"Изображение: {os.path.basename(path)}", fg="gray"
            )

    def choose_folder(self):
        path = filedialog.askdirectory(title="Выберите датасет")
        if path:
            self.selected_path = path
            self.path_var.set(path)
            self.status.config(text=f"Папка: {path}", fg="gray")

    # ================== Применение ==================
    def get_selected_algorithms(self):
        return [self.algorithms[i] for i in self.listbox.curselection()]

    def apply_algorithms(self):
        if not self.selected_path:
            self.status.config(text="Сначала выберите изображение или датасет", fg="red")
            return

        selected_algorithms = self.get_selected_algorithms()
        if not selected_algorithms:
            self.status.config(text="Выберите хотя бы один алгоритм", fg="red")
            return

        # Определяем картинку для предпросмотра
        if os.path.isdir(self.selected_path):
            image_path = self._first_image_in_folder(self.selected_path)
            if image_path is None:
                self.status.config(
                    text="В папке не найдено изображений", fg="red"
                )
                return
        else:
            image_path = self.selected_path

        # Открываем исходник и применяем алгоритмы по очереди
        try:
            original = Image.open(image_path).convert("RGB")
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
        self.status.config(
            text=f"Применено: {names}", fg="green"
        )

        # Показываем окно до/после
        self._show_preview(original, processed, image_path, is_dataset=os.path.isdir(self.selected_path))

    # ================== Вспомогательные ==================
    def _first_image_in_folder(self, folder):
        exts = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff")
        for name in sorted(os.listdir(folder)):
            if name.lower().endswith(exts):
                return os.path.join(folder, name)
        return None

    def _apply_algorithm(self, alg, image):
        import numpy as np
        arr = np.array(image)                  # RGB
        result = alg.apply(arr)                # если возвращает numpy
        return Image.fromarray(result)

    # ================== Окно предпросмотра ==================
    def _show_preview(self, original, processed, source_path, is_dataset):
        win = tk.Toplevel(self.root)
        title_prefix = "Датасет (первая картинка)" if is_dataset else "Изображение"
        win.title(f"{title_prefix}: {os.path.basename(source_path)}")
        win.resizable(False, False)

        # Ограничиваем размер превью
        max_w, max_h = 380, 380
        orig_img = self._fit_image(original, max_w, max_h)
        proc_img = self._fit_image(processed, max_w, max_h)

        # Сохраняем ссылки, иначе Tkinter соберёт их сборщиком мусора
        win._orig_photo = ImageTk.PhotoImage(orig_img)
        win._proc_photo = ImageTk.PhotoImage(proc_img)

        frame = tk.Frame(win)
        frame.pack(padx=15, pady=15)

        # Левая колонка — до
        tk.Label(frame, text="До", font=("TkDefaultFont", 11, "bold")).grid(
            row=0, column=0, pady=(0, 5)
        )
        tk.Label(frame, image=win._orig_photo, relief="solid", bd=1).grid(
            row=1, column=0, padx=10
        )

        # Правая колонка — после
        tk.Label(frame, text="После", font=("TkDefaultFont", 11, "bold")).grid(
            row=0, column=1, pady=(0, 5)
        )
        tk.Label(frame, image=win._proc_photo, relief="solid", bd=1).grid(
            row=1, column=1, padx=10
        )

        # Информация под картинками
        info = os.path.basename(source_path)
        if is_dataset:
            info += "  (первая картинка в папке)"
        tk.Label(win, text=info, fg="gray").pack(pady=(0, 10))

    def _fit_image(self, pil_image, max_w, max_h):
        """Вписывает изображение в max_w × max_h, сохраняя пропорции."""
        w, h = pil_image.size
        scale = min(max_w / w, max_h / h, 1.0)
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        return pil_image.resize(new_size, Image.LANCZOS)


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageApp(root)
    root.mainloop()