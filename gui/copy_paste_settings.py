
import tkinter as tk
from tkinter import ttk, messagebox


class CopyPasteSettings(tk.Toplevel):
    """Настройка параметров алгоритма Object Copy-Paste."""

    def __init__(self, master, on_apply, initial=None):
        super().__init__(master)

        self.title("Алгоритм №16 — Object Copy-Paste")
        self.geometry("440x420")
        self.resizable(False, False)

        self.on_apply = on_apply
        initial = initial or {}

        self.scale_var = tk.StringVar(
            value=str(initial.get("scale_factor", 1.0))
        )
        self.angle_var = tk.StringVar(
            value=str(initial.get("angle", 0.0))
        )
        self.feather_var = tk.StringVar(
            value=str(initial.get("feather", 8))
        )
        self.count_var = tk.StringVar(
            value=str(initial.get("max_objects", 1))
        )
        self.mask_var = tk.StringVar(
            value=str(initial.get("mask_mode", "grabcut"))
        )

        frame = ttk.Frame(self, padding=20)
        frame.pack(fill="both", expand=True)

        ttk.Label(
            frame,
            text="Параметры вставки объектов",
            font=("TkDefaultFont", 12, "bold")
        ).pack(anchor="w", pady=(0, 15))

        self._add_field(
            frame, "Масштаб (0.7–1.3)", self.scale_var
        )
        self._add_field(
            frame, "Поворот (−20°…+20°)", self.angle_var
        )
        self._add_field(
            frame, "Сглаживание (4–12 px)", self.feather_var
        )
        self._add_field(
            frame, "Количество объектов (1–3)", self.count_var
        )

        ttk.Label(
            frame, text="Способ выделения объекта:"
        ).pack(anchor="w", pady=(10, 4))

        ttk.Combobox(
            frame,
            textvariable=self.mask_var,
            values=["grabcut", "rectangle"],
            state="readonly"
        ).pack(fill="x")

        ttk.Label(
            frame,
            text=(
                "GrabCut выделяет силуэт объекта.\n"
                "Rectangle вставляет прямоугольный фрагмент."
            ),
            foreground="gray"
        ).pack(anchor="w", pady=12)

        ttk.Button(
            frame,
            text="Применить настройки",
            command=self._apply
        ).pack(fill="x", pady=8)

    @staticmethod
    def _add_field(parent, label, variable):
        ttk.Label(parent, text=label).pack(
            anchor="w", pady=(5, 2)
        )
        ttk.Entry(
            parent, textvariable=variable
        ).pack(fill="x")

    def _apply(self):
        try:
            scale = float(self.scale_var.get())
            angle = float(self.angle_var.get())
            feather = int(self.feather_var.get())
            count = int(self.count_var.get())

            if not 0.7 <= scale <= 1.3:
                raise ValueError(
                    "Масштаб должен быть от 0.7 до 1.3."
                )

            if not -20 <= angle <= 20:
                raise ValueError(
                    "Угол должен быть от -20 до 20."
                )

            if not 4 <= feather <= 12:
                raise ValueError(
                    "Сглаживание должно быть от 4 до 12."
                )

            if not 1 <= count <= 3:
                raise ValueError(
                    "Количество объектов должно быть от 1 до 3."
                )

            settings = {
                "scale_factor": scale,
                "angle": angle,
                "feather": feather,
                "max_objects": count,
                "mask_mode": self.mask_var.get(),
            }

            self.on_apply(settings)
            self.destroy()

        except ValueError as error:
            messagebox.showerror(
                "Некорректные параметры",
                str(error),
                parent=self
            )
