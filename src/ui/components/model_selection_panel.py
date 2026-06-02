"""Model download and selection panel for ReadySr."""

import threading
from tkinter import messagebox
from typing import Callable, Dict, Optional

import customtkinter as ctk

from core.model_manager import ModelManager


class ModelSelectionPanel(ctk.CTkFrame):
    """Pick an upscaler for the next run; loads into memory when processing starts."""

    def __init__(self, parent, model_manager: ModelManager, accent_color: str = "#08CB00", **kwargs):
        self.accent_color = accent_color
        super().__init__(parent, **kwargs)

        self.model_manager = model_manager
        self.is_model_loading = False
        self.selected_model_key = self.model_manager.get_default_model_key()
        self.loaded_model_key: Optional[str] = None
        self._downloading_keys: set[str] = set()
        self._model_rows: Dict[str, Dict] = {}
        self._prepare_callback: Optional[Callable[[bool], None]] = None

        self.on_model_loaded_callback: Optional[Callable] = None
        self.on_model_selected_callback: Optional[Callable] = None
        self.on_progress_callback: Optional[Callable] = None

        self.create_widgets()
        self.refresh_model_rows()
        self._show_info_for_key(
            self.selected_model_key,
            status="Selected for processing (loads when you click Start Processing).",
        )
        self.after(100, self._bootstrap_selection)

    def create_widgets(self):
        title_label = ctk.CTkLabel(
            self,
            text="Upscaler Models",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=self.accent_color,
        )
        title_label.pack(pady=(10, 5))

        ctk.CTkLabel(
            self,
            text="Select a model first, then choose input files and start processing.",
            font=ctk.CTkFont(size=11),
            text_color="gray60",
            wraplength=260,
        ).pack(padx=10, pady=(0, 8))

        self.models_frame = ctk.CTkScrollableFrame(self, height=240)
        self.models_frame.pack(padx=10, pady=(0, 8), fill="both", expand=True)

        self._build_model_rows()

        self.model_info_text = ctk.CTkTextbox(self, height=72)
        self.model_info_text.pack(padx=10, pady=(0, 10), fill="x")

    def _build_model_rows(self):
        for model_key, model_info in self.model_manager.get_curated_models().items():
            row = ctk.CTkFrame(self.models_frame)
            row.pack(fill="x", padx=4, pady=4)
            row.grid_columnconfigure(0, weight=1)

            name_label = ctk.CTkLabel(
                row,
                text=model_info.get("name", model_key),
                font=ctk.CTkFont(size=13, weight="bold"),
                anchor="w",
                cursor="hand2",
            )
            name_label.grid(row=0, column=0, sticky="w", padx=(8, 4), pady=8)
            name_label.bind(
                "<Button-1>",
                lambda _e, key=model_key: self.select_model(key),
            )

            status_label = ctk.CTkLabel(
                row,
                text="",
                font=ctk.CTkFont(size=11),
                text_color="gray60",
                width=72,
            )
            status_label.grid(row=0, column=1, sticky="w", padx=2)

            action_btn = ctk.CTkButton(
                row,
                text="Select",
                width=88,
                command=lambda key=model_key: self._on_action_clicked(key),
            )
            action_btn.grid(row=0, column=2, sticky="e", padx=8, pady=6)

            self._model_rows[model_key] = {
                "row": row,
                "status_label": status_label,
                "action_btn": action_btn,
            }

    def refresh_model_rows(self):
        default_key = self.model_manager.get_default_model_key()
        for model_key, widgets in self._model_rows.items():
            downloaded = self.model_manager.is_model_downloaded(model_key)
            is_selected = model_key == self.selected_model_key
            is_loaded = model_key == self.loaded_model_key and self.model_manager.is_model_loaded()
            is_downloading = model_key in self._downloading_keys

            if is_downloading:
                status = "Downloading"
            elif is_selected and is_loaded:
                status = "Selected"
            elif is_selected and downloaded:
                status = "Selected"
            elif is_selected:
                status = "Need DL"
            elif downloaded:
                status = "Ready"
            else:
                status = "Missing"

            if model_key == default_key and not downloaded and not is_selected:
                status = "Default"

            widgets["status_label"].configure(text=status)

            if is_downloading:
                widgets["action_btn"].configure(text="...", state="disabled")
            elif not downloaded:
                widgets["action_btn"].configure(
                    text="Download",
                    state="normal",
                    command=lambda key=model_key: self.download_model(key, select_after=True),
                )
            elif is_selected:
                widgets["action_btn"].configure(text="Selected", state="disabled")
            else:
                widgets["action_btn"].configure(
                    text="Select",
                    state="normal",
                    command=lambda key=model_key: self.select_model(key),
                )

            border = 2 if is_selected else 0
            widgets["row"].configure(border_width=border, border_color=self.accent_color)

    def _bootstrap_selection(self):
        """Restore last choice without loading weights into memory."""
        self.refresh_model_rows()

    def select_model(self, model_key: str) -> None:
        """Choose which model to use on the next Start Processing (no GPU load yet)."""
        curated = self.model_manager.get_curated_models()
        if model_key not in curated:
            return

        self.selected_model_key = model_key
        self.refresh_model_rows()

        if self.model_manager.is_model_downloaded(model_key):
            loaded_note = (
                " Already loaded in memory."
                if self.loaded_model_key == model_key and self.model_manager.is_model_loaded()
                else " Will load when you start processing."
            )
            self._show_info_for_key(
                model_key,
                status=f"Selected for processing.{loaded_note}",
            )
        else:
            self._show_info_for_key(
                model_key,
                status="Selected — download it before processing (Download button).",
            )

        if self.on_model_selected_callback:
            self.on_model_selected_callback()

    def _on_action_clicked(self, model_key: str):
        if self.model_manager.is_model_downloaded(model_key):
            self.select_model(model_key)
        else:
            self.download_model(model_key, select_after=True)

    def download_model(self, model_key: str, select_after: bool = False):
        if model_key in self._downloading_keys:
            return

        if self._downloading_keys:
            other = next(iter(self._downloading_keys))
            curated = self.model_manager.get_curated_models()
            other_name = curated.get(other, {}).get("name", other)
            target_name = curated.get(model_key, {}).get("name", model_key)
            messagebox.showinfo(
                "Download in progress",
                f"Wait for {other_name} to finish,\nthen download {target_name}.",
                parent=self.winfo_toplevel(),
            )
            return

        if select_after:
            self.select_model(model_key)

        self._downloading_keys.add(model_key)
        self.refresh_model_rows()
        model_info = self.model_manager.get_curated_models().get(model_key, {})
        self._show_info_for_key(model_key, status="Downloading...")

        def download_thread():
            def progress_callback(progress):
                if self.on_progress_callback:
                    pct = int(progress * 100)
                    msg = f"Downloading {model_info.get('name', model_key)}: {pct}%"
                    self.after(0, lambda m=msg, p=progress: self.on_progress_callback(p, m))

            success = self.model_manager.download_model(model_key, progress_callback)

            if self.on_progress_callback:
                self.after(0, lambda: self.on_progress_callback(0, "Ready to process"))

            def finish():
                self._downloading_keys.discard(model_key)
                self.refresh_model_rows()
                if success:
                    self._show_info_for_key(
                        model_key,
                        status="Download complete. Selected for processing.",
                    )
                    self._continue_prepare()
                else:
                    messagebox.showerror(
                        "Error",
                        f"Failed to download {model_info.get('name', model_key)}.",
                    )
                    self._show_info_for_key(model_key, status="Download failed.")
                    self._finish_prepare(False)

            self.after(0, finish)

        threading.Thread(target=download_thread, daemon=True).start()

    def prepare_for_processing(self, on_ready: Callable[[bool], None]) -> None:
        """Download and load the selected model, then invoke on_ready(success)."""
        self._prepare_callback = on_ready
        self._continue_prepare()

    def _continue_prepare(self) -> None:
        if not self._prepare_callback:
            return

        key = self.selected_model_key
        if not self.model_manager.is_model_downloaded(key):
            if key not in self._downloading_keys:
                self.download_model(key, select_after=True)
            return

        if (
            self.model_manager.is_model_loaded()
            and self.loaded_model_key == key
            and not self.is_model_loading
        ):
            self._finish_prepare(True)
            return

        if not self.is_model_loading:
            self._load_model(key)

    def _load_model(self, model_key: str, show_errors: bool = True):
        self.is_model_loading = True
        self.refresh_model_rows()
        model_path = self.model_manager.get_model_file_path(model_key)
        self._show_info_for_key(model_key, status="Loading into memory...")

        def load_thread():
            success = self.model_manager.load_model(model_path)

            def finish():
                if success:
                    self.loaded_model_key = model_key
                    info = self.model_manager.get_model_info()
                    self._show_info_for_key(
                        model_key,
                        status="Loaded and ready to process",
                        extra=(
                            f"Architecture: {info.get('architecture', 'Unknown')}\n"
                            f"Device: {info.get('device', 'Unknown')}"
                        ),
                    )
                    if self.on_progress_callback:
                        self.on_progress_callback(0, "Model loaded.")
                    if self.on_model_loaded_callback:
                        self.on_model_loaded_callback()
                else:
                    self.loaded_model_key = None
                    self._show_info_for_key(model_key, status="Failed to load.")
                    if show_errors:
                        messagebox.showerror("Error", "Failed to load model")
                self.is_model_loading = False
                self.refresh_model_rows()
                if success:
                    self._continue_prepare()
                else:
                    self._finish_prepare(False)

            self.after(0, finish)

        threading.Thread(target=load_thread, daemon=True).start()

    def _finish_prepare(self, success: bool) -> None:
        if self._prepare_callback:
            cb = self._prepare_callback
            self._prepare_callback = None
            cb(success)

    def _show_info_for_key(self, model_key: str, status: str, extra: str = ""):
        models = self.model_manager.get_curated_models()
        info = models.get(model_key, {})
        lines = [
            f"Selected: {info.get('name', model_key)}",
            f"{info.get('description', '')}",
            f"Scale: {info.get('scale', 'N/A')}x",
            f"Status: {status}",
        ]
        if extra:
            lines.append(extra)
        self.update_model_info_display("\n".join(lines))

    def set_callbacks(self, on_model_loaded=None, on_model_selected=None, on_progress=None):
        self.on_model_loaded_callback = on_model_loaded
        self.on_model_selected_callback = on_model_selected
        self.on_progress_callback = on_progress

    def update_model_info_display(self, text: str):
        self.model_info_text.delete("0.0", "end")
        self.model_info_text.insert("0.0", text)

    def is_loading(self) -> bool:
        return self.is_model_loading or bool(self._downloading_keys)

    @property
    def model_var(self):
        class _ModelVar:
            def __init__(self, panel):
                self._panel = panel

            def get(self):
                return self._panel.selected_model_key

            def set(self, value):
                self._panel.selected_model_key = value

        if not hasattr(self, "_model_var_compat"):
            self._model_var_compat = _ModelVar(self)
        return self._model_var_compat

    def get_active_model_key(self) -> str:
        return self.selected_model_key

    def get_selected_model_key(self) -> str:
        return self.selected_model_key

    def select_model_key(self, model_key: str) -> None:
        """Restore a saved model choice without loading it."""
        curated = self.model_manager.get_curated_models()
        if model_key not in curated:
            model_key = self.model_manager.get_default_model_key()
        self.select_model(model_key)
