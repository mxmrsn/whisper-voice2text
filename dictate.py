import sys
import os
import json
import logging
import threading
import traceback
from logging.handlers import RotatingFileHandler

import numpy as np
import sounddevice as sd
import keyboard
import pyautogui
from faster_whisper import WhisperModel
import tkinter as tk
from tkinter import ttk

from vocabulary import VocabularyManager

APP_NAME = "whisper-dictation"


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def get_resource_path(relative_path):
    """Get absolute path to a bundled resource (works in dev and in PyInstaller)."""
    try:
        # PyInstaller creates a temp folder and stores its path in _MEIPASS
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


def get_app_data_dir():
    """Return a writable per-user directory for config and logs.

    A packaged EXE may live in a read-only location (e.g. Program Files), so
    runtime state must never be written next to the executable.
    """
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    path = os.path.join(base, APP_NAME)
    os.makedirs(path, exist_ok=True)
    return path


APP_DATA_DIR = get_app_data_dir()


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def setup_logging():
    """Configure logging to a rotating file (and console when one exists).

    The packaged app runs under pythonw/--noconsole, so stdout goes nowhere.
    A log file is the only way to diagnose field issues.
    """
    logger = logging.getLogger("whisper")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    log_path = os.path.join(APP_DATA_DIR, "whisper.log")
    file_handler = RotatingFileHandler(
        log_path, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    # Console output is useful in dev; harmless (and silently dropped) in the EXE.
    if sys.stdout is not None:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(fmt)
        logger.addHandler(stream_handler)

    return logger


log = setup_logging()


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
DEFAULT_CONFIG = {
    "model_size": "large-v3",   # tiny | base | small | medium | large-v3
    "device": "auto",           # auto | cuda | cpu
    "compute_type": "auto",     # auto | float16 | int8 | int8_float16 | float32
    "hotkey": "ctrl+alt",       # any combination accepted by the `keyboard` library
    "beam_size": 5,
    "language": None,           # None = auto-detect, or e.g. "en"
}

CONFIG_PATH = os.path.join(APP_DATA_DIR, "config.json")


def load_config():
    """Load config, creating it with defaults on first run and back-filling
    any keys missing from an older config file."""
    config = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        try:
            # utf-8-sig tolerates a BOM, which Windows editors (e.g. Notepad)
            # add by default; plain utf-8 would reject it and reset the config.
            with open(CONFIG_PATH, "r", encoding="utf-8-sig") as f:
                user_config = json.load(f)
            config.update({k: v for k, v in user_config.items() if k in DEFAULT_CONFIG})
            log.info("Loaded config from %s", CONFIG_PATH)
        except (json.JSONDecodeError, OSError) as e:
            log.warning("Could not read config (%s); using defaults.", e)

    # Persist a complete, current config so users have something to edit.
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
    except OSError as e:
        log.warning("Could not write config to %s: %s", CONFIG_PATH, e)

    return config


CONFIG = load_config()


# --------------------------------------------------------------------------- #
# Platform setup (Windows / NVIDIA specific, no-ops elsewhere)
# --------------------------------------------------------------------------- #
def setup_cuda_paths():
    """Add bundled cuDNN/cuBLAS DLL directories to the search path on Windows."""
    if sys.platform != "win32":
        return

    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        # Bundled EXE: DLLs live inside the PyInstaller temp dir.
        search_paths = [
            sys._MEIPASS,
            os.path.join(sys._MEIPASS, "nvidia", "cudnn", "bin"),
            os.path.join(sys._MEIPASS, "nvidia", "cublas", "bin"),
            get_resource_path("nvidia"),
        ]
    else:
        # Development mode (venv): DLLs live in the nvidia site-packages.
        venv_base = os.path.dirname(os.path.dirname(sys.executable))
        site_packages = os.path.join(venv_base, "Lib", "site-packages")
        nvidia_base = os.path.join(site_packages, "nvidia")
        search_paths = []
        if os.path.exists(nvidia_base):
            for lib in ("cudnn", "cublas"):
                bin_path = os.path.join(nvidia_base, lib, "bin")
                if os.path.exists(bin_path):
                    search_paths.append(bin_path)

    for bin_path in search_paths:
        if os.path.exists(bin_path):
            log.info("Adding %s to DLL search path", bin_path)
            os.environ["PATH"] = bin_path + os.pathsep + os.environ["PATH"]
            try:
                os.add_dll_directory(bin_path)
            except OSError as e:
                log.warning("Could not add DLL directory %s: %s", bin_path, e)


def setup_taskbar_icon():
    """Give the app its own taskbar identity on Windows."""
    if sys.platform == "win32":
        try:
            import ctypes

            myappid = "smoosewellington.whisper.v1"
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)
        except Exception as e:  # pragma: no cover - cosmetic only
            log.warning("Could not set taskbar app id: %s", e)


def resolve_device(config):
    """Resolve config 'device'/'compute_type' (which may be 'auto') into a
    concrete pair, detecting CUDA without instantiating a model."""
    device = config["device"]
    compute_type = config["compute_type"]

    if device == "auto":
        device = "cpu"
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                device = "cuda"
        except Exception as e:
            log.info("CUDA detection failed, defaulting to CPU: %s", e)

    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"

    log.info("Resolved device=%s compute_type=%s", device, compute_type)
    return device, compute_type


setup_cuda_paths()
setup_taskbar_icon()


# --------------------------------------------------------------------------- #
# Audio constants
# --------------------------------------------------------------------------- #
SAMPLE_RATE = 16000  # Whisper expects 16 kHz mono


# --------------------------------------------------------------------------- #
# Design system (Catppuccin-inspired)
# --------------------------------------------------------------------------- #
def get_ui_font_family():
    """Pick a sensible default UI font for the current platform."""
    if sys.platform == "win32":
        return "Segoe UI"
    if sys.platform == "darwin":
        return "SF Pro Text"
    return "DejaVu Sans"


BG_COLOR = "#1e1e2e"
SURFACE_COLOR = "#313244"
TEXT_COLOR = "#cdd6f4"
ACCENT_COLOR = "#89b4fa"
RECORD_COLOR = "#f38ba8"
SUCCESS_COLOR = "#a6e3a1"
MUTED_COLOR = "#7f849c"
BORDER_COLOR = "#45475a"

FONT_FAMILY = get_ui_font_family()
FONT_UI = (FONT_FAMILY, 9)
FONT_TITLE = (FONT_FAMILY, 24, "bold")


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
class WhisperApp:
    def __init__(self, root):
        self.root = root
        self.running = True
        self.model = None
        self.model_ready = False

        # Recording state (encapsulated; no module globals)
        self.recording = []
        self.is_recording = False

        self.device, self.compute_type = resolve_device(CONFIG)
        self.hotkey = CONFIG["hotkey"]

        # Vocabulary / command layer and current input mode
        self.vocab = VocabularyManager(APP_DATA_DIR, log)
        self.mode = "dictation"  # "dictation" | "command"

        self._build_ui()

        # Background workers
        threading.Thread(target=self._async_load_model, daemon=True).start()
        threading.Thread(target=self._hotkey_loop, daemon=True).start()

        log.info("Application started (hotkey=%s)", self.hotkey)

    # -- UI construction ---------------------------------------------------- #
    def _build_ui(self):
        self.root.title("whisper")
        self.root.geometry("400x550")
        self.root.configure(bg=BG_COLOR)
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        try:
            icon_path = get_resource_path("icon.png")
            icon_img = tk.PhotoImage(file=icon_path)
            self.root.iconphoto(True, icon_img)
        except Exception as e:
            log.warning("Could not load window icon: %s", e)

        style = ttk.Style()
        style.theme_use("default")
        style.configure(
            "TProgressbar",
            thickness=10,
            troughcolor=BG_COLOR,
            background=ACCENT_COLOR,
            bordercolor=BG_COLOR,
            lightcolor=ACCENT_COLOR,
            darkcolor=ACCENT_COLOR,
        )

        # Header
        self.header_frame = tk.Frame(self.root, bg=BG_COLOR, pady=20)
        self.header_frame.pack(fill="x")

        self.label = tk.Label(
            self.header_frame, text="whisper", font=FONT_TITLE,
            fg=ACCENT_COLOR, bg=BG_COLOR,
        )
        self.label.pack()

        self.status_label = tk.Label(
            self.header_frame, text="Preparing...", font=FONT_UI,
            fg=ACCENT_COLOR, bg=BG_COLOR,
        )
        self.status_label.pack(pady=(5, 10))

        self.progress = ttk.Progressbar(
            self.header_frame, style="TProgressbar", orient="horizontal",
            length=300, mode="indeterminate",
        )
        self.progress.pack(pady=5)
        self.progress.start(10)

        self.info_label = tk.Label(
            self.header_frame,
            text=f"Hotkey: {self.hotkey} | Hold to record",
            font=FONT_UI, fg=MUTED_COLOR, bg=BG_COLOR,
        )
        self.info_label.pack(pady=10)

        # Mode toggle: Dictation <-> Command
        self.mode_frame = tk.Frame(self.header_frame, bg=BG_COLOR)
        self.mode_frame.pack(pady=(0, 5))
        self.mode_buttons = {}
        for mode, text in (("dictation", "Dictation"), ("command", "Command")):
            btn = tk.Button(
                self.mode_frame, text=text, font=FONT_UI, bd=0, padx=14, pady=4,
                cursor="hand2", activebackground=ACCENT_COLOR,
                activeforeground=BG_COLOR,
                command=lambda m=mode: self.set_mode(m),
            )
            btn.pack(side="left", padx=3)
            self.mode_buttons[mode] = btn
        self._refresh_mode_buttons()

        # History section
        tk.Label(
            self.root, text="RECENT", font=(FONT_FAMILY, 9, "bold"),
            fg="#585b70", bg=BG_COLOR,
        ).pack(anchor="w", padx=20, pady=(10, 5))

        self.history_container = tk.Frame(self.root, bg=BG_COLOR)
        self.history_container.pack(fill="both", expand=True, padx=20, pady=(0, 20))

        self.canvas = tk.Canvas(self.history_container, bg=BG_COLOR, highlightthickness=0)
        self.scrollbar = tk.Scrollbar(
            self.history_container, orient="vertical", command=self.canvas.yview
        )
        self.history_frame = tk.Frame(self.canvas, bg=BG_COLOR)

        self.history_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )

        self.canvas.create_window(
            (0, 0), window=self.history_frame, anchor="nw", width=340
        )
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind_all(
            "<MouseWheel>",
            lambda e: self.canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"),
        )

        # Footer branding
        self.footer = tk.Label(
            self.root, text="by smoosewellington",
            font=(FONT_FAMILY, 8, "italic"), fg=BORDER_COLOR, bg=BG_COLOR,
        )
        self.footer.pack(side="bottom", pady=5)

    # -- Model loading ------------------------------------------------------ #
    def _load_model(self, device, compute_type):
        log.info("Loading Whisper model '%s' on %s (%s)",
                 CONFIG["model_size"], device, compute_type)
        return WhisperModel(CONFIG["model_size"], device=device, compute_type=compute_type)

    def _async_load_model(self):
        self._set_status(f"Loading {CONFIG['model_size']} model...", ACCENT_COLOR)
        try:
            try:
                self.model = self._load_model(self.device, self.compute_type)
            except Exception as e:
                log.warning("Model load on %s failed: %s", self.device, e)
                if self.device != "cpu":
                    self._set_status("GPU load failed, using CPU...", RECORD_COLOR)
                    self.device, self.compute_type = "cpu", "int8"
                    self.model = self._load_model(self.device, self.compute_type)
                else:
                    raise

            # Warm-up / sanity check; falls back to CPU on a CUDA runtime error.
            self._set_status("Testing model...", ACCENT_COLOR)
            try:
                self.model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
            except Exception as e:
                if self._is_cuda_error(e) and self.device != "cpu":
                    log.warning("CUDA runtime error during warm-up: %s", e)
                    self._set_status("CUDA error, falling back to CPU...", RECORD_COLOR)
                    self.device, self.compute_type = "cpu", "int8"
                    self.model = self._load_model(self.device, self.compute_type)
                else:
                    raise

            self.model_ready = True
            self.root.after(0, self._on_model_loaded)
            log.info("Model ready on %s", self.device)
        except Exception as e:
            log.error("Fatal error loading model: %s", e, exc_info=True)
            self._set_status(f"Error: {str(e)[:40]}...", RECORD_COLOR)
            self.root.after(0, self.progress.stop)

    def _on_model_loaded(self):
        self.progress.stop()
        self.progress.pack_forget()
        self.status_label.config(text="Ready", fg=SUCCESS_COLOR)

    @staticmethod
    def _is_cuda_error(exc):
        msg = str(exc).lower()
        return "cudnn" in msg or "cuda" in msg

    # -- Recording / transcription ----------------------------------------- #
    def _audio_callback(self, indata, frames, time, status):
        if status:
            log.debug("Audio status: %s", status)
        if self.is_recording:
            self.recording.append(indata.copy())

    def _start_recording(self):
        if not self.is_recording:
            log.info("Recording started")
            self.recording = []
            self.is_recording = True

    def _stop_recording(self):
        if self.is_recording:
            self.is_recording = False
            log.info("Recording stopped; transcribing")
            self._process_recording()

    def _process_recording(self):
        if not self.recording:
            return

        audio_data = np.concatenate(self.recording, axis=0).flatten()

        try:
            text = self._transcribe(audio_data)
        except Exception as e:
            if self._is_cuda_error(e) and self.device != "cpu":
                log.warning("CUDA error during transcription; falling back to CPU: %s", e)
                self.device, self.compute_type = "cpu", "int8"
                try:
                    self.model = self._load_model(self.device, self.compute_type)
                    text = self._transcribe(audio_data)
                except Exception as e2:
                    log.error("Transcription failed after CPU fallback: %s", e2, exc_info=True)
                    self._set_status("Transcription failed", RECORD_COLOR)
                    return
            else:
                log.error("Transcription failed: %s", e, exc_info=True)
                self._set_status("Transcription failed", RECORD_COLOR)
                return

        if not text:
            log.info("No speech detected")
            return

        if self.mode == "command":
            command = self.vocab.match_command(text)
            if command is None:
                self._set_status("No command matched", RECORD_COLOR)
                return
            output = command
        else:
            output = self.vocab.apply_corrections(text)

        log.info("Output (%s mode): %r", self.mode, output)
        try:
            pyautogui.write(output + " ")
        except Exception as e:
            log.warning("Could not type text (will rely on clipboard): %s", e)
        self.root.after(0, lambda: self.add_history_item(output))
        self.root.after(0, lambda: self.copy_to_clipboard(output))

    def _transcribe(self, audio_data):
        segments, _info = self.model.transcribe(
            audio_data,
            beam_size=CONFIG["beam_size"],
            language=CONFIG["language"],
            hotwords=self.vocab.hotwords(self.mode),
        )
        return "".join(segment.text for segment in segments).strip()

    # -- Hotkey loop -------------------------------------------------------- #
    def _hotkey_loop(self):
        # Wait for the model before opening the audio device.
        while not self.model_ready and self.running:
            sd.sleep(100)
        if not self.running:
            return

        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, callback=self._audio_callback
            )
        except Exception as e:
            log.error("Could not open audio input device: %s", e, exc_info=True)
            self._set_status("No microphone found", RECORD_COLOR)
            return

        with stream:
            while self.running:
                try:
                    if keyboard.is_pressed(self.hotkey):
                        self.root.after(0, self._update_ui_recording)
                        self._start_recording()
                        while keyboard.is_pressed(self.hotkey) and self.running:
                            sd.sleep(10)
                        self._stop_recording()
                        self.root.after(0, self._update_ui_ready)
                except Exception as e:
                    log.error("Error in hotkey loop: %s", e, exc_info=True)
                sd.sleep(50)

    # -- History / clipboard ----------------------------------------------- #
    def add_history_item(self, text):
        card = tk.Frame(
            self.history_frame, bg=SURFACE_COLOR, padx=15, pady=12,
            highlightthickness=1, highlightbackground=BORDER_COLOR,
        )
        card.pack(fill="x", pady=5)

        display_text = (text[:120] + "...") if len(text) > 123 else text
        msg_label = tk.Label(
            card, text=display_text, font=FONT_UI, fg=TEXT_COLOR, bg=SURFACE_COLOR,
            wraplength=250, justify="left", anchor="w",
        )
        msg_label.pack(side="left", fill="x", expand=True)

        copy_btn = tk.Button(
            card, text="📋", font=(FONT_FAMILY, 10),
            command=lambda: self.copy_to_clipboard(text),
            bg=SURFACE_COLOR, fg=ACCENT_COLOR, activebackground=ACCENT_COLOR,
            activeforeground=SURFACE_COLOR, bd=0, cursor="hand2",
        )
        copy_btn.pack(side="right", padx=(10, 0))

        # Hover highlight
        card.bind("<Enter>", lambda e: card.config(highlightbackground=ACCENT_COLOR))
        card.bind("<Leave>", lambda e: card.config(highlightbackground=BORDER_COLOR))

    def copy_to_clipboard(self, text):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        old_status = self.status_label.cget("text")
        old_fg = self.status_label.cget("fg")
        self.status_label.config(text="Copied!", fg=SUCCESS_COLOR)
        self.root.after(1500, lambda: self.status_label.config(text=old_status, fg=old_fg))

    # -- Mode toggle -------------------------------------------------------- #
    def set_mode(self, mode):
        if mode == self.mode:
            return
        self.mode = mode
        log.info("Switched to %s mode", mode)
        self._refresh_mode_buttons()
        self._set_status(f"{mode.capitalize()} mode", ACCENT_COLOR)

    def _refresh_mode_buttons(self):
        for mode, btn in self.mode_buttons.items():
            active = mode == self.mode
            btn.config(
                bg=ACCENT_COLOR if active else SURFACE_COLOR,
                fg=BG_COLOR if active else TEXT_COLOR,
            )

    # -- UI state helpers --------------------------------------------------- #
    def _set_status(self, text, color):
        self.root.after(0, lambda: self.status_label.config(text=text, fg=color))

    def _update_ui_recording(self):
        self._animate_bg(RECORD_COLOR)
        self.status_label.config(text="Recording...", fg=BG_COLOR)
        self.label.config(fg=BG_COLOR)
        self.info_label.config(fg=BG_COLOR)

    def _update_ui_ready(self):
        self._animate_bg(BG_COLOR)
        self.status_label.config(text="Ready", fg=SUCCESS_COLOR)
        self.label.config(fg=ACCENT_COLOR)
        self.info_label.config(fg=MUTED_COLOR)

    def _animate_bg(self, color):
        for widget in (
            self.root, self.header_frame, self.label, self.status_label,
            self.info_label, self.mode_frame, self.history_container,
            self.canvas, self.history_frame,
        ):
            widget.config(bg=color)

    def on_closing(self):
        log.info("Shutting down")
        self.running = False
        self.root.destroy()


def main():
    root = tk.Tk()
    WhisperApp(root)
    root.mainloop()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log.critical("Application crashed: %s", e, exc_info=True)
        error_msg = (
            f"Application crashed unexpectedly:\n\n{e}\n\n{traceback.format_exc()}"
            f"\n\nA full log is available at:\n{os.path.join(APP_DATA_DIR, 'whisper.log')}"
        )
        try:
            import tkinter.messagebox as mb

            temp_root = tk.Tk()
            temp_root.withdraw()
            mb.showerror("whisper Error", error_msg)
            temp_root.destroy()
        except Exception:
            print(error_msg)
        sys.exit(1)
