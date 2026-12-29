"""Folders, settings and safe file writing.

Everything lives under one root folder so the whole agent can be copied to a
memory card and moved between computers.  Nothing is written outside it.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

ROOT = Path(os.environ.get("POCKETMIND_HOME") or Path(__file__).resolve().parents[2]).resolve()
WEB_DIR = ROOT / "app" / "web"
BRAIN_DIR = ROOT / "brain"
DATA_DIR = ROOT / "data"
KNOWLEDGE_DIR = ROOT / "knowledge"
INBOX_DIR = ROOT / "inbox"
MODELS_DIR = ROOT / "models"
ENGINE_DIR = ROOT / "engine"
REPORTS_DIR = DATA_DIR / "reports"

DEFAULT_SETTINGS = {
    "persona": (
        "You are PocketMind, the user's personal assistant. You run offline on "
        "their own memory card. Be helpful, honest and brief. If you do not "
        "know something, say so."
    ),
    "brain": "auto",  # auto | tiny | big
    "big_model": "",  # file name inside models/; empty = first one found
    "big_context": 4096,
    "deep_thinking": False,
    "temperature": 0.4,
    "top_k": 40,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
    "max_new_tokens": 80,
    "autopilot": True,  # read new inbox files and report on its own
    "auto_train": True,  # learn new lessons while you are away
}

_settings_lock = threading.Lock()


def ensure_folders() -> None:
    for folder in (DATA_DIR, KNOWLEDGE_DIR, INBOX_DIR, MODELS_DIR, REPORTS_DIR, BRAIN_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def _replace(source: Path, target: Path) -> None:
    """os.replace with retries: antivirus tools briefly lock files on Windows."""
    for attempt in range(20):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.1)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write a file so that pulling the card never leaves it half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(temporary, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def write_json(path: Path, value) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=1))


def read_json(path: Path, default):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return default
    except (json.JSONDecodeError, UnicodeDecodeError):
        # Keep the damaged file for the user instead of silently overwriting it.
        backup = path.with_name(f"{path.name}.damaged-{int(time.time())}")
        try:
            _replace(path, backup)
        except OSError:
            pass
        return default


def load_settings(path: Path | None = None) -> dict:
    target = Path(path) if path is not None else DATA_DIR / "settings.json"
    with _settings_lock:
        stored = read_json(target, {})
    settings = dict(DEFAULT_SETTINGS)
    settings.update({k: v for k, v in stored.items() if k in DEFAULT_SETTINGS})
    return settings


def save_settings(changes: dict, path: Path | None = None) -> dict:
    """Validate and persist a partial settings update."""
    target = Path(path) if path is not None else DATA_DIR / "settings.json"
    settings = load_settings(target)
    for key, value in changes.items():
        if key not in DEFAULT_SETTINGS:
            continue
        kind = type(DEFAULT_SETTINGS[key])
        try:
            if kind is bool:
                value = bool(value)
            elif kind is int:
                value = int(value)
            elif kind is float:
                value = float(value)
            else:
                value = str(value)
        except (TypeError, ValueError):
            continue
        settings[key] = value
    settings["temperature"] = min(max(settings["temperature"], 0.0), 2.0)
    settings["top_p"] = min(max(settings["top_p"], 0.05), 1.0)
    settings["top_k"] = min(max(settings["top_k"], 0), 500)
    settings["repetition_penalty"] = min(max(settings["repetition_penalty"], 1.0), 2.0)
    settings["max_new_tokens"] = min(max(settings["max_new_tokens"], 8), 2048)
    settings["big_context"] = min(max(settings["big_context"], 512), 65536)
    if settings["brain"] not in ("auto", "tiny", "big"):
        settings["brain"] = "auto"
    with _settings_lock:
        write_json(target, settings)
    return settings
