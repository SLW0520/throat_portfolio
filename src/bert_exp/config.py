from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


BERT_ROOT = Path(__file__).resolve().parents[2]
# The portfolio keeps all public assets below one repository root.  The original
# experiment lived beside a separate ``throat`` project, so its copied code used
# ``BERT_ROOT.parent`` here.  Keeping the roots local makes this folder portable.
THROAT_ROOT = BERT_ROOT


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser()
    if not config_path.is_absolute():
        config_path = BERT_ROOT / config_path
    with config_path.resolve().open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    config["_config_path"] = str(config_path.resolve())
    return config


def bert_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (BERT_ROOT / path).resolve()


def throat_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (THROAT_ROOT / path).resolve()
