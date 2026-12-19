"""Plain-text rendering and optional OpenPrompt template construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import project_path


def read_prompt(path: str | Path) -> str:
    return project_path(path).read_text(encoding="utf-8").strip()


def render_prompt(path: str | Path, **values: str) -> str:
    text = read_prompt(path)
    for name, value in values.items():
        text = text.replace("{" + name + "}", str(value))
    unresolved = [part.split("}", 1)[0] for part in text.split("{")[1:] if "}" in part]
    if unresolved:
        raise ValueError(f"Unresolved prompt placeholders in {path}: {unresolved}")
    return text


def build_openprompt_template(
    kind: str,
    tokenizer: Any,
    template_path: str | Path,
    model: Any | None = None,
) -> Any:
    try:
        from openprompt.prompts import ManualTemplate, PtuningTemplate
    except ImportError as exc:
        raise RuntimeError(
            "OpenPrompt could not be imported. OpenPrompt 1.0.1 is not compatible with the "
            "Transformers version required by Qwen3; keep this adapter isolated until the "
            "downstream prompt-tuning compatibility layer is implemented."
        ) from exc

    template_text = read_prompt(template_path)
    if kind == "manual":
        return ManualTemplate(tokenizer=tokenizer, text=template_text)
    if kind == "ptuning":
        if model is None:
            raise ValueError("PtuningTemplate requires the underlying model")
        return PtuningTemplate(model=model, tokenizer=tokenizer, text=template_text)
    raise ValueError(f"Unknown OpenPrompt template kind: {kind}")
