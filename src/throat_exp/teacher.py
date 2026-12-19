"""Generate resumable GPT teacher outputs through an OpenAI-compatible API."""

from __future__ import annotations

import base64
import getpass
import hashlib
import json
import mimetypes
import time
from pathlib import Path
from typing import Any

from .data import read_manifest
from .labels import CLASS_IDS
from .prompting import read_prompt, render_prompt


def prompt_for_api_settings() -> tuple[str, str, str]:
    base_url = input("API base URL [https://api.openai.com/v1]: ").strip()
    base_url = base_url or "https://api.openai.com/v1"
    model = input("Teacher model [gpt-5.5]: ").strip() or "gpt-5.5"
    api_key = getpass.getpass("API key (input hidden): ").strip()
    if not api_key:
        raise ValueError("API key cannot be empty")
    return base_url, model, api_key


def _image_data_url(path: Path) -> str:
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _input_hash(row: dict[str, str], modality: str, system_prompt: str, user_prompt: str) -> str:
    digest = hashlib.sha256()
    digest.update(modality.encode())
    digest.update(system_prompt.encode("utf-8"))
    digest.update(user_prompt.encode("utf-8"))
    if modality == "multimodal":
        digest.update(Path(row["image_path"]).read_bytes())
    return digest.hexdigest()


def _teacher_signature(base_url: str, model: str, modality: str) -> str:
    value = "|".join((base_url.rstrip("/"), model.strip(), modality))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _extract_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1]).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Teacher response does not contain a JSON object")
    value = json.loads(stripped[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("Teacher response JSON must be an object")
    return value


def _validate_teacher_result(value: dict[str, Any], true_label: str) -> dict[str, Any]:
    rationale = str(value.get("rationale", "")).strip()
    if not rationale:
        raise ValueError("rationale cannot be empty")
    raw_evidence = value.get("evidence")
    if not isinstance(raw_evidence, list):
        raise ValueError("evidence must be a list")
    evidence = [str(item).strip() for item in raw_evidence if str(item).strip()]
    if not 2 <= len(evidence) <= 4:
        raise ValueError("evidence must contain two to four non-empty items")
    confusable_label = str(value.get("confusable_label", "")).strip()
    if confusable_label not in {str(class_id) for class_id in CLASS_IDS}:
        raise ValueError(f"Invalid confusable_label: {confusable_label!r}")
    if confusable_label == true_label:
        raise ValueError("confusable_label cannot equal the true label")
    distinction = str(value.get("distinction", "")).strip()
    if not distinction:
        raise ValueError("distinction cannot be empty")
    return {
        "rationale": rationale,
        "evidence": evidence,
        "confusable_label": confusable_label,
        "distinction": distinction,
    }


def _load_existing(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
            records[str(record["sample_id"])] = record
    return records


def _request_completion(client: Any, model: str, messages: list[dict[str, Any]]) -> Any:
    try:
        return client.chat.completions.create(
            model=model,
            messages=messages,
            max_completion_tokens=800,
        )
    except Exception as exc:
        message = str(exc).lower()
        unsupported_parameter = (
            "max_completion_tokens" in message
            and any(term in message for term in ("unknown", "unsupported", "unrecognized", "invalid"))
        )
        if not unsupported_parameter:
            raise
        return client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=800,
        )


def generate_teacher_data(
    manifest_path: Path,
    output_path: Path,
    modality: str,
    system_prompt_path: Path,
    user_prompt_path: Path,
    image_detail: str = "original",
    max_retries: int = 6,
) -> None:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the OpenAI SDK first: python3 -m pip install -U openai") from exc

    if modality not in {"multimodal", "language"}:
        raise ValueError(f"Unsupported modality: {modality}")
    base_url, model, api_key = prompt_for_api_settings()
    client = OpenAI(api_key=api_key, base_url=base_url)
    teacher_signature = _teacher_signature(base_url, model, modality)
    system_prompt = read_prompt(system_prompt_path)
    rows = read_manifest(manifest_path, split="train")
    existing = _load_existing(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("a", encoding="utf-8") as output_handle:
        for position, row in enumerate(rows, start=1):
            if modality == "multimodal":
                user_prompt = render_prompt(
                    user_prompt_path,
                    location=row["location"],
                    label_id=row["label_id"],
                    label_name=row["label_name"][1:],
                )
            else:
                user_prompt = render_prompt(
                    user_prompt_path,
                    location=row["location"],
                    image_description=row["image_description"],
                    label_id=row["label_id"],
                    label_name=row["label_name"][1:],
                )
            input_hash = _input_hash(row, modality, system_prompt, user_prompt)
            previous = existing.get(row["sample_id"])
            if previous is not None:
                if previous.get("teacher_signature") != teacher_signature:
                    raise RuntimeError(
                        f"Teacher endpoint or model changed for sample {row['sample_id']}; "
                        "use a new --output file to avoid mixing teachers"
                    )
                if previous.get("input_hash") != input_hash:
                    raise RuntimeError(
                        f"Input changed for sample {row['sample_id']}; use a new teacher output file"
                    )
                print(f"[{position}/{len(rows)}] skip {row['sample_id']} (already generated)")
                continue

            user_content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
            if modality == "multimodal":
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": _image_data_url(Path(row["image_path"])),
                            "detail": image_detail,
                        },
                    }
                )
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ]

            last_error: Exception | None = None
            for attempt in range(1, max_retries + 1):
                try:
                    response = _request_completion(client, model, messages)
                    content = response.choices[0].message.content or ""
                    teacher_result = _validate_teacher_result(
                        _extract_json(content), row["label_id"]
                    )
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt == max_retries:
                        raise RuntimeError(
                            f"Teacher request failed for sample {row['sample_id']} after {max_retries} attempts"
                        ) from exc
                    time.sleep(2**attempt)
            else:
                raise RuntimeError("Unreachable teacher retry state") from last_error

            record = {
                "sample_id": row["sample_id"],
                "true_label": row["label_id"],
                "teacher_model": model,
                "teacher_signature": teacher_signature,
                "modality": modality,
                "input_hash": input_hash,
                **teacher_result,
            }
            output_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_handle.flush()
            print(
                f"[{position}/{len(rows)}] wrote {row['sample_id']} "
                f"label={record['true_label']} confusable={record['confusable_label']}"
            )
