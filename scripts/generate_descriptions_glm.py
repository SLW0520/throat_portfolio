#!/usr/bin/env python3
"""Generate throat endoscopy descriptions with GLM-4.1V in 4-bit mode."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Glm4vForConditionalGeneration,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "models" / "GLM-4.1V"
DEFAULT_INPUT = ROOT / "data" / "raw_images.csv"
DEFAULT_OUTPUT = ROOT / "data" / "image_descriptions.csv"
DESCRIPTION_COLUMN = "image_description"

PROMPT = """
你是一名耳鼻咽喉内镜图像描述助手。请只根据图像中可见内容，写一段客观的内镜所见描述。

只允许描述可见的影像表现，例如部位、大小范围、隆起或凹陷、表面是否光滑、
颜色、边界、溃疡、出血、白斑、坏死、分泌物、血管纹理、咽腔或声门结构
受影响情况等。

禁止输出任何诊断性判断或疾病性质判断。不要出现“良性”“恶性”“癌”“肿瘤倾向”、
“考虑”“诊断”“怀疑”“可能性大”“建议活检”“预后”等词语。不要根据经验推测，
只描述图像中能看到的内容。

请输出 80 到 150 字的一段中文描述，不要输出分析过程。
""".strip()


def strip_thinking(text: str) -> str:
    answer_match = re.search(
        r"<answer>\s*(.*?)\s*(?:</answer>|$)", text, flags=re.DOTALL | re.IGNORECASE
    )
    if answer_match:
        text = answer_match.group(1)
    elif re.search(r"<think>|<analysis>", text, flags=re.IGNORECASE):
        # Do not accidentally put an unfinished reasoning trace into the CSV.
        return ""
    text = re.sub(r"</?(?:think|analysis|answer)>", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def resolve_image(raw_path: str) -> Path:
    path = Path(raw_path.strip().replace("\\", "/"))
    return path if path.is_absolute() else (ROOT / path).resolve()


def load_model(model_dir: Path):
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(
            f"Missing model files in {model_dir}. Run download_model.py first."
        )

    processor = AutoProcessor.from_pretrained(model_dir, use_fast=True)
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = Glm4vForConditionalGeneration.from_pretrained(
        model_dir,
        device_map="auto",
        dtype=torch.bfloat16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
    ).eval()
    return model, processor


def generate_one(model, processor, image_path: Path, max_new_tokens: int) -> str:
    # GLM's processor accepts a local filesystem path in the image URL field.
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "url": str(image_path)},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    generated_ids = generated_ids[:, inputs["input_ids"].shape[1] :]
    text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )[0]
    return strip_thinking(text)


def run(args: argparse.Namespace) -> None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model, processor = load_model(args.model_dir)

    with args.input.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {args.input}")
        fieldnames = list(reader.fieldnames)
        if "图片" not in fieldnames:
            raise ValueError("CSV must contain the 图片 column")
        if DESCRIPTION_COLUMN not in fieldnames:
            fieldnames.append(DESCRIPTION_COLUMN)
        rows = list(reader)
        if args.only:
            wanted = {str(value).zfill(2) for value in args.only}
            rows = [
                row for row in rows
                if Path(row["图片"].replace("\\", "/")).stem in wanted
            ]
        elif args.limit is not None:
            rows = rows[: args.limit]

    with args.output.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            image_path = resolve_image(row["图片"])
            print(f"[{index}/{len(rows)}] {image_path}", flush=True)
            try:
                with Image.open(image_path) as image:
                    image.verify()
                description = generate_one(
                    model, processor, image_path, args.max_new_tokens
                )
                if not description:
                    raise RuntimeError(
                        "模型未生成完整 answer；请提高 --max-new-tokens 后重试"
                    )
                row[DESCRIPTION_COLUMN] = description
            except Exception as exc:
                row[DESCRIPTION_COLUMN] = f"ERROR: {exc}"
                print(f"  ERROR: {exc}", flush=True)
            writer.writerow(row)
            target.flush()

    print(f"Saved: {args.output}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="只处理前 N 张图片，用于先做小规模验证",
    )
    parser.add_argument(
        "--only",
        type=int,
        nargs="+",
        default=None,
        help="只重新生成指定图片编号，例如 --only 128 129",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
