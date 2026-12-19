#!/usr/bin/env python3
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate GPT teacher records for training samples")
    # The public portfolio exposes the paper's main language-based student path.
    # The multimodal teacher runner remains in the private experiment workspace.
    parser.add_argument("--modality", choices=("language",), required=True)
    parser.add_argument("--manifest", default="data/splits_4class.csv")
    parser.add_argument("--output")
    parser.add_argument(
        "--system-prompt",
        help="Project-relative or absolute teacher system prompt path.",
    )
    parser.add_argument(
        "--user-prompt",
        help="Project-relative or absolute teacher user prompt path.",
    )
    parser.add_argument("--image-detail", choices=("low", "high", "original", "auto"), default="original")
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument(
        "--yes-i-have-data-permission",
        action="store_true",
        help="Confirm that the medical data may be sent to the configured external API.",
    )
    args = parser.parse_args()
    if not args.yes_i_have_data_permission:
        parser.error("External API upload requires --yes-i-have-data-permission")

    from throat_exp.config import project_path
    from throat_exp.teacher import generate_teacher_data

    user_prompt = "prompts/teacher_language_user.txt"
    default_output = "data/teacher_language_gpt55.jsonl"

    generate_teacher_data(
        manifest_path=project_path(args.manifest),
        output_path=project_path(args.output or default_output),
        modality=args.modality,
        system_prompt_path=project_path(args.system_prompt or "prompts/teacher_system_4class.txt"),
        user_prompt_path=project_path(args.user_prompt or user_prompt),
        image_detail=args.image_detail,
        max_retries=args.max_retries,
    )


if __name__ == "__main__":
    main()
