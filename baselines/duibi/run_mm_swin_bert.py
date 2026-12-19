from __future__ import annotations

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duibi.train import ExperimentSpec, build_parser, run_experiment


def main() -> None:
    parser = build_parser("Swin-Tiny + BERT multimodal baseline.")
    args = parser.parse_args()
    spec = ExperimentSpec(
        name="mm_swin_tiny_bert",
        kind="fusion",
        text_model_name="bert-base-chinese",
        vision_model_name="swin_tiny_patch4_window7_224",
        include_image_description=False,
        batch_size=max(1, min(args.batch_size, 4)),
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        lr_text=args.lr_text,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        grad_accum_steps=args.grad_accum_steps,
        max_length=min(args.max_length, 128),
        image_size=args.image_size,
        output_root=args.output_root,
        num_workers=args.num_workers,
        freeze_image_backbone=args.freeze_image_backbone,
    )
    result = run_experiment(spec)
    print(result)


if __name__ == "__main__":
    main()
