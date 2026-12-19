from __future__ import annotations

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duibi.train import ExperimentSpec, build_parser, run_experiment


def main() -> None:
    parser = build_parser("BERT-base-chinese text baseline.")
    args = parser.parse_args()
    spec = ExperimentSpec(
        name="text_bert_base_chinese",
        kind="text",
        text_model_name="bert-base-chinese",
        include_image_description=True,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        lr_text=args.lr_text,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        grad_accum_steps=args.grad_accum_steps,
        max_length=args.max_length,
        image_size=args.image_size,
        output_root=args.output_root,
        num_workers=args.num_workers,
    )
    result = run_experiment(spec)
    print(result)


if __name__ == "__main__":
    main()
