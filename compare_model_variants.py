from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from eog_cnn import train_cnn_model


def _parse_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare multiple EOG model architectures.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts_cnn_model_compare",
    )
    parser.add_argument(
        "--model-types",
        type=_parse_list,
        default=[
            "baseline_cnn",
            "shallow_cnn",
            "cnn_bilstm",
            "tcn",
            "cnn_channel_attention",
        ],
    )
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    best_row: dict[str, object] | None = None

    for model_type in args.model_types:
        run_dir = args.output_dir / model_type
        print(f"Comparing model_type={model_type}")
        metrics = train_cnn_model(
            data_dir=args.data_dir,
            output_dir=run_dir,
            model_type=model_type,
            epochs=args.epochs,
            patience=args.patience,
            seed=args.seed,
        )
        row = {
            "model_type": model_type,
            "best_epoch": metrics["training"]["best_epoch"],
            "validation_window_acc": metrics["validation_window"]["accuracy"],
            "validation_record_acc": metrics["validation_recording"]["accuracy"],
            "test_window_acc": metrics["test_window"]["accuracy"],
            "test_record_acc": metrics["test_recording"]["accuracy"],
            "run_dir": str(run_dir),
        }
        rows.append(row)
        if best_row is None or (
            row["validation_record_acc"],
            row["validation_window_acc"],
            row["test_record_acc"],
            row["test_window_acc"],
        ) > (
            best_row["validation_record_acc"],
            best_row["validation_window_acc"],
            best_row["test_record_acc"],
            best_row["test_window_acc"],
        ):
            best_row = row

    rows.sort(
        key=lambda row: (
            row["validation_record_acc"],
            row["validation_window_acc"],
            row["test_record_acc"],
            row["test_window_acc"],
        ),
        reverse=True,
    )

    with (args.output_dir / "model_compare_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {"best_by_validation": best_row, "results": rows}
    (args.output_dir / "model_compare_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
