from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from eog_cnn import train_cnn_model


def _parse_int_list(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def _parse_float_list(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Search 1D CNN window extraction hyperparameters.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Directory containing CH1_*/CH2_* txt recordings.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts_cnn_window_search",
        help="Directory where search results will be written.",
    )
    parser.add_argument(
        "--window-ms-list",
        type=_parse_int_list,
        default=[1000, 1250, 1500, 1750, 2000],
        help="Comma-separated window sizes in milliseconds.",
    )
    parser.add_argument(
        "--window-center-offset-ms-list",
        type=_parse_int_list,
        default=[-250, 0, 250],
        help="Comma-separated center offsets in milliseconds.",
    )
    parser.add_argument(
        "--action-phase-duration-sec-list",
        type=_parse_float_list,
        default=[1.0, 2.0],
        help="Comma-separated action phase durations in seconds.",
    )
    parser.add_argument("--action-phase-start-sec", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-sample-rate-hz", type=int, default=500)
    parser.add_argument("--keep-run-artifacts", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    best_row: dict[str, object] | None = None
    best_metrics: dict[str, object] | None = None
    best_run_dir: Path | None = None

    combinations: list[tuple[int, int, float]] = []
    for window_ms in args.window_ms_list:
        for offset_ms in args.window_center_offset_ms_list:
            for action_phase_duration_sec in args.action_phase_duration_sec_list:
                combinations.append((window_ms, offset_ms, action_phase_duration_sec))

    for index, (window_ms, offset_ms, action_phase_duration_sec) in enumerate(combinations, start=1):
        run_dir = args.output_dir / f"run_{index:02d}_{window_ms}ms_{offset_ms:+d}ms_{action_phase_duration_sec:.2f}s"
        print(
            f"[{index}/{len(combinations)}] "
            f"window_ms={window_ms} offset_ms={offset_ms} action_phase_duration_sec={action_phase_duration_sec}"
        )
        metrics = train_cnn_model(
            data_dir=args.data_dir,
            output_dir=run_dir,
            seed=args.seed,
            target_sample_rate_hz=args.target_sample_rate_hz,
            window_ms=window_ms,
            window_center_offset_ms=offset_ms,
            action_phase_start_sec=args.action_phase_start_sec,
            action_phase_duration_sec=action_phase_duration_sec,
            epochs=args.epochs,
            patience=args.patience,
        )
        row = {
            "window_ms": window_ms,
            "window_center_offset_ms": offset_ms,
            "action_phase_start_sec": args.action_phase_start_sec,
            "action_phase_duration_sec": action_phase_duration_sec,
            "best_epoch": metrics["training"]["best_epoch"],
            "validation_window_acc": metrics["validation_window"]["accuracy"],
            "validation_record_acc": metrics["validation_recording"]["accuracy"],
            "test_window_acc": metrics["test_window"]["accuracy"],
            "test_record_acc": metrics["test_recording"]["accuracy"],
            "run_dir": str(run_dir),
        }
        rows.append(row)

        if best_row is None:
            best_row = row
            best_metrics = metrics
            best_run_dir = run_dir
        else:
            current_key = (
                row["validation_record_acc"],
                row["validation_window_acc"],
                row["test_record_acc"],
                row["test_window_acc"],
            )
            best_key = (
                best_row["validation_record_acc"],
                best_row["validation_window_acc"],
                best_row["test_record_acc"],
                best_row["test_window_acc"],
            )
            if current_key > best_key:
                if not args.keep_run_artifacts and best_run_dir is not None and best_run_dir.exists():
                    shutil.rmtree(best_run_dir, ignore_errors=True)
                best_row = row
                best_metrics = metrics
                best_run_dir = run_dir
            elif not args.keep_run_artifacts:
                shutil.rmtree(run_dir, ignore_errors=True)

    rows.sort(
        key=lambda row: (
            row["validation_record_acc"],
            row["validation_window_acc"],
            row["test_record_acc"],
            row["test_window_acc"],
        ),
        reverse=True,
    )

    csv_path = args.output_dir / "window_search_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "search_space": {
            "window_ms_list": args.window_ms_list,
            "window_center_offset_ms_list": args.window_center_offset_ms_list,
            "action_phase_start_sec": args.action_phase_start_sec,
            "action_phase_duration_sec_list": args.action_phase_duration_sec_list,
            "epochs": args.epochs,
            "patience": args.patience,
        },
        "best_by_validation": best_row,
    }
    if best_row is not None and best_run_dir is not None:
        best_row["run_dir"] = str(best_run_dir)
    if best_metrics is not None:
        summary["best_metrics"] = {
            "validation_window_acc": best_metrics["validation_window"]["accuracy"],
            "validation_record_acc": best_metrics["validation_recording"]["accuracy"],
            "test_window_acc": best_metrics["test_window"]["accuracy"],
            "test_record_acc": best_metrics["test_recording"]["accuracy"],
        }

    json_path = args.output_dir / "window_search_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
