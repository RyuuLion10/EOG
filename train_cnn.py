from __future__ import annotations

import argparse
from pathlib import Path

from eog_cnn import train_cnn_model
from eog_cnn_tf import train_cnn_model_tf


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a 1D CNN on paired CH1/CH2 EOG recordings.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Directory containing CH1_*/CH2_* txt recordings.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts_cnn",
        help="Directory where the trained CNN and metrics will be saved.",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="baseline_cnn",
        choices=["baseline_cnn", "shallow_cnn", "cnn_bilstm", "tcn", "cnn_channel_attention"],
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="tensorflow",
        choices=["tensorflow", "pytorch"],
        help="Training backend. TensorFlow is the default board-deployment path.",
    )
    parser.add_argument(
        "--exclude-labels",
        type=str,
        default="",
        help="Comma-separated labels to exclude from training, for example: blink",
    )
    parser.add_argument("--target-sample-rate-hz", type=int, default=500)
    parser.add_argument("--bandpass-low-hz", type=float, default=0.0)
    parser.add_argument("--bandpass-high-hz", type=float, default=0.0)
    parser.add_argument("--filter-order", type=int, default=4)
    parser.add_argument("--drift-window-ms", type=int, default=600)
    parser.add_argument("--cycle-baseline-ms", type=int, default=0)
    parser.add_argument("--clip-sigma", type=float, default=0.0)
    parser.add_argument("--augmentation-noise-std", type=float, default=0.0)
    parser.add_argument("--augmentation-amplitude-scale-range", type=float, default=0.0)
    parser.add_argument("--augmentation-time-shift-ratio", type=float, default=0.0)
    parser.add_argument("--augmentation-time-scale-range", type=float, default=0.0)
    parser.add_argument("--window-ms", type=int, default=1500)
    parser.add_argument("--window-center-offset-ms", type=int, default=250)
    parser.add_argument("--action-phase-start-sec", type=float, default=1.0)
    parser.add_argument("--action-phase-duration-sec", type=float, default=1.0)
    parser.add_argument("--stride-ms", type=int, default=200)
    parser.add_argument("--max-windows-per-record", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=1.0,
        help="Exponent applied to inverse-frequency TensorFlow class weights. 1.0 keeps the default behavior.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train_fn = train_cnn_model_tf if args.backend == "tensorflow" else train_cnn_model
    exclude_labels = tuple(
        label.strip().lower() for label in args.exclude_labels.split(",") if label.strip()
    )
    common_kwargs = dict(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_type=args.model_type,
        exclude_labels=exclude_labels,
        seed=args.seed,
        target_sample_rate_hz=args.target_sample_rate_hz,
        bandpass_low_hz=args.bandpass_low_hz,
        bandpass_high_hz=args.bandpass_high_hz,
        filter_order=args.filter_order,
        drift_window_ms=args.drift_window_ms,
        cycle_baseline_ms=args.cycle_baseline_ms,
        clip_sigma=args.clip_sigma,
        augmentation_noise_std=args.augmentation_noise_std,
        augmentation_amplitude_scale_range=args.augmentation_amplitude_scale_range,
        augmentation_time_shift_ratio=args.augmentation_time_shift_ratio,
        augmentation_time_scale_range=args.augmentation_time_scale_range,
        window_ms=args.window_ms,
        window_center_offset_ms=args.window_center_offset_ms,
        action_phase_start_sec=args.action_phase_start_sec,
        action_phase_duration_sec=args.action_phase_duration_sec,
        stride_ms=args.stride_ms,
        max_windows_per_record=args.max_windows_per_record,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
    )
    if args.backend == "tensorflow":
        train_fn(
            **common_kwargs,
            class_weight_power=args.class_weight_power,
        )
    else:
        train_fn(**common_kwargs)


if __name__ == "__main__":
    main()
