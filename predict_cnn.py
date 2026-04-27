from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eog_cnn import (
    PreprocessingConfig,
    _read_signal,
    build_model,
    extract_cycle_action_windows,
    normalize_cycle_window,
    preprocess_recording,
)


def load_model(
    model_path: Path,
) -> tuple[torch.nn.Module, dict[str, int], dict[int, str], dict[str, object]]:
    checkpoint = torch.load(model_path, map_location="cpu")
    label_to_index = {str(k): int(v) for k, v in checkpoint["label_to_index"].items()}
    raw_index_to_label = checkpoint["index_to_label"]
    index_to_label = {int(k): str(v) for k, v in raw_index_to_label.items()}
    config = checkpoint.get("config", {})
    model_type = str(config.get("model_type", "baseline_cnn"))
    model = build_model(model_type=model_type, num_classes=len(label_to_index))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, label_to_index, index_to_label, config


def predict_recording(
    model: torch.nn.Module,
    index_to_label: dict[int, str],
    ch1_file: Path,
    ch2_file: Path,
    input_sample_rate_hz: int,
    preprocessing_config: PreprocessingConfig,
    window_ms: int,
    window_center_offset_ms: int,
    action_phase_start_sec: float,
    action_phase_duration_sec: float,
) -> dict[str, object]:
    ch1 = _read_signal(ch1_file)
    ch2 = _read_signal(ch2_file)
    if len(ch1) != len(ch2):
        raise ValueError("CH1 and CH2 must have the same number of samples")

    signal_pair = np.column_stack([ch1, ch2]).astype(np.float32)
    processed = preprocess_recording(
        signal_pair,
        sample_rate_hz=input_sample_rate_hz,
        preprocessing_config=preprocessing_config,
    )
    windows = extract_cycle_action_windows(
        processed,
        sample_rate_hz=preprocessing_config.target_sample_rate_hz,
        cycle_duration_sec=4.0,
        action_phase_start_sec=action_phase_start_sec,
        action_phase_duration_sec=action_phase_duration_sec,
        window_duration_sec=window_ms / 1000.0,
        window_center_offset_ms=window_center_offset_ms,
        cycle_baseline_ms=preprocessing_config.cycle_baseline_ms,
    )
    windows = [
        normalize_cycle_window(
            window,
            sample_rate_hz=preprocessing_config.target_sample_rate_hz,
            preprocessing_config=preprocessing_config,
        )
        for window in windows
    ]

    logits_list = []
    cycle_predictions = []
    with torch.no_grad():
        for cycle_index, window in enumerate(windows, start=1):
            tensor = torch.from_numpy(window.T.astype(np.float32)).unsqueeze(0)
            logits = model(tensor)
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
            logits_list.append(logits.cpu().numpy()[0])
            label_index = int(np.argmax(probabilities))
            cycle_predictions.append(
                {
                    "cycle": cycle_index,
                    "label": index_to_label[label_index],
                    "confidence": float(probabilities[label_index]),
                    "probabilities": {
                        index_to_label[idx]: float(probabilities[idx])
                        for idx in sorted(index_to_label)
                    },
                }
            )

    mean_logits = np.mean(np.stack(logits_list), axis=0)
    mean_probabilities = torch.softmax(torch.from_numpy(mean_logits), dim=0).numpy()
    final_index = int(np.argmax(mean_probabilities))
    final_result = {
        "label": index_to_label[final_index],
        "confidence": float(mean_probabilities[final_index]),
        "probabilities": {
            index_to_label[idx]: float(mean_probabilities[idx])
            for idx in sorted(index_to_label)
        },
    }

    return {
        "recording": {
            "ch1_file": str(ch1_file),
            "ch2_file": str(ch2_file),
            "sample_count": int(len(ch1)),
            "cycle_count": int(len(cycle_predictions)),
        },
        "final_prediction": final_result,
        "cycle_predictions": cycle_predictions,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run inference with the trained 1D CNN EOG model.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("artifacts_cnn") / "eog_1dcnn.pt",
        help="Path to the saved PyTorch CNN checkpoint.",
    )
    parser.add_argument("--ch1-file", type=Path, required=True, help="Horizontal channel recording.")
    parser.add_argument("--ch2-file", type=Path, required=True, help="Vertical channel recording.")
    parser.add_argument(
        "--sample-rate-hz",
        type=int,
        default=500,
        help="Sampling rate of the input recording.",
    )
    parser.add_argument(
        "--window-ms",
        type=int,
        default=None,
        help="Action-centered window size in milliseconds. Defaults to the training config.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Print a short human-readable summary before the JSON output.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model, _, index_to_label, config = load_model(args.model_path)
    window_ms = args.window_ms or int(config.get("window_ms", 1500))
    window_center_offset_ms = int(config.get("window_center_offset_ms", 0))
    action_phase_start_sec = float(config.get("action_phase_start_sec", 1.0))
    action_phase_duration_sec = float(config.get("action_phase_duration_sec", 1.0))
    preprocessing_config = PreprocessingConfig.from_dict(config.get("preprocessing"))
    result = predict_recording(
        model=model,
        index_to_label=index_to_label,
        ch1_file=args.ch1_file,
        ch2_file=args.ch2_file,
        input_sample_rate_hz=args.sample_rate_hz,
        preprocessing_config=preprocessing_config,
        window_ms=window_ms,
        window_center_offset_ms=window_center_offset_ms,
        action_phase_start_sec=action_phase_start_sec,
        action_phase_duration_sec=action_phase_duration_sec,
    )

    if args.pretty:
        final_prediction = result["final_prediction"]
        print(f"final_label={final_prediction['label']}")
        print(f"final_confidence={final_prediction['confidence']:.4f}")
        print(f"cycle_count={result['recording']['cycle_count']}")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
