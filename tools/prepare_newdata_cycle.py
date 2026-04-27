from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


CYCLE_SAMPLES = 2000
ACTION_START = 500
ACTION_SAMPLES = 500


def read_signal(path: Path) -> np.ndarray:
    values = [
        float(line.strip())
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip()
    ]
    if not values:
        raise ValueError(f"No samples found in {path}")
    return np.asarray(values, dtype=np.float32)


def resample_1d(signal: np.ndarray, target_length: int) -> np.ndarray:
    if len(signal) == target_length:
        return signal.astype(np.float32, copy=True)
    if len(signal) == 1:
        return np.repeat(signal.astype(np.float32), target_length)
    src_index = np.linspace(0.0, 1.0, num=len(signal), dtype=np.float32)
    dst_index = np.linspace(0.0, 1.0, num=target_length, dtype=np.float32)
    return np.interp(dst_index, src_index, signal).astype(np.float32)


def build_cycle(horizontal: np.ndarray, vertical: np.ndarray) -> np.ndarray:
    if len(horizontal) != len(vertical):
        raise ValueError("Horizontal and vertical sample counts must match")

    h_baseline = float(np.median(horizontal[: min(32, len(horizontal))]))
    v_baseline = float(np.median(vertical[: min(32, len(vertical))]))

    cycle = np.empty((CYCLE_SAMPLES, 2), dtype=np.float32)
    cycle[:, 0] = h_baseline
    cycle[:, 1] = v_baseline

    h_action = resample_1d(horizontal, ACTION_SAMPLES)
    v_action = resample_1d(vertical, ACTION_SAMPLES)
    cycle[ACTION_START : ACTION_START + ACTION_SAMPLES, 0] = h_action
    cycle[ACTION_START : ACTION_START + ACTION_SAMPLES, 1] = v_action
    return cycle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a short newData h/v pair into a 4-second raw cycle for the M55M1 board."
    )
    parser.add_argument("--h-file", type=Path, required=True)
    parser.add_argument("--v-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    horizontal = read_signal(args.h_file)
    vertical = read_signal(args.v_file)
    cycle = build_cycle(horizontal, vertical)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for h_value, v_value in cycle:
            handle.write(f"{h_value:.6f},{v_value:.6f}\n")

    print(f"Wrote {len(cycle)} frames to {args.output}")


if __name__ == "__main__":
    main()
