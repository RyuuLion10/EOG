from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math
import random
import re
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as scipy_signal
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


RECORD_PATTERN = re.compile(r".*CH([12])_([A-Za-z]+)_(\d+)_(\d+)_(\d+)Hz\.txt$")


@dataclass(frozen=True)
class PreprocessingConfig:
    target_sample_rate_hz: int = 500
    bandpass_low_hz: float = 0.0
    bandpass_high_hz: float = 0.0
    filter_order: int = 4
    drift_window_ms: int = 600
    cycle_baseline_ms: int = 0
    clip_sigma: float = 0.0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "target_sample_rate_hz": int(self.target_sample_rate_hz),
            "bandpass_low_hz": float(self.bandpass_low_hz),
            "bandpass_high_hz": float(self.bandpass_high_hz),
            "filter_order": int(self.filter_order),
            "drift_window_ms": int(self.drift_window_ms),
            "cycle_baseline_ms": int(self.cycle_baseline_ms),
            "clip_sigma": float(self.clip_sigma),
        }

    @classmethod
    def from_dict(cls, values: dict[str, object] | None) -> "PreprocessingConfig":
        if not values:
            return cls()
        return cls(
            target_sample_rate_hz=int(values.get("target_sample_rate_hz", 500)),
            bandpass_low_hz=float(values.get("bandpass_low_hz", 0.0)),
            bandpass_high_hz=float(values.get("bandpass_high_hz", 0.0)),
            filter_order=int(values.get("filter_order", 4)),
            drift_window_ms=int(values.get("drift_window_ms", 600)),
            cycle_baseline_ms=int(values.get("cycle_baseline_ms", 0)),
            clip_sigma=float(values.get("clip_sigma", 0.0)),
        )


@dataclass(frozen=True)
class AugmentationConfig:
    enabled: bool = False
    noise_std: float = 0.0
    amplitude_scale_range: float = 0.0
    time_shift_ratio: float = 0.0
    time_scale_range: float = 0.0

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "enabled": bool(self.enabled),
            "noise_std": float(self.noise_std),
            "amplitude_scale_range": float(self.amplitude_scale_range),
            "time_shift_ratio": float(self.time_shift_ratio),
            "time_scale_range": float(self.time_scale_range),
        }

    @classmethod
    def from_dict(cls, values: dict[str, object] | None) -> "AugmentationConfig":
        if not values:
            return cls()
        return cls(
            enabled=bool(values.get("enabled", False)),
            noise_std=float(values.get("noise_std", 0.0)),
            amplitude_scale_range=float(values.get("amplitude_scale_range", 0.0)),
            time_shift_ratio=float(values.get("time_shift_ratio", 0.0)),
            time_scale_range=float(values.get("time_scale_range", 0.0)),
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _moving_average(signal: np.ndarray, window_size: int) -> np.ndarray:
    window_size = max(1, int(window_size))
    if window_size <= 1:
        return signal.astype(np.float32, copy=True)
    kernel = np.ones(window_size, dtype=np.float32) / float(window_size)
    pad_left = window_size // 2
    pad_right = window_size - 1 - pad_left
    padded = np.pad(signal, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def _robust_scale(signal: np.ndarray) -> float:
    median = float(np.median(signal))
    mad = float(np.median(np.abs(signal - median)))
    return max(1e-6, 1.4826 * mad)


def _bandpass_filter(
    signal: np.ndarray,
    sample_rate_hz: int,
    low_cut_hz: float,
    high_cut_hz: float,
    order: int,
) -> np.ndarray:
    if len(signal) < max(16, order * 6) or sample_rate_hz <= 2:
        return signal.astype(np.float32, copy=True)

    nyquist = sample_rate_hz / 2.0
    low = max(low_cut_hz / nyquist, 0.0)
    high = min(high_cut_hz / nyquist, 0.99)
    if low_cut_hz <= 0.0 and high_cut_hz <= 0.0:
        return signal.astype(np.float32, copy=True)
    if high <= 0.0:
        return signal.astype(np.float32, copy=True)

    try:
        if low_cut_hz > 0.0 and low < high:
            sos = scipy_signal.butter(order, [max(low, 1e-4), high], btype="bandpass", output="sos")
        else:
            sos = scipy_signal.butter(order, high, btype="lowpass", output="sos")
        filtered = scipy_signal.sosfiltfilt(sos, signal.astype(np.float64))
    except ValueError:
        return signal.astype(np.float32, copy=True)
    return filtered.astype(np.float32)


def _read_signal(path: Path) -> np.ndarray:
    values = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = raw.strip()
        if raw:
            values.append(float(raw))
    return np.asarray(values, dtype=np.float32)


def _resample_1d(signal: np.ndarray, target_length: int) -> np.ndarray:
    if len(signal) == target_length:
        return signal.astype(np.float32, copy=True)
    if len(signal) == 1:
        return np.repeat(signal.astype(np.float32), target_length)
    src_index = np.linspace(0.0, 1.0, num=len(signal), dtype=np.float32)
    dst_index = np.linspace(0.0, 1.0, num=target_length, dtype=np.float32)
    return np.interp(dst_index, src_index, signal).astype(np.float32)


def _resample_pair(signal_pair: np.ndarray, target_length: int) -> np.ndarray:
    if signal_pair.shape[0] == target_length:
        return signal_pair.astype(np.float32, copy=True)
    ch1 = _resample_1d(signal_pair[:, 0], target_length)
    ch2 = _resample_1d(signal_pair[:, 1], target_length)
    return np.column_stack([ch1, ch2]).astype(np.float32)


def _resample_pair_by_rate(
    signal_pair: np.ndarray,
    source_sample_rate_hz: int,
    target_sample_rate_hz: int,
) -> np.ndarray:
    if source_sample_rate_hz == target_sample_rate_hz:
        return signal_pair.astype(np.float32, copy=True)
    target_length = max(
        1,
        int(round(len(signal_pair) * target_sample_rate_hz / float(source_sample_rate_hz))),
    )
    return _resample_pair(signal_pair, target_length=target_length)


def preprocess_recording(
    signal_pair: np.ndarray,
    sample_rate_hz: int,
    preprocessing_config: PreprocessingConfig | None = None,
) -> np.ndarray:
    config = preprocessing_config or PreprocessingConfig(target_sample_rate_hz=sample_rate_hz)
    array = np.asarray(signal_pair, dtype=np.float32)
    processed = []
    baseline_window = max(3, int(round(sample_rate_hz * config.drift_window_ms / 1000.0)))
    for channel in range(array.shape[1]):
        signal = array[:, channel]
        filtered = _bandpass_filter(
            signal,
            sample_rate_hz=sample_rate_hz,
            low_cut_hz=config.bandpass_low_hz,
            high_cut_hz=config.bandpass_high_hz,
            order=config.filter_order,
        )
        baseline = _moving_average(filtered, baseline_window)
        centered = filtered - baseline
        std = float(np.std(centered))
        if std < 1e-6:
            processed.append(centered.astype(np.float32))
        else:
            standardized = (centered - float(np.mean(centered))) / std
            processed.append(standardized.astype(np.float32))

    processed_pair = np.column_stack(processed).astype(np.float32)
    return _resample_pair_by_rate(
        processed_pair,
        source_sample_rate_hz=sample_rate_hz,
        target_sample_rate_hz=config.target_sample_rate_hz,
    )


def normalize_cycle_window(
    window: np.ndarray,
    sample_rate_hz: int,
    preprocessing_config: PreprocessingConfig,
) -> np.ndarray:
    array = np.asarray(window, dtype=np.float32)
    output = array.astype(np.float32, copy=True)
    if preprocessing_config.cycle_baseline_ms > 0:
        baseline_samples = max(
            1,
            min(len(output), int(round(sample_rate_hz * preprocessing_config.cycle_baseline_ms / 1000.0))),
        )
        aligned = []
        for channel in range(output.shape[1]):
            signal = output[:, channel]
            baseline = float(np.median(signal[:baseline_samples]))
            aligned.append((signal - baseline).astype(np.float32))
        output = np.column_stack(aligned).astype(np.float32)

    if preprocessing_config.clip_sigma > 0:
        normalized = []
        for channel in range(output.shape[1]):
            signal = output[:, channel]
            scale = _robust_scale(signal)
            clipped = np.clip(signal / scale, -preprocessing_config.clip_sigma, preprocessing_config.clip_sigma)
            normalized.append(clipped.astype(np.float32))
        output = np.column_stack(normalized).astype(np.float32)

    return output


def build_motion_score(signal_pair: np.ndarray, sample_rate_hz: int) -> np.ndarray:
    array = np.asarray(signal_pair, dtype=np.float32)
    h = array[:, 0]
    v = array[:, 1]
    smooth_window = max(3, int(round(sample_rate_hz * 0.03)))
    baseline_window = max(smooth_window + 1, int(round(sample_rate_hz * 0.35)))
    h_smooth = _moving_average(h, smooth_window)
    v_smooth = _moving_average(v, smooth_window)
    h_base = _moving_average(h_smooth, baseline_window)
    v_base = _moving_average(v_smooth, baseline_window)
    h_dev = h_smooth - h_base
    v_dev = v_smooth - v_base
    h_grad = np.diff(h_smooth, prepend=h_smooth[0])
    v_grad = np.diff(v_smooth, prepend=v_smooth[0])
    return (
        np.abs(h_dev) / _robust_scale(h_dev)
        + np.abs(v_dev) / _robust_scale(v_dev)
        + 0.35 * np.abs(h_grad) / _robust_scale(h_grad)
        + 0.35 * np.abs(v_grad) / _robust_scale(v_grad)
    ).astype(np.float32)


def extract_cycle_segments(
    signal_pair: np.ndarray,
    sample_rate_hz: int,
    cycle_duration_sec: float = 4.0,
) -> list[np.ndarray]:
    cycle_samples = max(1, int(round(sample_rate_hz * cycle_duration_sec)))

    if len(signal_pair) < cycle_samples:
        return [_resample_pair(signal_pair, target_length=cycle_samples)]

    estimated_cycles = max(1, int(round(len(signal_pair) / float(cycle_samples))))
    usable_length = min(len(signal_pair), estimated_cycles * cycle_samples)
    if usable_length < cycle_samples:
        usable_length = cycle_samples
        estimated_cycles = 1

    offset = max(0, int(round((len(signal_pair) - usable_length) / 2.0)))
    windows = []
    for cycle_index in range(estimated_cycles):
        cycle_start = offset + cycle_index * cycle_samples
        cycle_end = min(len(signal_pair), cycle_start + cycle_samples)
        if cycle_end - cycle_start < max(1, cycle_samples // 2):
            continue
        window = signal_pair[cycle_start:cycle_end]
        if len(window) < cycle_samples:
            window = _resample_pair(window, target_length=cycle_samples)
        windows.append(window.astype(np.float32, copy=True))

    if not windows:
        windows.append(_resample_pair(signal_pair, target_length=cycle_samples))
    return windows


def align_cycle_baseline(
    cycle: np.ndarray,
    sample_rate_hz: int,
    baseline_ms: int,
) -> np.ndarray:
    array = np.asarray(cycle, dtype=np.float32)
    baseline_samples = max(1, min(len(array), int(round(sample_rate_hz * baseline_ms / 1000.0))))
    aligned = []
    for channel in range(array.shape[1]):
        signal = array[:, channel]
        baseline = float(np.median(signal[:baseline_samples]))
        aligned.append((signal - baseline).astype(np.float32))
    return np.column_stack(aligned).astype(np.float32)


def extract_cycle_action_windows(
    signal_pair: np.ndarray,
    sample_rate_hz: int,
    cycle_duration_sec: float = 4.0,
    action_phase_start_sec: float = 1.0,
    action_phase_duration_sec: float = 1.0,
    window_duration_sec: float | None = None,
    window_center_offset_ms: int = 250,
    cycle_baseline_ms: int = 0,
    stride_ms: int = 0,
    max_windows_per_cycle: int = 1,
) -> list[np.ndarray]:
    cycle_windows = extract_cycle_segments(
        signal_pair,
        sample_rate_hz=sample_rate_hz,
        cycle_duration_sec=cycle_duration_sec,
    )
    action_start = max(0, int(round(sample_rate_hz * action_phase_start_sec)))
    action_length = max(1, int(round(sample_rate_hz * action_phase_duration_sec)))
    window_length = max(1, int(round(sample_rate_hz * (window_duration_sec or action_phase_duration_sec))))
    center_offset = int(round(sample_rate_hz * window_center_offset_ms / 1000.0))
    action_center = action_start + action_length // 2 + center_offset
    stride_samples = max(1, int(round(sample_rate_hz * stride_ms / 1000.0))) if stride_ms > 0 else window_length

    windows = []
    for cycle in cycle_windows:
        aligned_cycle = cycle.astype(np.float32, copy=True)
        if cycle_baseline_ms > 0:
            aligned_cycle = align_cycle_baseline(
                cycle,
                sample_rate_hz=sample_rate_hz,
                baseline_ms=cycle_baseline_ms,
        )
        if len(aligned_cycle) < action_start + action_length:
            windows.append(_resample_pair(aligned_cycle, target_length=window_length))
            continue
        base_start = action_center - window_length // 2
        base_start = max(0, base_start)
        base_end = min(len(aligned_cycle), base_start + window_length)
        base_start = max(0, base_end - window_length)

        candidate_starts: list[int] = [int(base_start)]
        max_start = max(0, len(aligned_cycle) - window_length)
        step = 1
        while len(candidate_starts) < max(1, max_windows_per_cycle):
            added = False
            for direction in (-1, 1):
                candidate = base_start + direction * step * stride_samples
                candidate = min(max(0, candidate), max_start)
                if candidate not in candidate_starts:
                    candidate_starts.append(int(candidate))
                    added = True
                    if len(candidate_starts) >= max(1, max_windows_per_cycle):
                        break
            if not added:
                break
            step += 1

        for start in sorted(candidate_starts):
            end = min(len(aligned_cycle), start + window_length)
            start = max(0, end - window_length)
            window = aligned_cycle[start:end]
            if len(window) < window_length:
                window = _resample_pair(window, target_length=window_length)
            windows.append(window.astype(np.float32, copy=True))
    return windows


@dataclass
class RecordingSample:
    action: str
    subject_id: int
    record_id: int
    sample_rate_hz: int
    ch1_path: Path
    ch2_path: Path
    signal_pair: np.ndarray

    @property
    def record_key(self) -> str:
        return f"{self.action}_s{self.subject_id}_r{self.record_id}_{self.sample_rate_hz}Hz"


def load_recordings(data_dir: str | Path) -> list[RecordingSample]:
    base = Path(data_dir)
    grouped: dict[tuple[str, int, int, int], dict[int, Path]] = defaultdict(dict)
    for path in sorted(base.iterdir()):
        if not path.is_file():
            continue
        match = RECORD_PATTERN.match(path.name)
        if not match:
            continue
        channel, action, subject_id, record_id, sample_rate = match.groups()
        key = (action.lower(), int(subject_id), int(record_id), int(sample_rate))
        grouped[key][int(channel)] = path

    recordings = []
    for (action, subject_id, record_id, sample_rate), channels in sorted(grouped.items()):
        if 1 not in channels or 2 not in channels:
            continue
        ch1 = _read_signal(channels[1])
        ch2 = _read_signal(channels[2])
        if len(ch1) != len(ch2):
            raise ValueError(f"Mismatched channel lengths for {channels[1].name} and {channels[2].name}")
        signal_pair = np.column_stack([ch1, ch2]).astype(np.float32)
        recordings.append(
            RecordingSample(
                action=action,
                subject_id=subject_id,
                record_id=record_id,
                sample_rate_hz=sample_rate,
                ch1_path=channels[1],
                ch2_path=channels[2],
                signal_pair=signal_pair,
            )
        )
    if not recordings:
        raise ValueError(f"No paired CH1/CH2 recordings found in {base}")
    return recordings


def split_recordings(
    recordings: list[RecordingSample],
    seed: int = 42,
) -> tuple[list[RecordingSample], list[RecordingSample], list[RecordingSample]]:
    labels = [record.action for record in recordings]
    train_records, temp_records = train_test_split(
        recordings,
        test_size=0.4,
        random_state=seed,
        stratify=labels,
    )
    temp_labels = [record.action for record in temp_records]
    val_records, test_records = train_test_split(
        temp_records,
        test_size=0.5,
        random_state=seed,
        stratify=temp_labels,
    )
    return train_records, val_records, test_records


def extract_windows_from_recording(
    recording: RecordingSample,
    preprocessing_config: PreprocessingConfig,
    window_ms: int,
    window_center_offset_ms: int,
    action_phase_start_sec: float,
    action_phase_duration_sec: float,
    stride_ms: int,
    max_windows: int,
    min_non_overlap_ratio: float = 0.5,
) -> list[np.ndarray]:
    processed = preprocess_recording(
        recording.signal_pair,
        sample_rate_hz=recording.sample_rate_hz,
        preprocessing_config=preprocessing_config,
    )
    del min_non_overlap_ratio

    action_windows = extract_cycle_action_windows(
        processed,
        sample_rate_hz=preprocessing_config.target_sample_rate_hz,
        cycle_duration_sec=4.0,
        action_phase_start_sec=action_phase_start_sec,
        action_phase_duration_sec=action_phase_duration_sec,
        window_duration_sec=window_ms / 1000.0,
        window_center_offset_ms=window_center_offset_ms,
        cycle_baseline_ms=preprocessing_config.cycle_baseline_ms,
        stride_ms=stride_ms,
        max_windows_per_cycle=max_windows,
    )
    normalized = [
        normalize_cycle_window(
            window,
            sample_rate_hz=preprocessing_config.target_sample_rate_hz,
            preprocessing_config=preprocessing_config,
        )
        for window in action_windows
    ]
    if max_windows > 0:
        return normalized[:max_windows]
    return normalized


def build_window_dataset(
    recordings: list[RecordingSample],
    label_to_index: dict[str, int],
    preprocessing_config: PreprocessingConfig,
    window_ms: int,
    window_center_offset_ms: int,
    action_phase_start_sec: float,
    action_phase_duration_sec: float,
    stride_ms: int,
    max_windows_per_record: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    windows = []
    labels = []
    record_keys = []
    for record in recordings:
        record_windows = extract_windows_from_recording(
            record,
            preprocessing_config=preprocessing_config,
            window_ms=window_ms,
            window_center_offset_ms=window_center_offset_ms,
            action_phase_start_sec=action_phase_start_sec,
            action_phase_duration_sec=action_phase_duration_sec,
            stride_ms=stride_ms,
            max_windows=max_windows_per_record,
        )
        for window in record_windows:
            windows.append(window.T.astype(np.float32, copy=True))
            labels.append(label_to_index[record.action])
            record_keys.append(record.record_key)
    X = np.stack(windows)
    y = np.asarray(labels, dtype=np.int64)
    return X, y, record_keys


def _apply_time_shift(window: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return window.astype(np.float32, copy=True)
    shifted = np.empty_like(window, dtype=np.float32)
    if shift > 0:
        shifted[:, :shift] = window[:, :1]
        shifted[:, shift:] = window[:, :-shift]
    else:
        shift = abs(shift)
        shifted[:, -shift:] = window[:, -1:]
        shifted[:, :-shift] = window[:, shift:]
    return shifted


def augment_window(
    window: np.ndarray,
    augmentation_config: AugmentationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    if not augmentation_config.enabled:
        return window.astype(np.float32, copy=True)

    augmented = window.astype(np.float32, copy=True)
    length = augmented.shape[1]

    amplitude_range = max(0.0, augmentation_config.amplitude_scale_range)
    if amplitude_range > 0:
        scales = rng.uniform(
            1.0 - amplitude_range,
            1.0 + amplitude_range,
            size=(augmented.shape[0], 1),
        ).astype(np.float32)
        augmented = augmented * scales

    time_scale_range = max(0.0, augmentation_config.time_scale_range)
    if time_scale_range > 0 and length > 8:
        scale_factor = float(rng.uniform(1.0 - time_scale_range, 1.0 + time_scale_range))
        scaled_length = max(8, int(round(length * scale_factor)))
        scaled_channels = [_resample_1d(channel, scaled_length) for channel in augmented]
        augmented = np.stack(
            [_resample_1d(channel, length) for channel in scaled_channels],
            axis=0,
        ).astype(np.float32)

    shift_ratio = max(0.0, augmentation_config.time_shift_ratio)
    max_shift = min(length // 8, int(round(length * shift_ratio)))
    if max_shift > 0:
        shift = int(rng.integers(-max_shift, max_shift + 1))
        augmented = _apply_time_shift(augmented, shift)

    noise_std = max(0.0, augmentation_config.noise_std)
    if noise_std > 0:
        noise = rng.normal(0.0, noise_std, size=augmented.shape).astype(np.float32)
        augmented = augmented + noise

    return augmented.astype(np.float32)


class WindowDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        augmentation_config: AugmentationConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()
        self.augmentation_config = augmentation_config or AugmentationConfig(enabled=False)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.X[index].numpy()
        if self.augmentation_config.enabled:
            sample = augment_window(sample, self.augmentation_config, self.rng)
            return torch.from_numpy(sample).float(), self.y[index]
        return self.X[index], self.y[index]


class ChannelAttention1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.mlp = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.mlp(self.pool(x))
        return x * weights


class ConvBlock1D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        pool_kernel_size: int = 2,
        use_attention: bool = False,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            ChannelAttention1D(out_channels) if use_attention else nn.Identity(),
            nn.MaxPool1d(kernel_size=pool_kernel_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EOG1DCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock1D(2, 32, kernel_size=7),
            ConvBlock1D(32, 64, kernel_size=5),
            ConvBlock1D(64, 128, kernel_size=5),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class EOGShallowCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock1D(2, 24, kernel_size=9),
            ConvBlock1D(24, 48, kernel_size=7),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.2),
            nn.Linear(48, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class EOGCNNBiLSTM(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock1D(2, 32, kernel_size=7),
            ConvBlock1D(32, 64, kernel_size=5),
        )
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        sequence = features.transpose(1, 2)
        outputs, _ = self.lstm(sequence)
        pooled = outputs.mean(dim=1)
        return self.classifier(pooled)


class TCNResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(out_channels),
        )
        self.shortcut = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        output = self.net(x)
        if output.shape[-1] != residual.shape[-1]:
            min_length = min(output.shape[-1], residual.shape[-1])
            output = output[..., :min_length]
            residual = residual[..., :min_length]
        return self.activation(output + residual)


class EOGTCN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            TCNResidualBlock(2, 32, kernel_size=5, dilation=1),
            TCNResidualBlock(32, 64, kernel_size=5, dilation=2),
            TCNResidualBlock(64, 64, kernel_size=5, dilation=4),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class EOGCNNChannelAttention(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock1D(2, 32, kernel_size=7, use_attention=True),
            ConvBlock1D(32, 64, kernel_size=5, use_attention=True),
            ConvBlock1D(64, 128, kernel_size=5, use_attention=True),
            nn.Conv1d(128, 192, kernel_size=3, padding=1),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
            ChannelAttention1D(192),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(192, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(96, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


MODEL_TYPES = {
    "baseline_cnn": EOG1DCNN,
    "shallow_cnn": EOGShallowCNN,
    "cnn_bilstm": EOGCNNBiLSTM,
    "tcn": EOGTCN,
    "cnn_channel_attention": EOGCNNChannelAttention,
}


def build_model(model_type: str, num_classes: int) -> nn.Module:
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unsupported model_type={model_type}. Expected one of {sorted(MODEL_TYPES)}")
    return MODEL_TYPES[model_type](num_classes=num_classes)


def _class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    logits_list = []
    labels_list = []
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            total_loss += float(loss.item()) * len(y_batch)
            logits_list.append(logits.cpu().numpy())
            labels_list.append(y_batch.cpu().numpy())
    logits = np.concatenate(logits_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    return total_loss / max(1, len(labels)), logits, labels


def _logits_to_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
) -> dict[str, object]:
    predictions = np.argmax(logits, axis=1)
    report = classification_report(
        labels,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=list(range(len(class_names)))).tolist()
    return {
        "accuracy": float(np.mean(predictions == labels)),
        "classification_report": report,
        "confusion_matrix": {
            "labels": class_names,
            "matrix": matrix,
        },
    }


def recording_level_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    record_keys: list[str],
    class_names: list[str],
) -> dict[str, object]:
    by_record: dict[str, dict[str, list[np.ndarray] | int]] = {}
    for record_key, label, logit in zip(record_keys, labels, logits):
        bucket = by_record.setdefault(record_key, {"logits": [], "label": int(label)})
        bucket["logits"].append(logit)
    record_logits = []
    record_labels = []
    for bucket in by_record.values():
        averaged = np.mean(np.stack(bucket["logits"]), axis=0)
        record_logits.append(averaged)
        record_labels.append(int(bucket["label"]))
    return _logits_to_metrics(np.stack(record_logits), np.asarray(record_labels), class_names)


def save_confusion_matrix_figure(
    matrix: list[list[int]],
    labels: list[str],
    output_path: Path,
    title: str,
) -> None:
    array = np.asarray(matrix, dtype=np.float32)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(array, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    for row in range(array.shape[0]):
        for col in range(array.shape[1]):
            value = int(array[row, col])
            ax.text(
                col,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > array.max() * 0.5 else "black",
            )

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_training_curves(history: list[dict[str, float]], output_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_accuracy = [row["train_accuracy"] for row in history]
    val_accuracy = [row["val_accuracy"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="o", label="Validation Loss")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_accuracy, marker="o", label="Train Accuracy")
    axes[1].plot(epochs, val_accuracy, marker="o", label="Validation Accuracy")
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_classification_summary_csv(
    metrics_by_split: dict[str, dict[str, object]],
    labels: list[str],
    output_path: Path,
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "label", "precision", "recall", "f1_score", "support"])
        for split_name, metrics in metrics_by_split.items():
            report = metrics["classification_report"]
            for label in labels:
                row = report.get(label, {})
                writer.writerow(
                    [
                        split_name,
                        label,
                        row.get("precision", 0.0),
                        row.get("recall", 0.0),
                        row.get("f1-score", 0.0),
                        row.get("support", 0.0),
                    ]
                )


def save_report_summary(
    metrics: dict[str, object],
    output_path: Path,
) -> None:
    dataset = metrics["dataset"]
    training = metrics["training"]
    test_window = metrics["test_window"]
    test_recording = metrics["test_recording"]
    lines = [
        "EOG 1D CNN Report Summary",
        "",
        f"Recording count: {dataset['recording_count']}",
        f"Recording label counts: {dataset['recording_label_counts']}",
        f"Train/Val/Test recordings: {dataset['split_recordings']}",
        f"Train/Val/Test windows: {dataset['window_count']}",
        "",
        f"Best epoch: {training['best_epoch']}",
        f"Best validation loss: {training['best_val_loss']:.6f}",
        f"Test window accuracy: {test_window['accuracy']:.4f}",
        f"Test recording accuracy: {test_recording['accuracy']:.4f}",
        "",
        "Per-class test window metrics:",
    ]
    report = test_window["classification_report"]
    for label, row in report.items():
        if not isinstance(row, dict):
            continue
        lines.append(
            f"- {label}: precision={row['precision']:.4f}, "
            f"recall={row['recall']:.4f}, f1={row['f1-score']:.4f}, support={int(row['support'])}"
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def train_cnn_model(
    data_dir: str | Path,
    output_dir: str | Path,
    model_type: str = "baseline_cnn",
    exclude_labels: tuple[str, ...] = (),
    seed: int = 42,
    target_sample_rate_hz: int = 500,
    bandpass_low_hz: float = 0.0,
    bandpass_high_hz: float = 0.0,
    filter_order: int = 4,
    drift_window_ms: int = 600,
    cycle_baseline_ms: int = 0,
    clip_sigma: float = 0.0,
    augmentation_noise_std: float = 0.0,
    augmentation_amplitude_scale_range: float = 0.0,
    augmentation_time_shift_ratio: float = 0.0,
    augmentation_time_scale_range: float = 0.0,
    window_ms: int = 1500,
    window_center_offset_ms: int = 250,
    action_phase_start_sec: float = 1.0,
    action_phase_duration_sec: float = 1.0,
    stride_ms: int = 200,
    max_windows_per_record: int = 24,
    batch_size: int = 32,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 5,
) -> dict[str, object]:
    set_seed(seed)
    recordings = load_recordings(data_dir)
    excluded = {label.lower() for label in exclude_labels}
    if excluded:
        recordings = [record for record in recordings if record.action not in excluded]
    if not recordings:
        raise ValueError("No recordings remain after applying exclude_labels.")
    actions = sorted({record.action for record in recordings})
    label_to_index = {label: idx for idx, label in enumerate(actions)}
    index_to_label = {idx: label for label, idx in label_to_index.items()}
    preprocessing_config = PreprocessingConfig(
        target_sample_rate_hz=target_sample_rate_hz,
        bandpass_low_hz=bandpass_low_hz,
        bandpass_high_hz=bandpass_high_hz,
        filter_order=filter_order,
        drift_window_ms=drift_window_ms,
        cycle_baseline_ms=cycle_baseline_ms,
        clip_sigma=clip_sigma,
    )
    augmentation_config = AugmentationConfig(
        enabled=any(
            value > 0
            for value in (
                augmentation_noise_std,
                augmentation_amplitude_scale_range,
                augmentation_time_shift_ratio,
                augmentation_time_scale_range,
            )
        ),
        noise_std=augmentation_noise_std,
        amplitude_scale_range=augmentation_amplitude_scale_range,
        time_shift_ratio=augmentation_time_shift_ratio,
        time_scale_range=augmentation_time_scale_range,
    )
    train_records, val_records, test_records = split_recordings(recordings, seed=seed)

    X_train, y_train, train_keys = build_window_dataset(
        train_records,
        label_to_index=label_to_index,
        preprocessing_config=preprocessing_config,
        window_ms=window_ms,
        window_center_offset_ms=window_center_offset_ms,
        action_phase_start_sec=action_phase_start_sec,
        action_phase_duration_sec=action_phase_duration_sec,
        stride_ms=stride_ms,
        max_windows_per_record=max_windows_per_record,
    )
    X_val, y_val, val_keys = build_window_dataset(
        val_records,
        label_to_index=label_to_index,
        preprocessing_config=preprocessing_config,
        window_ms=window_ms,
        window_center_offset_ms=window_center_offset_ms,
        action_phase_start_sec=action_phase_start_sec,
        action_phase_duration_sec=action_phase_duration_sec,
        stride_ms=stride_ms,
        max_windows_per_record=max_windows_per_record,
    )
    X_test, y_test, test_keys = build_window_dataset(
        test_records,
        label_to_index=label_to_index,
        preprocessing_config=preprocessing_config,
        window_ms=window_ms,
        window_center_offset_ms=window_center_offset_ms,
        action_phase_start_sec=action_phase_start_sec,
        action_phase_duration_sec=action_phase_duration_sec,
        stride_ms=stride_ms,
        max_windows_per_record=max_windows_per_record,
    )

    train_loader = DataLoader(
        WindowDataset(X_train, y_train, augmentation_config=augmentation_config, seed=seed),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        WindowDataset(X_val, y_val, augmentation_config=AugmentationConfig(enabled=False), seed=seed),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        WindowDataset(X_test, y_test, augmentation_config=AugmentationConfig(enabled=False), seed=seed),
        batch_size=batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_type=model_type, num_classes=len(actions)).to(device)
    class_weights = _class_weights(y_train, num_classes=len(actions)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    best_state = None
    best_val_loss = math.inf
    best_epoch = -1
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        seen = 0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(y_batch)
            predictions = torch.argmax(logits, dim=1)
            running_correct += int((predictions == y_batch).sum().item())
            seen += len(y_batch)

        train_loss = running_loss / max(1, seen)
        train_accuracy = running_correct / max(1, seen)
        val_loss, val_logits, val_labels = _evaluate_loader(model, val_loader, device)
        val_metrics = _logits_to_metrics(val_logits, val_labels, actions)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_metrics["accuracy"],
            }
        )
        print(
            f"Epoch {epoch:02d} "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model state.")

    model.load_state_dict(best_state)
    val_loss, val_logits, val_labels = _evaluate_loader(model, val_loader, device)
    test_loss, test_logits, test_labels = _evaluate_loader(model, test_loader, device)

    validation_window_metrics = _logits_to_metrics(val_logits, val_labels, actions)
    test_window_metrics = _logits_to_metrics(test_logits, test_labels, actions)
    validation_record_metrics = recording_level_metrics(val_logits, val_labels, val_keys, actions)
    test_record_metrics = recording_level_metrics(test_logits, test_labels, test_keys, actions)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model_path = output_path / "eog_1dcnn.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "label_to_index": label_to_index,
            "index_to_label": index_to_label,
            "config": {
                "model_type": model_type,
                "target_sample_rate_hz": target_sample_rate_hz,
                "window_ms": window_ms,
                "window_center_offset_ms": window_center_offset_ms,
                "action_phase_start_sec": action_phase_start_sec,
                "action_phase_duration_sec": action_phase_duration_sec,
                "stride_ms": stride_ms,
                "max_windows_per_record": max_windows_per_record,
                "preprocessing": preprocessing_config.to_dict(),
                "augmentation": augmentation_config.to_dict(),
            },
        },
        model_path,
    )

    metrics = {
        "dataset": {
            "recording_count": len(recordings),
            "recording_label_counts": dict(Counter(record.action for record in recordings)),
            "split_recordings": {
                "train": len(train_records),
                "validation": len(val_records),
                "test": len(test_records),
            },
            "window_count": {
                "train": len(y_train),
                "validation": len(y_val),
                "test": len(y_test),
            },
            "window_shape": [int(X_train.shape[1]), int(X_train.shape[2])],
        },
        "config": {
            "model_type": model_type,
            "seed": seed,
            "target_sample_rate_hz": target_sample_rate_hz,
            "window_ms": window_ms,
            "window_center_offset_ms": window_center_offset_ms,
            "action_phase_start_sec": action_phase_start_sec,
            "action_phase_duration_sec": action_phase_duration_sec,
            "stride_ms": stride_ms,
            "max_windows_per_record": max_windows_per_record,
            "preprocessing": preprocessing_config.to_dict(),
            "augmentation": augmentation_config.to_dict(),
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "patience": patience,
        },
        "training": {
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "history": history,
        },
        "validation_window": {
            "loss": val_loss,
            **validation_window_metrics,
        },
        "test_window": {
            "loss": test_loss,
            **test_window_metrics,
        },
        "validation_recording": validation_record_metrics,
        "test_recording": test_record_metrics,
    }

    (output_path / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report_dir = output_path / "report_assets"
    report_dir.mkdir(parents=True, exist_ok=True)
    save_training_curves(history, report_dir / "training_curves.png")
    save_confusion_matrix_figure(
        validation_window_metrics["confusion_matrix"]["matrix"],
        validation_window_metrics["confusion_matrix"]["labels"],
        report_dir / "validation_window_confusion_matrix.png",
        "Validation Window Confusion Matrix",
    )
    save_confusion_matrix_figure(
        test_window_metrics["confusion_matrix"]["matrix"],
        test_window_metrics["confusion_matrix"]["labels"],
        report_dir / "test_window_confusion_matrix.png",
        "Test Window Confusion Matrix",
    )
    save_confusion_matrix_figure(
        validation_record_metrics["confusion_matrix"]["matrix"],
        validation_record_metrics["confusion_matrix"]["labels"],
        report_dir / "validation_recording_confusion_matrix.png",
        "Validation Recording Confusion Matrix",
    )
    save_confusion_matrix_figure(
        test_record_metrics["confusion_matrix"]["matrix"],
        test_record_metrics["confusion_matrix"]["labels"],
        report_dir / "test_recording_confusion_matrix.png",
        "Test Recording Confusion Matrix",
    )
    save_classification_summary_csv(
        {
            "validation_window": validation_window_metrics,
            "test_window": test_window_metrics,
            "validation_recording": validation_record_metrics,
            "test_recording": test_record_metrics,
        },
        actions,
        report_dir / "classification_summary.csv",
    )
    save_report_summary(metrics, report_dir / "report_summary.txt")

    print(
        "Best epoch",
        best_epoch,
        "test_window_acc",
        f"{test_window_metrics['accuracy']:.4f}",
        "test_record_acc",
        f"{test_record_metrics['accuracy']:.4f}",
    )
    print(f"Saved model to {model_path}")
    return metrics
