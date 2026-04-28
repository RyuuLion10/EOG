from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import math

import numpy as np
import tensorflow as tf

from eog_cnn import (
    AugmentationConfig,
    PreprocessingConfig,
    _logits_to_metrics,
    augment_window,
    build_window_dataset,
    load_recordings,
    recording_level_metrics,
    save_classification_summary_csv,
    save_confusion_matrix_figure,
    save_report_summary,
    save_training_curves,
    split_recordings,
)


def set_seed(seed: int) -> None:
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def _class_weights(y: np.ndarray, num_classes: int, power: float = 1.0) -> dict[int, float]:
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    if power != 1.0:
        weights = np.power(weights, power)
    weights = weights / weights.mean()
    return {int(index): float(value) for index, value in enumerate(weights)}


class WindowSequence(tf.keras.utils.Sequence):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        augmentation_config: AugmentationConfig | None = None,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.augmentation_config = augmentation_config or AugmentationConfig(enabled=False)
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(self.y), dtype=np.int64)
        self.on_epoch_end()

    def __len__(self) -> int:
        return int(math.ceil(len(self.indices) / float(self.batch_size)))

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        start = index * self.batch_size
        end = min(len(self.indices), start + self.batch_size)
        batch_indices = self.indices[start:end]
        batch_x = self.X[batch_indices].copy()
        batch_y = self.y[batch_indices]

        if self.augmentation_config.enabled:
            for sample_index in range(len(batch_x)):
                batch_x[sample_index] = augment_window(
                    batch_x[sample_index],
                    self.augmentation_config,
                    self.rng,
                )

        batch_x = np.transpose(batch_x, (0, 2, 1)).astype(np.float32)
        return batch_x, batch_y

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)


def _pytorch_l2_regularizer(weight_decay: float) -> tf.keras.regularizers.Regularizer | None:
    if weight_decay <= 0.0:
        return None
    return tf.keras.regularizers.L2(weight_decay / 2.0)


@tf.keras.utils.register_keras_serializable(package="eog")
class PyTorchKaimingUniform(tf.keras.initializers.Initializer):
    def __init__(self, a: float = math.sqrt(5.0)) -> None:
        self.a = float(a)

    def __call__(self, shape: tuple[int, ...], dtype: tf.dtypes.DType | None = None) -> tf.Tensor:
        dtype = dtype or tf.float32
        if len(shape) < 1:
            raise ValueError(f"Expected a weight shape with rank >= 1, got {shape}")

        if len(shape) == 3:
            kernel_size, in_channels, _ = shape
            fan_in = int(kernel_size) * int(in_channels)
        elif len(shape) == 2:
            fan_in = int(shape[0])
        else:
            receptive_field = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
            fan_in = receptive_field

        gain = math.sqrt(2.0 / (1.0 + self.a ** 2))
        std = gain / math.sqrt(float(max(1, fan_in)))
        bound = math.sqrt(3.0) * std
        return tf.random.uniform(shape, minval=-bound, maxval=bound, dtype=dtype)

    def get_config(self) -> dict[str, float]:
        return {"a": self.a}


def _pytorch_bias_initializer(fan_in: int) -> tf.keras.initializers.Initializer:
    bound = 1.0 / math.sqrt(float(max(1, fan_in)))
    return tf.keras.initializers.RandomUniform(minval=-bound, maxval=bound)


def _conv1d_layer(
    filters: int,
    kernel_size: int,
    in_channels: int,
    weight_decay: float,
) -> tf.keras.layers.Layer:
    fan_in = in_channels * kernel_size
    regularizer = _pytorch_l2_regularizer(weight_decay)
    return tf.keras.layers.Conv1D(
        filters,
        kernel_size=kernel_size,
        padding="same",
        use_bias=True,
        kernel_initializer=PyTorchKaimingUniform(),
        bias_initializer=_pytorch_bias_initializer(fan_in),
        kernel_regularizer=regularizer,
        bias_regularizer=regularizer,
    )


def _dense_layer(
    units: int,
    input_units: int,
    weight_decay: float,
    activation: str | None = None,
    name: str | None = None,
) -> tf.keras.layers.Layer:
    regularizer = _pytorch_l2_regularizer(weight_decay)
    return tf.keras.layers.Dense(
        units,
        activation=activation,
        name=name,
        kernel_initializer=PyTorchKaimingUniform(),
        bias_initializer=_pytorch_bias_initializer(input_units),
        kernel_regularizer=regularizer,
        bias_regularizer=regularizer,
    )


def _batch_norm_layer(weight_decay: float) -> tf.keras.layers.Layer:
    regularizer = _pytorch_l2_regularizer(weight_decay)
    return tf.keras.layers.BatchNormalization(
        momentum=0.9,
        epsilon=1e-5,
        gamma_regularizer=regularizer,
        beta_regularizer=regularizer,
    )


def build_baseline_cnn(input_length: int, num_classes: int, weight_decay: float) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(input_length, 2), name="eog_input")

    x = _conv1d_layer(32, kernel_size=7, in_channels=2, weight_decay=weight_decay)(inputs)
    x = _batch_norm_layer(weight_decay)(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)

    x = _conv1d_layer(64, kernel_size=5, in_channels=32, weight_decay=weight_decay)(x)
    x = _batch_norm_layer(weight_decay)(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)

    x = _conv1d_layer(128, kernel_size=5, in_channels=64, weight_decay=weight_decay)(x)
    x = _batch_norm_layer(weight_decay)(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)

    x = _conv1d_layer(256, kernel_size=3, in_channels=128, weight_decay=weight_decay)(x)
    x = _batch_norm_layer(weight_decay)(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)

    x = tf.keras.layers.Dropout(0.3)(x)
    x = _dense_layer(128, input_units=256, weight_decay=weight_decay, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = _dense_layer(
        num_classes,
        input_units=128,
        weight_decay=weight_decay,
        activation=None,
        name="logits",
    )(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="eog_baseline_cnn")


def _predict_logits(model: tf.keras.Model, X: np.ndarray, batch_size: int) -> np.ndarray:
    X_channels_last = np.transpose(np.asarray(X, dtype=np.float32), (0, 2, 1))
    predictions = model.predict(X_channels_last, batch_size=batch_size, verbose=0)
    return np.asarray(predictions, dtype=np.float32)


def train_cnn_model_tf(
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
    class_weight_power: float = 1.0,
) -> dict[str, object]:
    if model_type != "baseline_cnn":
        raise ValueError(
            "TensorFlow training path currently supports baseline_cnn only. "
            f"Received model_type={model_type}."
        )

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

    model = build_baseline_cnn(
        input_length=int(X_train.shape[2]),
        num_classes=len(actions),
        weight_decay=weight_decay,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-8,
            amsgrad=False,
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    train_sequence = WindowSequence(
        X_train,
        y_train,
        batch_size=batch_size,
        augmentation_config=augmentation_config,
        shuffle=True,
        seed=seed,
    )
    val_x = np.transpose(X_val.astype(np.float32), (0, 2, 1))
    test_x = np.transpose(X_test.astype(np.float32), (0, 2, 1))

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        )
    ]

    fit_history = model.fit(
        train_sequence,
        validation_data=(val_x, y_val),
        epochs=epochs,
        class_weight=_class_weights(
            y_train,
            num_classes=len(actions),
            power=class_weight_power,
        ),
        verbose=2,
        callbacks=callbacks,
    )

    history = []
    losses = fit_history.history.get("loss", [])
    accuracies = fit_history.history.get("accuracy", [])
    val_losses = fit_history.history.get("val_loss", [])
    val_accuracies = fit_history.history.get("val_accuracy", [])
    for index in range(len(losses)):
        history.append(
            {
                "epoch": index + 1,
                "train_loss": float(losses[index]),
                "train_accuracy": float(accuracies[index]),
                "val_loss": float(val_losses[index]),
                "val_accuracy": float(val_accuracies[index]),
            }
        )

    best_epoch_index = int(np.argmin(val_losses))
    best_epoch = best_epoch_index + 1
    best_val_loss = float(val_losses[best_epoch_index])

    val_logits = _predict_logits(model, X_val, batch_size=batch_size)
    test_logits = _predict_logits(model, X_test, batch_size=batch_size)
    val_loss, _ = model.evaluate(val_x, y_val, batch_size=batch_size, verbose=0)
    test_loss, _ = model.evaluate(test_x, y_test, batch_size=batch_size, verbose=0)

    validation_window_metrics = _logits_to_metrics(val_logits, y_val, actions)
    test_window_metrics = _logits_to_metrics(test_logits, y_test, actions)
    validation_record_metrics = recording_level_metrics(val_logits, y_val, val_keys, actions)
    test_record_metrics = recording_level_metrics(test_logits, y_test, test_keys, actions)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model_path = output_path / "eog_1dcnn.keras"
    model.save(model_path)

    metadata = {
        "backend": "tensorflow",
        "model_path": str(model_path),
        "label_to_index": label_to_index,
        "index_to_label": {str(idx): label for idx, label in index_to_label.items()},
        "config": {
            "backend": "tensorflow",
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
            "input_shape": [1, int(X_train.shape[2]), int(X_train.shape[1])],
        },
    }
    (output_path / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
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
            "backend": "tensorflow",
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
            "class_weight_power": class_weight_power,
        },
        "training": {
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "history": history,
        },
        "validation_window": {
            "loss": float(val_loss),
            **validation_window_metrics,
        },
        "test_window": {
            "loss": float(test_loss),
            **test_window_metrics,
        },
        "validation_recording": validation_record_metrics,
        "test_recording": test_record_metrics,
    }

    (output_path / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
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
