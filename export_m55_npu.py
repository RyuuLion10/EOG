from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch

from eog_cnn import PreprocessingConfig, build_window_dataset, load_recordings
from eog_cnn_tf import PyTorchKaimingUniform


class StaticBaselineCNNModule(tf.Module):
    def __init__(self, input_length: int, weights: dict[str, np.ndarray]) -> None:
        super().__init__()
        self.input_length = input_length
        self.conv1_w = tf.constant(weights["conv1_w"], dtype=tf.float32)
        self.conv1_b = tf.constant(weights["conv1_b"], dtype=tf.float32)
        self.conv2_w = tf.constant(weights["conv2_w"], dtype=tf.float32)
        self.conv2_b = tf.constant(weights["conv2_b"], dtype=tf.float32)
        self.conv3_w = tf.constant(weights["conv3_w"], dtype=tf.float32)
        self.conv3_b = tf.constant(weights["conv3_b"], dtype=tf.float32)
        self.conv4_w = tf.constant(weights["conv4_w"], dtype=tf.float32)
        self.conv4_b = tf.constant(weights["conv4_b"], dtype=tf.float32)
        self.fc1_w = tf.constant(weights["fc1_w"], dtype=tf.float32)
        self.fc1_b = tf.constant(weights["fc1_b"], dtype=tf.float32)
        self.fc2_w = tf.constant(weights["fc2_w"], dtype=tf.float32)
        self.fc2_b = tf.constant(weights["fc2_b"], dtype=tf.float32)

    def __call__(self, x: tf.Tensor) -> tf.Tensor:
        x = tf.nn.conv1d(x, filters=self.conv1_w, stride=1, padding="SAME")
        x = tf.nn.bias_add(x, self.conv1_b)
        x = tf.nn.relu(x)
        x = tf.nn.max_pool1d(x, ksize=2, strides=2, padding="VALID")

        x = tf.nn.conv1d(x, filters=self.conv2_w, stride=1, padding="SAME")
        x = tf.nn.bias_add(x, self.conv2_b)
        x = tf.nn.relu(x)
        x = tf.nn.max_pool1d(x, ksize=2, strides=2, padding="VALID")

        x = tf.nn.conv1d(x, filters=self.conv3_w, stride=1, padding="SAME")
        x = tf.nn.bias_add(x, self.conv3_b)
        x = tf.nn.relu(x)
        x = tf.nn.max_pool1d(x, ksize=2, strides=2, padding="VALID")

        x = tf.nn.conv1d(x, filters=self.conv4_w, stride=1, padding="SAME")
        x = tf.nn.bias_add(x, self.conv4_b)
        x = tf.nn.relu(x)

        x = tf.reduce_mean(x, axis=1)
        x = tf.matmul(x, self.fc1_w)
        x = tf.nn.bias_add(x, self.fc1_b)
        x = tf.nn.relu(x)
        x = tf.matmul(x, self.fc2_w)
        x = tf.nn.bias_add(x, self.fc2_b)
        return x


def _torch_conv_to_keras(weight: torch.Tensor, bias: torch.Tensor) -> list[np.ndarray]:
    keras_weight = weight.detach().cpu().numpy().transpose(2, 1, 0)
    keras_bias = bias.detach().cpu().numpy()
    return [keras_weight.astype(np.float32), keras_bias.astype(np.float32)]


def _torch_linear_to_keras(weight: torch.Tensor, bias: torch.Tensor) -> list[np.ndarray]:
    keras_weight = weight.detach().cpu().numpy().transpose(1, 0)
    keras_bias = bias.detach().cpu().numpy()
    return [keras_weight.astype(np.float32), keras_bias.astype(np.float32)]


def _fold_conv_batch_norm(
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    bn_weight: torch.Tensor,
    bn_bias: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    conv_weight_np = conv_weight.detach().cpu().numpy().astype(np.float32)
    conv_bias_np = conv_bias.detach().cpu().numpy().astype(np.float32)
    bn_weight_np = bn_weight.detach().cpu().numpy().astype(np.float32)
    bn_bias_np = bn_bias.detach().cpu().numpy().astype(np.float32)
    running_mean_np = running_mean.detach().cpu().numpy().astype(np.float32)
    running_var_np = running_var.detach().cpu().numpy().astype(np.float32)

    scale = bn_weight_np / np.sqrt(running_var_np + eps)
    folded_weight = conv_weight_np * scale[:, np.newaxis, np.newaxis]
    folded_bias = bn_bias_np + (conv_bias_np - running_mean_np) * scale
    return folded_weight, folded_bias


def load_tensorflow_training_bundle(
    checkpoint_path: Path,
) -> tuple[tf.keras.Model, dict[int, str], dict[str, object]]:
    if checkpoint_path.is_dir():
        model_path = checkpoint_path / "eog_1dcnn.keras"
        if not model_path.exists():
            raise FileNotFoundError(f"TensorFlow model not found: {model_path}")
        metadata_path = checkpoint_path / "training_metadata.json"
    else:
        model_path = checkpoint_path
        metadata_path = checkpoint_path.with_name("training_metadata.json")

    if not model_path.exists():
        raise FileNotFoundError(f"TensorFlow model not found: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"TensorFlow metadata not found: {metadata_path}")

    model = tf.keras.models.load_model(
        model_path,
        compile=False,
        custom_objects={"PyTorchKaimingUniform": PyTorchKaimingUniform},
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    raw_index_to_label = metadata["index_to_label"]
    index_to_label = {int(k): str(v) for k, v in raw_index_to_label.items()}
    config = dict(metadata["config"])
    config["backend"] = "tensorflow"
    return model, index_to_label, config


def build_export_module_from_checkpoint(
    checkpoint: dict[str, object],
) -> tuple[tf.Module, dict[int, str], dict[str, object]]:
    config = checkpoint.get("config", {})
    model_type = str(config.get("model_type", "baseline_cnn"))
    if model_type != "baseline_cnn":
        raise ValueError(f"export_m55_npu.py currently supports baseline_cnn only, got {model_type}")

    raw_index_to_label = checkpoint["index_to_label"]
    index_to_label = {int(k): str(v) for k, v in raw_index_to_label.items()}
    state = checkpoint["model_state_dict"]
    window_ms = int(config.get("window_ms", 1500))
    target_sample_rate_hz = int(config.get("target_sample_rate_hz", 500))
    input_length = int(round(target_sample_rate_hz * window_ms / 1000.0))

    weights: dict[str, np.ndarray] = {}

    conv1_weight, conv1_bias = _fold_conv_batch_norm(
        state["features.0.block.0.weight"],
        state["features.0.block.0.bias"],
        state["features.0.block.1.weight"],
        state["features.0.block.1.bias"],
        state["features.0.block.1.running_mean"],
        state["features.0.block.1.running_var"],
    )
    weights["conv1_w"], weights["conv1_b"] = _torch_conv_to_keras(torch.from_numpy(conv1_weight), torch.from_numpy(conv1_bias))

    conv2_weight, conv2_bias = _fold_conv_batch_norm(
        state["features.1.block.0.weight"],
        state["features.1.block.0.bias"],
        state["features.1.block.1.weight"],
        state["features.1.block.1.bias"],
        state["features.1.block.1.running_mean"],
        state["features.1.block.1.running_var"],
    )
    weights["conv2_w"], weights["conv2_b"] = _torch_conv_to_keras(torch.from_numpy(conv2_weight), torch.from_numpy(conv2_bias))

    conv3_weight, conv3_bias = _fold_conv_batch_norm(
        state["features.2.block.0.weight"],
        state["features.2.block.0.bias"],
        state["features.2.block.1.weight"],
        state["features.2.block.1.bias"],
        state["features.2.block.1.running_mean"],
        state["features.2.block.1.running_var"],
    )
    weights["conv3_w"], weights["conv3_b"] = _torch_conv_to_keras(torch.from_numpy(conv3_weight), torch.from_numpy(conv3_bias))

    conv4_weight, conv4_bias = _fold_conv_batch_norm(
        state["features.3.weight"],
        state["features.3.bias"],
        state["features.4.weight"],
        state["features.4.bias"],
        state["features.4.running_mean"],
        state["features.4.running_var"],
    )
    weights["conv4_w"], weights["conv4_b"] = _torch_conv_to_keras(torch.from_numpy(conv4_weight), torch.from_numpy(conv4_bias))
    weights["fc1_w"], weights["fc1_b"] = _torch_linear_to_keras(state["classifier.2.weight"], state["classifier.2.bias"])
    weights["fc2_w"], weights["fc2_b"] = _torch_linear_to_keras(state["classifier.5.weight"], state["classifier.5.bias"])
    module = StaticBaselineCNNModule(input_length=input_length, weights=weights)
    return module, index_to_label, config


def build_representative_windows(
    data_dir: Path,
    config: dict[str, object],
    max_samples: int,
) -> np.ndarray:
    recordings = load_recordings(data_dir)
    actions = sorted({record.action for record in recordings})
    label_to_index = {label: idx for idx, label in enumerate(actions)}
    preprocessing_config = PreprocessingConfig.from_dict(config.get("preprocessing"))
    X, _, _ = build_window_dataset(
        recordings=recordings,
        label_to_index=label_to_index,
        preprocessing_config=preprocessing_config,
        window_ms=int(config.get("window_ms", 1500)),
        window_center_offset_ms=int(config.get("window_center_offset_ms", 250)),
        action_phase_start_sec=float(config.get("action_phase_start_sec", 1.0)),
        action_phase_duration_sec=float(config.get("action_phase_duration_sec", 1.0)),
        stride_ms=int(config.get("stride_ms", 200)),
        max_windows_per_record=int(config.get("max_windows_per_record", 24)),
    )
    X = X.transpose(0, 2, 1).astype(np.float32)
    if len(X) > max_samples:
        X = X[:max_samples]
    return X


def export_tflite_int8(
    model: tf.Module | tf.keras.Model,
    representative_windows: np.ndarray,
) -> bytes:
    input_length = int(representative_windows.shape[1])
    if isinstance(model, tf.keras.Model):
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
    else:
        concrete_fn = tf.function(model.__call__).get_concrete_function(
            tf.TensorSpec(shape=[1, input_length, 2], dtype=tf.float32, name="eog_input")
        )
        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_fn], model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative_dataset() -> object:
        for sample in representative_windows:
            yield [sample[np.newaxis, ...]]

    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def save_c_array(tflite_bytes: bytes, variable_name: str, header_path: Path, source_path: Path) -> None:
    header_path.write_text(
        "\n".join(
            [
                "#pragma once",
                "#include <cstdint>",
                f"extern const unsigned char {variable_name}[];",
                f"extern const unsigned int {variable_name}_len;",
                "",
            ]
        ),
        encoding="utf-8",
    )

    lines = [
        '#include "eog_model_data.h"',
        "",
        f"const unsigned char {variable_name}[] = {{",
    ]
    for index in range(0, len(tflite_bytes), 12):
        chunk = tflite_bytes[index:index + 12]
        formatted = ", ".join(f"0x{byte:02x}" for byte in chunk)
        lines.append(f"  {formatted},")
    lines.append("};")
    lines.append(f"const unsigned int {variable_name}_len = {len(tflite_bytes)};")
    lines.append("")
    source_path.write_text("\n".join(lines), encoding="utf-8")


def write_runner_stub(output_dir: Path, labels: dict[int, str], metadata: dict[str, object]) -> None:
    labels_text = "\n".join([labels[index] for index in sorted(labels)])
    (output_dir / "labels.txt").write_text(labels_text + "\n", encoding="utf-8")

    runner_code = f"""#include <cstdint>
#include <cstdio>
#include "eog_model_data.h"

// Wire this into your TensorFlow Lite Micro + Ethos-U project.
// The model was exported for an input tensor shaped [1, {metadata['input_length']}, 2].
// Quantization:
//   input_scale = {metadata['input_scale']:.9f}
//   input_zero_point = {metadata['input_zero_point']}
//   output_scale = {metadata['output_scale']:.9f}
//   output_zero_point = {metadata['output_zero_point']}
//
// Labels:
// {labels_text.replace(chr(10), chr(10) + "// ")}
//
// Recommended runtime stack:
// 1. TensorFlow Lite Micro interpreter
// 2. Ethos-U delegate / driver for accelerated operators
// 3. CMSIS-NN kernels for CPU fallbacks

int main() {{
  std::printf("Model bytes: %u\\n", g_eog_model_tflite_len);
  std::printf("Integrate this file into your M55 + Ethos-U application.\\n");
  return 0;
}}
"""
    (output_dir / "eog_ethosu_runner.cc").write_text(runner_code, encoding="utf-8")


def write_deployment_notes(output_dir: Path) -> None:
    notes = """# M55 + Ethos-U Deployment Notes

This folder contains an int8 TensorFlow Lite model exported from the current `baseline_cnn`.

Recommended deployment flow:

1. Export the int8 `.tflite` model from this repo.
2. Run Arm Vela on a supported machine/toolchain:
   `vela eog_baseline_int8.tflite --accelerator-config ethos-u55-128 --output-dir vela_out`
3. Integrate the Vela-optimized `.tflite` into a TensorFlow Lite Micro project.
4. Enable Ethos-U delegate/driver for accelerated operators.
5. Keep CPU fallback kernels available for unsupported ops.

Assumption:

- The example above assumes an `Ethos-U55-128` configuration.
- If your M55 platform uses a different Ethos-U55/U65 variant, update the Vela `--accelerator-config` value.

Important:

- This repo exports the model and MCU assets directly on Windows.
- Vela was not built in this environment because it requires native build tooling.
- The final `.tflite` should be compiled with Vela before running on Ethos-U NPU.

Expected MCU-side preprocessing:

- Keep the same resampling and normalization settings saved in `deployment_metadata.json`.
- Prepare a float window shaped `[time, 2]`.
- Quantize with the exported input scale / zero point before invoking TFLM.
"""
    (output_dir / "README_M55_NPU.md").write_text(notes, encoding="utf-8")
    (output_dir / "vela_command_example.txt").write_text(
        "vela eog_baseline_int8.tflite --accelerator-config ethos-u55-128 --output-dir vela_out\n",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export baseline_cnn to an int8 TFLite package for M55 + NPU.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts_cnn"),
        help="Path to a TensorFlow training artifact directory, .keras model, or a legacy PyTorch checkpoint.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory used to build representative windows for quantization.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts_m55_npu"),
        help="Directory where deployment assets will be written.",
    )
    parser.add_argument("--max-representative-samples", type=int, default=128)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.checkpoint.is_dir():
        keras_candidate = args.checkpoint / "eog_1dcnn.keras"
        pt_candidate = args.checkpoint / "eog_1dcnn.pt"
        if keras_candidate.exists():
            model, index_to_label, config = load_tensorflow_training_bundle(args.checkpoint)
        elif pt_candidate.exists():
            checkpoint = torch.load(pt_candidate, map_location="cpu")
            model, index_to_label, config = build_export_module_from_checkpoint(checkpoint)
        else:
            raise FileNotFoundError(
                f"No supported checkpoint found in {args.checkpoint}. "
                "Expected eog_1dcnn.keras or eog_1dcnn.pt."
            )
    elif args.checkpoint.suffix.lower() in {".keras", ".h5"}:
        model, index_to_label, config = load_tensorflow_training_bundle(args.checkpoint)
    else:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        model, index_to_label, config = build_export_module_from_checkpoint(checkpoint)

    representative_windows = build_representative_windows(
        data_dir=args.data_dir,
        config=config,
        max_samples=args.max_representative_samples,
    )

    tflite_model = export_tflite_int8(model=model, representative_windows=representative_windows)
    tflite_path = args.output_dir / "eog_baseline_int8.tflite"
    tflite_path.write_bytes(tflite_model)

    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    input_scale, input_zero_point = input_details["quantization"]
    output_scale, output_zero_point = output_details["quantization"]
    metadata = {
        "checkpoint": str(args.checkpoint),
        "backend": str(config.get("backend", "pytorch")),
        "model_type": config.get("model_type", "baseline_cnn"),
        "input_shape": list(map(int, input_details["shape"])),
        "input_dtype": str(np.dtype(input_details["dtype"]).name),
        "output_shape": list(map(int, output_details["shape"])),
        "output_dtype": str(np.dtype(output_details["dtype"]).name),
        "input_scale": float(input_scale),
        "input_zero_point": int(input_zero_point),
        "output_scale": float(output_scale),
        "output_zero_point": int(output_zero_point),
        "labels": [index_to_label[index] for index in sorted(index_to_label)],
        "preprocessing": config.get("preprocessing", {}),
        "window_ms": int(config.get("window_ms", 1500)),
        "window_center_offset_ms": int(config.get("window_center_offset_ms", 250)),
        "action_phase_start_sec": float(config.get("action_phase_start_sec", 1.0)),
        "action_phase_duration_sec": float(config.get("action_phase_duration_sec", 1.0)),
        "target_sample_rate_hz": int(config.get("target_sample_rate_hz", 500)),
        "input_length": int(input_details["shape"][1]),
        "representative_sample_count": int(len(representative_windows)),
    }
    (args.output_dir / "deployment_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    save_c_array(
        tflite_bytes=tflite_model,
        variable_name="g_eog_model_tflite",
        header_path=args.output_dir / "eog_model_data.h",
        source_path=args.output_dir / "eog_model_data.cc",
    )
    write_runner_stub(args.output_dir, index_to_label, metadata)
    write_deployment_notes(args.output_dir)

    print(f"Saved int8 TFLite model to {tflite_path}")
    print(f"Saved deployment metadata to {args.output_dir / 'deployment_metadata.json'}")


if __name__ == "__main__":
    main()
