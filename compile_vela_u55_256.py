from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compile the exported int8 TFLite model with Vela for Ethos-U55-256.")
    parser.add_argument(
        "--input-model",
        type=Path,
        default=Path("artifacts_m55_npu") / "eog_baseline_int8.tflite",
        help="Path to the int8 TFLite model exported from export_m55_npu.py",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts_m55_u55_256"),
        help="Directory where Vela and board assets will be written.",
    )
    parser.add_argument(
        "--accelerator-config",
        type=str,
        default="ethos-u55-256",
        help="Ethos-U accelerator config to pass to Vela.",
    )
    parser.add_argument(
        "--optimise",
        type=str,
        default="Performance",
        choices=["Performance", "Size"],
        help="Vela optimisation strategy.",
    )
    parser.add_argument(
        "--vela-config",
        type=Path,
        default=None,
        help="Optional vela.ini path.",
    )
    parser.add_argument("--system-config", type=str, default=None)
    parser.add_argument("--memory-mode", type=str, default=None)
    return parser


def write_command_hint(output_dir: Path, command: list[str]) -> None:
    text = " ".join(command) + "\n"
    (output_dir / "run_vela_command.txt").write_text(text, encoding="utf-8")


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
        f'#include "{header_path.name}"',
        "",
        f"const unsigned char {variable_name}[] = {{",
    ]
    for index in range(0, len(tflite_bytes), 12):
        chunk = tflite_bytes[index : index + 12]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        lines.append(f"    {values},")
    lines.extend(
        [
            "};",
            f"const unsigned int {variable_name}_len = {len(tflite_bytes)};",
            "",
        ]
    )
    source_path.write_text("\n".join(lines), encoding="utf-8")


def resolve_vela_binary() -> str | None:
    direct = shutil.which("vela")
    if direct:
        return direct
    current_env_scripts = Path(sys.executable).resolve().parent
    current_env_vela = current_env_scripts / "vela.exe"
    if current_env_vela.exists():
        return str(current_env_vela)
    current_env_vela_no_ext = current_env_scripts / "vela"
    if current_env_vela_no_ext.exists():
        return str(current_env_vela_no_ext)
    local_venv = Path(".venv-vela") / "Scripts" / "vela.exe"
    if local_venv.exists():
        return str(local_venv)
    local_venv_no_ext = Path(".venv-vela") / "Scripts" / "vela"
    if local_venv_no_ext.exists():
        return str(local_venv_no_ext)
    return None


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    vela_bin = resolve_vela_binary()
    command = [
        vela_bin or "vela",
        str(args.input_model),
        "--accelerator-config",
        args.accelerator_config,
        "--optimise",
        args.optimise,
        "--output-dir",
        str(args.output_dir / "vela_out"),
    ]
    if args.vela_config is not None:
        command.extend(["--config", str(args.vela_config)])
    if args.system_config:
        command.extend(["--system-config", args.system_config])
    if args.memory_mode:
        command.extend(["--memory-mode", args.memory_mode])

    write_command_hint(args.output_dir, command)

    if vela_bin is None:
        print("Vela is not installed in this environment.", file=sys.stderr)
        print(f"Run this command on a machine with Vela:\n{' '.join(command)}", file=sys.stderr)
        sys.exit(1)

    result = subprocess.run(command, check=False, capture_output=True, text=True)
    (args.output_dir / "vela_stdout.txt").write_text(result.stdout, encoding="utf-8")
    (args.output_dir / "vela_stderr.txt").write_text(result.stderr, encoding="utf-8")
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise SystemExit(result.returncode)

    vela_out_dir = args.output_dir / "vela_out"
    vela_models = sorted(vela_out_dir.glob("*_vela.tflite"))
    if not vela_models:
        raise FileNotFoundError(f"No *_vela.tflite output found in {vela_out_dir}")

    vela_model = vela_models[0]
    final_model = args.output_dir / "eog_baseline_ethosu_u55_256_vela.tflite"
    shutil.copy2(vela_model, final_model)
    save_c_array(
        tflite_bytes=final_model.read_bytes(),
        variable_name="g_eog_model_ethosu_u55_256_tflite",
        header_path=args.output_dir / "eog_model_ethosu_u55_256_data.h",
        source_path=args.output_dir / "eog_model_ethosu_u55_256_data.cc",
    )

    notes = "\n".join(
        [
            "# Ethos-U55-256 Vela Compilation",
            "",
            f"Input model: {args.input_model}",
            f"Accelerator config: {args.accelerator_config}",
            f"Optimise: {args.optimise}",
            "",
            f"Final Vela model: {final_model}",
            "Use the generated *_data.cc/.h in your M55 board project.",
            "",
            "If some ops are left on CPU, inspect vela_stdout.txt / vela_stderr.txt and rerun with:",
            f"{' '.join(command)} --show-cpu-operations",
        ]
    )
    (args.output_dir / "README_U55_256.txt").write_text(notes, encoding="utf-8")
    print(f"Saved Vela-compiled model to {final_model}")


if __name__ == "__main__":
    main()
