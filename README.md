# EOG 1D CNN on M55M1 with Wi-Fi Control Output

This repository contains:

- a PC-side training and inference pipeline for 2-channel EOG data
- export artifacts for Cortex-M55 / Ethos-U deployment
- a board payload for `NuMaker-M55M1`
- an `ESP32` client example that listens to control bytes from the M55M1 board

The current deployed behavior is:

- board runs EOG inference on `M55M1`
- onboard `ESP-12F` opens a Wi-Fi SoftAP named `M55_EOG`
- `ESP32` connects to `M55_EOG`
- if inference result is `right`, board sends `1`
- if inference result is `left`, board sends `0`

## Repository Layout

- [train_cnn.py](./train_cnn.py): train the 1D CNN, now TensorFlow-first
- [predict_cnn.py](./predict_cnn.py): run PC-side inference on paired recordings
- [export_m55_npu.py](./export_m55_npu.py): export int8 model for M55/Ethos-U deployment
- [compile_vela_u55_256.py](./compile_vela_u55_256.py): compile exported model with Vela
- [m55m1_payload](./m55m1_payload): board-side source files that were integrated into the BSP sample
- [esp32_client/esp32_eog_client.ino](./esp32_client/esp32_eog_client.ino): ESP32 TCP client example
- [tools/run_newdata_on_board.ps1](./tools/run_newdata_on_board.ps1): send prepared CSV frames to the board over serial
- [tools/prepare_newdata_cycle.py](./tools/prepare_newdata_cycle.py): convert a short h/v pair into one 4-second cycle
- [artifacts_board_infer](./artifacts_board_infer): prepared board test inputs
- [artifacts_middle_windows](./artifacts_middle_windows): sliding-window board test inputs used during integration
- [M55M1_DEPLOY.md](./M55M1_DEPLOY.md): extra deployment notes

## Data Format

The PC pipeline expects paired EOG files named like:

- `CH1_<action>_<subject>_<record>_<sampleRate>Hz.txt`
- `CH2_<action>_<subject>_<record>_<sampleRate>Hz.txt`

Example:

- `CH1_left_1_1_500Hz.txt`
- `CH2_left_1_1_500Hz.txt`

The current deployed model in this repo assumes:

- sample rate: `500 Hz`
- one cycle: `4 seconds`
- each cycle: `2000 samples`
- model input window: `750 x 2`
- labels: `blink`, `down`, `left`, `right`, `up`

The deployed board firmware keeps the more stable `750 x 2` model and performs sliding-window search across the full `2000`-sample cycle.
The current board firmware uses:

- sliding-window stride: `250 samples`
- total windows per 2000-sample cycle: `6`
- one aggregated class result for logging
- a separate control decision that picks the strongest `left/right` action window
- control output is sent only when the chosen `left/right` action is strong enough for actuation

This repo also contains experimental full-cycle artifacts for:

- input shape `[1, 2000, 2]`

## PC Environment

Create or repair the local environment:

```powershell
.\setup_env.ps1
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Optional export tools:

```powershell
.\setup_env.ps1 -WithExportTools
```

## Training

Train the default CNN with TensorFlow:

```powershell
python train_cnn.py --epochs 12 --patience 4
```

Legacy PyTorch training is still available if you need to compare old checkpoints:

```powershell
python train_cnn.py --backend pytorch --model-type baseline_cnn
```

The TensorFlow-first deployment path currently targets `baseline_cnn`, because it connects directly to:

- TensorFlow/Keras training
- int8 TFLite export
- Vela `Ethos-U55-256`
- board-side `NN_Model_INT8.tflite.cpp`

Other model types below remain available through the legacy PyTorch path:

```powershell
python train_cnn.py --backend pytorch --model-type baseline_cnn
python train_cnn.py --backend pytorch --model-type shallow_cnn
python train_cnn.py --backend pytorch --model-type cnn_bilstm
python train_cnn.py --backend pytorch --model-type tcn
python train_cnn.py --backend pytorch --model-type cnn_channel_attention
```

Compare multiple architectures:

```powershell
python compare_model_variants.py
```

Run a short smoke test:

```powershell
python train_cnn.py --epochs 1 --patience 1 --output-dir artifacts_cnn_smoketest
```

## PC-side Inference

Run inference on one paired recording:

```powershell
python predict_cnn.py --ch1-file data\CH1_right_1_1_500Hz.txt --ch2-file data\CH2_right_1_1_500Hz.txt --pretty
```

## Export for M55M1 / Ethos-U

Export the current model:

```powershell
python export_m55_npu.py
```

Compile with Vela for `Ethos-U55-256`:

```powershell
python compile_vela_u55_256.py
python update_m55m1_payload_model.py
```

Generated artifacts are already present in:

- [artifacts_m55_npu](./artifacts_m55_npu)
- [artifacts_m55_u55_256](./artifacts_m55_u55_256)

Full-cycle `2000 x 2` artifacts generated during M55M1 deployment work are stored in:

- [artifacts_cnn_2000x2](./artifacts_cnn_2000x2)
- [artifacts_m55_npu_2000x2](./artifacts_m55_npu_2000x2)
- [artifacts_m55_u55_256_2000x2](./artifacts_m55_u55_256_2000x2)

Important generated files include:

- `artifacts_m55_u55_256/eog_baseline_ethosu_u55_256_vela.tflite`
- `artifacts_m55_u55_256/eog_model_ethosu_u55_256_data.cc`
- `artifacts_m55_u55_256/eog_model_ethosu_u55_256_data.h`

## M55M1 Board Setup

This project was integrated against the local Nuvoton BSP sample:

- `C:\Users\User\Desktop\ML_M55M1_SampleCode\M55M1BSP-3.01.003\SampleCode\MachineLearning\NN_ModelInference`

The active board-side payload in this repo is:

- [m55m1_payload/main.cpp](./m55m1_payload/main.cpp)
- [m55m1_payload/BoardInit.cpp](./m55m1_payload/BoardInit.cpp)
- [m55m1_payload/Model/include/EogModelConfig.hpp](./m55m1_payload/Model/include/EogModelConfig.hpp)
- [m55m1_payload/Model/include/NNModel.hpp](./m55m1_payload/Model/include/NNModel.hpp)
- [m55m1_payload/Model/NN_Model_INT8.tflite.cpp](./m55m1_payload/Model/NN_Model_INT8.tflite.cpp)

### Board-side UARTs

- `DEBUG_PORT`: shared log/input UART for EOG streaming
- `UART8`: Wi-Fi module UART
- `PD2`: ESP-12F reset pin

### Wi-Fi Configuration

The current firmware config is:

- SSID: `M55_EOG`
- password: `12345678`
- board IP: `192.168.4.1`
- TCP server port: `5000`

### Sliding-window Control Decision

Board-side inference keeps the trained `750 x 2` model but scans the full `2000`-sample cycle with multiple overlapping windows.

Current runtime behavior:

- each inference window is `750 x 2`
- the board scans windows starting at `0, 250, 500, 750, 1000, 1250`
- logs show both per-window predictions and aggregated scores
- the final logged class is the aggregate over all windows
- the control byte sent to `ESP32` is based on the strongest `left/right` action window rather than the aggregate class alone

This matters because a full 4-second cycle can contain neutral or blink-like segments before the actual left/right action. The separate control decision helps preserve the stronger `750 x 2` classifier while still supporting action timing that shifts within the 4-second cycle.

### Verified Wi-Fi Module Behavior

The onboard Wi-Fi module was verified with the BSP `WiFi_bypass` sample and responded to:

- `AT -> OK`
- `AT+GMR -> version info`

Observed version:

- `AT version: 1.7.0.0`
- `SDK version: 3.0.0`
- `Bin version(Wroom 02): v1.7.0`

This confirms:

- onboard module is reachable through `UART8`
- `PD2` reset path is working
- module uses AT firmware

## Copying Payload into the BSP Project

If you want to update the BSP project from this repository, copy these files from [m55m1_payload](./m55m1_payload) into the BSP sample project:

- `BoardInit.cpp`
- `main.cpp`
- `Model/include/EogModelConfig.hpp`
- `Model/include/NNModel.hpp`
- `Model/NN_Model_INT8.tflite.cpp`

There is also an older helper script for a different integration flow:

- [copy_to_m55m1_bsp.ps1](./copy_to_m55m1_bsp.ps1)

## Building and Flashing in Keil

Open the BSP project:

- `...\SampleCode\MachineLearning\NN_ModelInference\KEIL\NN_ModelInference.uvprojx`

Then:

1. `Rebuild`
2. confirm `0 Error(s), 0 Warning(s)` in build output
3. `Load`

If Keil reports:

```text
Flash Download failed - Could not load file ... .axf
```

that means the project was not built successfully yet. Rebuild first and confirm the `.axf` exists under:

- `...\KEIL\Objects\NN_ModelInference.axf`

## Expected Board Boot Log

When Wi-Fi is working, the board log should eventually contain lines like:

```text
[WiFi][TX] AT
[WiFi] OK
[WiFi][TX] AT+CWMODE=2
[WiFi] OK
[WiFi][TX] AT+CWSAP="M55_EOG","12345678",5,3
[WiFi] OK
[WiFi][TX] AT+CIPSERVER=1,5000
[WiFi] OK
[WiFi] SoftAP ready. SSID=M55_EOG PASS=12345678 PORT=5000
```

If that last line does not appear, the `ESP32` will not be able to connect.

## ESP32 Client

Use the Arduino sketch:

- [esp32_client/esp32_eog_client.ino](./esp32_client/esp32_eog_client.ino)

The sketch does this:

- connects to `M55_EOG`
- connects to TCP server `192.168.4.1:5000`
- prints `RIGHT -> 1` when it receives `1`
- prints `LEFT -> 0` when it receives `0`

Upload the sketch to your ESP32 and open the serial monitor at `115200`.

Expected ESP32-side messages:

```text
[ESP32] Connecting to M5531 SoftAP...
[ESP32] WiFi connected. IP=192.168.4.x
[ESP32] Connecting to TCP server 192.168.4.1:5000 ...
[ESP32] TCP connected
```

## Sending Test Inference Data to the Board

The current M55M1 firmware accepts raw EOG frames over the debug serial port as:

```text
ch0,ch1
```

One inference requires exactly:

- `2000` frames
- `500 Hz`
- `4 seconds`

You can send prepared test data with:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\run_newdata_on_board.ps1 -Port COM15 -InputFile .\artifacts_middle_windows\middle_01_500_2500.csv -ReadTimeoutMs 8000
```

Useful prepared examples:

- [artifacts_middle_windows/middle_01_500_2500.csv](./artifacts_middle_windows/middle_01_500_2500.csv): stable `right` test during integration
- [artifacts_middle_windows/middle_00_0_2000.csv](./artifacts_middle_windows/middle_00_0_2000.csv): stable `left` test during integration

## Verified End-to-End Control Test

This path was verified during integration:

1. M55M1 boots and starts Wi-Fi AP `M55_EOG`
2. ESP32 connects to `M55_EOG`
3. ESP32 opens TCP connection to `192.168.4.1:5000`
4. M55M1 runs inference
5. board sends:
   - `1` when prediction is `right`
   - `0` when prediction is `left`

Observed board-side Wi-Fi send log:

```text
[WiFi][TX] AT+CIPSEND=1,1
[WiFi][DATA] 1
[WiFi] Recv 1 bytes

[WiFi][TX] AT+CIPSEND=1,1
[WiFi][DATA] 0
[WiFi] Recv 1 bytes
[WiFi] SEND OK
```

## Converting Short h/v Files into One Board Cycle

If your source files are shorter than `2000` samples per channel, use:

```powershell
python .\tools\prepare_newdata_cycle.py --h-file .\newData\right1h.txt --v-file .\newData\right1v.txt --output .\artifacts_board_infer\right_1_cycle.csv
```

This creates a `2000 x 2` CSV cycle for the board input path.

## TriAnswer Middle Example

These files are included:

- [TriAnswer_CH1_20260412194934_Middle(500Hz).txt](./TriAnswer_CH1_20260412194934_Middle%28500Hz%29.txt)
- [TriAnswer_CH2_20260412194934_Middle(500Hz).txt](./TriAnswer_CH2_20260412194934_Middle%28500Hz%29.txt)

They were split into sliding windows under:

- [artifacts_middle_windows](./artifacts_middle_windows)

Those windows were used to validate board-side `left/right` output and Wi-Fi transmission.

## Troubleshooting

### Keil says `Could not load file ... .axf`

The project was not built yet or build failed. Rebuild first.

### ESP32 cannot see `M55_EOG`

Check the board serial log and confirm:

- `SoftAP ready. SSID=M55_EOG PASS=12345678 PORT=5000`

If this line is missing, AP init failed.

### `AT` works in `WiFi_bypass`, but not in `NN_ModelInference`

That usually means the app-side Wi-Fi init sequence is wrong. During this integration, the fix was:

- correct `PD2` reset timing
- wait for module `ready`
- then send `AT`

### ESP32 connects but no control byte arrives

Check:

- ESP32 serial monitor shows `TCP connected`
- board prediction is actually `right` or `left`
- board log shows `AT+CIPSEND=...,1`
- board log shows `[WiFi][DATA] 1` or `[WiFi][DATA] 0`

### A sample is predicted as `blink`, not `left/right`

Then no control byte is sent. The current firmware only transmits on:

- `right -> 1`
- `left -> 0`

## Notes

- `ready` is produced by the onboard `ESP-12F` AT firmware, not by the remote ESP32 client.
- The remote ESP32 should only connect and listen; it does not need to send any `READY` message.
- The board currently uses the same serial port for logging and raw EOG input in this build.
