# M55M1 Deployment Notes

This project is already runnable on the PC side with the local `.venv` environment.

## 1. PC-side workflow

Create or repair the environment:

```powershell
.\setup_env.ps1
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Run inference with the shipped model:

```powershell
python predict_cnn.py --ch1-file data\CH1_right_1_1_500Hz.txt --ch2-file data\CH2_right_1_1_500Hz.txt --pretty
```

Run a short training smoke test:

```powershell
python train_cnn.py --epochs 1 --patience 1 --output-dir artifacts_cnn_smoketest
```

## 2. Export artifacts already present in this repo

You already have generated model outputs in:

- `artifacts_m55_npu\`
- `artifacts_m55_u55_256\`

The U55-compiled model files are:

- `artifacts_m55_u55_256\eog_baseline_ethosu_u55_256_vela.tflite`
- `artifacts_m55_u55_256\eog_model_ethosu_u55_256_data.cc`
- `artifacts_m55_u55_256\eog_model_ethosu_u55_256_data.h`

## 3. M55M1 BSP reference project found on this machine

Detected BSP project:

- `C:\Users\User\Desktop\ML_M55M1_SampleCode\M55M1BSP-3.01.003\SampleCode\MachineLearning\NN_ModelInference\KEIL\NN_ModelInference.uvprojx`

Target device in that project:

- `M55M1H2LJAE`

## 4. Suggested board integration

Copy these files into your M55M1 inference project:

- `board_m55m1\eog_board_inference.cc`
- `board_m55m1\eog_board_inference.h`
- `board_m55m1\main.cc`
- `artifacts_m55_u55_256\eog_model_ethosu_u55_256_data.cc`
- `artifacts_m55_u55_256\eog_model_ethosu_u55_256_data.h`

Then check these project items in Keil:

- Include paths for TensorFlow Lite Micro / Ethos-U / CMSIS / BSP headers
- Source group includes the copied `.cc` files
- Ethos-U delegate / resolver registration is enabled in the sample
- ADC or sensor acquisition code is wired into the cycle buffer path used by `main.cc`

## 5. About export tools

`ethos-u-vela` is installed in `.venv`.

`tensorflow` is still optional. If you want to regenerate the int8 TFLite export from PyTorch on this machine, run:

```powershell
.\setup_env.ps1 -WithExportTools
```

If your network is unstable, keep using the already-generated files in `artifacts_m55_npu\` and `artifacts_m55_u55_256\`.
