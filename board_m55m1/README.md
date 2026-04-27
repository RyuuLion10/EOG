# M55M1 Board Inference Integration

這一包是把目前的 EOG `baseline_cnn` 模型接到 `Cortex-M55 + Ethos-U55-256` 板端推論的最小骨架。

## 目前已完成

- 已匯出 int8 TFLite 模型  
  [eog_baseline_int8.tflite](/C:/Users/Hao/Desktop/EOG_0421/artifacts_m55_npu/eog_baseline_int8.tflite)
- 已用 Vela 編譯成 `Ethos-U55-256` 版本  
  [eog_baseline_ethosu_u55_256_vela.tflite](/C:/Users/Hao/Desktop/EOG_0421/artifacts_m55_u55_256/eog_baseline_ethosu_u55_256_vela.tflite)
- Vela 結果是 `11` 個 operator 全部上 NPU，`CPU operators = 0`  
  [vela_stdout.txt](/C:/Users/Hao/Desktop/EOG_0421/artifacts_m55_u55_256/vela_stdout.txt)

## 你要放進板端專案的檔案

- 模型：
  - [eog_model_ethosu_u55_256_data.cc](/C:/Users/Hao/Desktop/EOG_0421/artifacts_m55_u55_256/eog_model_ethosu_u55_256_data.cc)
  - [eog_model_ethosu_u55_256_data.h](/C:/Users/Hao/Desktop/EOG_0421/artifacts_m55_u55_256/eog_model_ethosu_u55_256_data.h)
- 板端前處理與推論骨架：
  - [eog_board_inference.h](/C:/Users/Hao/Desktop/EOG_0421/board_m55m1/eog_board_inference.h)
  - [eog_board_inference.cc](/C:/Users/Hao/Desktop/EOG_0421/board_m55m1/eog_board_inference.cc)
  - [main.cc](/C:/Users/Hao/Desktop/EOG_0421/board_m55m1/main.cc)

## 板端輸入規格

- 原始輸入：一個 `4 秒 cycle`
- 採樣率：`500 Hz`
- 每個 cycle 共 `2000` 點
- `CH1 = 水平通道`
- `CH2 = 垂直通道`

## 板端前處理規則

這份 `main.cc` 對齊目前 Python 推論流程的核心設定：

- 先對每個通道做 `600 ms` moving-average drift removal
- 再做每個通道的 z-score standardization
- 從 `4 秒 cycle` 中擷取 `1500 ms` 視窗
- 視窗區間固定是 `1.0 s ~ 2.5 s`
- 最後量化成模型需要的 `int8 [1, 750, 2]`

這對應到目前訓練設定：

- `window_ms = 1500`
- `window_center_offset_ms = 250`
- `action_phase_start_sec = 1.0`
- `action_phase_duration_sec = 1.0`

## 板端整合步驟

1. 把模型 `.cc/.h` 和 `board_m55m1/` 的三個檔案加進你的 `M55M1` 專案。
2. 用你板子的 TensorFlow Lite Micro + Ethos-U port，把 `main.cc` 裡的 include 路徑改成實際 SDK 路徑。
3. 把 `AcquireCycle()` 換成你的 ADC / DMA / ring buffer 擷取流程。
4. 在 op resolver 加入你板子對應的 Ethos-U registration。
5. 編譯、燒錄，讓 UART 印出 `Predicted label` 和 `Confidence`。

## 目前還沒辦法在這台電腦直接完成的部分

這個工作區目前沒有：

- `M55M1` 的板端 SDK / BSP
- 既有 firmware project
- 燒錄工具設定
- 實體板子的連線資訊

所以我已經把模型和板上推論骨架準備好了，但還不能在這裡直接替你完成「編譯板端專案並燒錄到實體板子」。

如果你把板子的 SDK 專案放進這個工作區，我就可以直接幫你把這些檔案接進去，連 `main.cc` 和 build 設定一起改好。
