#include "BoardInit.hpp"
#include "BufAttributes.hpp"
#include "EogModelConfig.hpp"
#include "NNModel.hpp"

#undef PI
#include "NuMicro.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>

#define LOG_LEVEL 2
#include "log_macros.h"

#undef ACTIVATION_BUF_SZ
#define ACTIVATION_BUF_SZ (256 * 1024)

namespace arm
{
namespace app
{
static uint8_t tensorArena[ACTIVATION_BUF_SZ] ACTIVATION_BUF_ATTRIBUTE;

namespace nn
{
extern const uint8_t* GetModelPointer();
extern size_t GetModelLen();
}
}
}

namespace
{
constexpr size_t kUartLineBufferSize = 96;

// ★ 改：感測器資料從 UART1 進，DEBUG_PORT 留給 printf
static UART_T* const kSensorUart = UART2;
static UART_T* const kWifiUart   = UART8;

// ★ 新：UART1 baudrate (要跟 ESP32 一致)
constexpr uint32_t kSensorUartBaud = 115200U;

constexpr uint32_t kWifiResetLowDelayUs     = 3000000U;
constexpr uint32_t kWifiResetReleaseDelayUs = 1000000U;
constexpr uint32_t kWifiBootDelayUs         = 5000000U;
constexpr uint32_t kWifiCommandGapUs        = 200000U;
constexpr size_t   kWifiInitRetryCount      = 3;
constexpr const char* kWifiSsid     = "M55_EOG";
constexpr const char* kWifiPassword = "12345678";
constexpr uint16_t  kWifiServerPort = 5000U;
constexpr size_t    kSlidingWindowStrideSamples = 250U;
constexpr float     kMinPredictionConfidence = 0.70f;
constexpr size_t    kMinConsecutiveControlWindows = 2U;

static float g_ch0Cycle[eog::kCycleSamples]      ACTIVATION_BUF_ATTRIBUTE;
static float g_ch1Cycle[eog::kCycleSamples]      ACTIVATION_BUF_ATTRIBUTE;
static float g_ch0Baseline[eog::kCycleSamples]   ACTIVATION_BUF_ATTRIBUTE;
static float g_ch1Baseline[eog::kCycleSamples]   ACTIVATION_BUF_ATTRIBUTE;
static float g_ch0Processed[eog::kCycleSamples]  ACTIVATION_BUF_ATTRIBUTE;
static float g_ch1Processed[eog::kCycleSamples]  ACTIVATION_BUF_ATTRIBUTE;
static char  g_lineBuffer[kUartLineBufferSize] = {0};
static char  g_wifiLineBuffer[128]              = {0};
static size_t g_lineLength      = 0;
static size_t g_wifiLineLength  = 0;
static size_t g_cycleWriteIndex = 0;
static int   g_wifiActiveLinkId = -1;
static bool  g_wifiReady        = false;
static bool  g_wifiModuleReadySeen = false;

// ★ 新：新行格式的接收統計
static uint16_t g_expectedSeq    = 0;
static bool     g_seqInitialized = false;
static uint32_t g_okLineCount    = 0;
static uint32_t g_chkFailCount   = 0;
static uint32_t g_seqMissCount   = 0;
static uint32_t g_badFormatCount = 0;
static uint32_t g_lastStatsLineCount = 0;
static bool     g_firstSampleLogged  = false;

inline float ClampFloat(float value, float low, float high)
{
    return std::max(low, std::min(value, high));
}

inline int8_t QuantizeFloatToInt8(float value, float scale, int32_t zeroPoint)
{
    const float q = std::round(value / scale) + static_cast<float>(zeroPoint);
    const float clamped = ClampFloat(q, -128.0f, 127.0f);
    return static_cast<int8_t>(clamped);
}

size_t FindLabelIndex(const char* label)
{
    if (label == nullptr) return eog::kClassCount;
    for (size_t i = 0; i < eog::kClassCount; ++i)
    {
        if (std::strcmp(eog::kLabels[i], label) == 0) return i;
    }
    return eog::kClassCount;
}

void ResetCycleBuffer()
{
    std::memset(g_ch0Cycle, 0, sizeof(g_ch0Cycle));
    std::memset(g_ch1Cycle, 0, sizeof(g_ch1Cycle));
    g_cycleWriteIndex = 0;
    g_lineLength = 0;
}

// =====================================================================
//  WiFi 模組（完全保持原狀，這裡省略註解內容方便閱讀）
// =====================================================================
void WifiProcessLine(const char* line)
{
    if ((line == nullptr) || (line[0] == '\0')) return;

    int linkId = -1;
    if (std::sscanf(line, "%d,CONNECT", &linkId) == 1) {
        g_wifiActiveLinkId = linkId;
        printf("[WiFi] Client connected on link %d\n", linkId);
        return;
    }
    if (std::sscanf(line, "%d,CLOSED", &linkId) == 1) {
        if (g_wifiActiveLinkId == linkId) g_wifiActiveLinkId = -1;
        printf("[WiFi] Client closed on link %d\n", linkId);
        return;
    }
    if (std::strstr(line, "ready") != nullptr) {
        g_wifiModuleReadySeen = true;
        printf("[WiFi] Module ready\n");
        return;
    }
    //printf("[WiFi123] %s\n", line);
}

void WifiPollRx()
{
    while (UART_IS_RX_READY(kWifiUart))
    {
        const char raw = static_cast<char>(UART_READ(kWifiUart));
        if (raw == '\r') continue;
        if (raw == '\n') {
            g_wifiLineBuffer[g_wifiLineLength] = '\0';
            WifiProcessLine(g_wifiLineBuffer);
            g_wifiLineLength = 0;
            continue;
        }
        
        // ★ 修正：只接收可見字元，過濾掉亂碼與控制碼 (避免終端機壞掉)
        if (raw >= 32 && raw <= 126) {
            if (g_wifiLineLength < (sizeof(g_wifiLineBuffer) - 1U)) {
                g_wifiLineBuffer[g_wifiLineLength++] = raw;
            } else {
                g_wifiLineBuffer[sizeof(g_wifiLineBuffer) - 1U] = '\0';
                WifiProcessLine(g_wifiLineBuffer);
                g_wifiLineLength = 0;
            }
        }
    }
}

void WifiWriteRaw(const char* text)
{
    if (text == nullptr) return;
    UART_Write(kWifiUart, reinterpret_cast<uint8_t*>(const_cast<char*>(text)), std::strlen(text));
}

bool WifiWaitForToken(const char* token, uint32_t timeoutMs)
{
    char recent[256] = {0};
    size_t recentLength = 0;
    for (uint32_t i = 0; i < timeoutMs; ++i) {
        while (UART_IS_RX_READY(kWifiUart)) {
            const char raw = static_cast<char>(UART_READ(kWifiUart));

            // ★ 修正：過濾字元，確保 strstr 判斷與陣列內容不受雜訊干擾
            if (raw >= 32 && raw <= 126) {
                if (recentLength < (sizeof(recent) - 1U)) {
                    recent[recentLength++] = raw;
                } else {
                    std::memmove(recent, recent + 1, sizeof(recent) - 2U);
                    recent[sizeof(recent) - 2U] = raw;
                    recentLength = sizeof(recent) - 1U;
                }
                recent[recentLength] = '\0';
            }

            if (raw == '\r') continue;
            if (raw == '\n') {
                g_wifiLineBuffer[g_wifiLineLength] = '\0';
                WifiProcessLine(g_wifiLineBuffer);
                g_wifiLineLength = 0;
            } else if (raw >= 32 && raw <= 126) {  // ★ 修正：同樣只允許 ASCII
                if (g_wifiLineLength < (sizeof(g_wifiLineBuffer) - 1U)) {
                    g_wifiLineBuffer[g_wifiLineLength++] = raw;
                } else {
                    g_wifiLineBuffer[sizeof(g_wifiLineBuffer) - 1U] = '\0';
                    WifiProcessLine(g_wifiLineBuffer);
                    g_wifiLineLength = 0;
                }
            }
        }
        if (std::strstr(recent, token) != nullptr) return true;
        CLK_SysTickDelay(1000U);
    }
    return false;
}

bool WifiSendCommand(const char* command, const char* expectToken, uint32_t timeoutMs)
{
    printf("[WiFi][TX] %s", command);
    WifiWriteRaw(command);
    const bool ok = WifiWaitForToken(expectToken, timeoutMs);
    if (!ok) printf("[WiFi] Timeout waiting for [%s]\n", expectToken);
    return ok;
}

void WifiHardReset()
{
    printf("[WiFi] Resetting ESP-12F via PD2\n");
    PD2 = 0;
    CLK_SysTickDelay(kWifiResetLowDelayUs);
    PD2 = 1;
    CLK_SysTickDelay(kWifiResetReleaseDelayUs);
    CLK_SysTickDelay(kWifiBootDelayUs);
}

bool WifiWaitForReady(uint32_t timeoutMs)
{
    printf("[WiFi] Waiting for module ready\n");
    g_wifiModuleReadySeen = false;
    for (uint32_t i = 0; i < timeoutMs; ++i) {
        WifiPollRx();
        if (g_wifiModuleReadySeen) return true;
        CLK_SysTickDelay(1000U);
    }
    if (!g_wifiModuleReadySeen) printf("[WiFi] Module ready token not observed\n");
    return g_wifiModuleReadySeen;
}

bool WifiTryInitServerOnce()
{
    WifiHardReset();
    UART_RESET_RXFIFO(kWifiUart);
    UART_RESET_TXFIFO(kWifiUart);
    g_wifiActiveLinkId = -1;
    g_wifiLineLength = 0;

    char command[96] = {0};
    if (!WifiWaitForReady(8000U)) return false;
    CLK_SysTickDelay(kWifiCommandGapUs);
    if (!WifiSendCommand("AT\r\n", "OK", 2000U)) return false;
    CLK_SysTickDelay(kWifiCommandGapUs);
    WifiSendCommand("ATE0\r\n", "OK", 2000U);
    CLK_SysTickDelay(kWifiCommandGapUs);
    WifiSendCommand("AT+GMR\r\n", "OK", 3000U);
    CLK_SysTickDelay(kWifiCommandGapUs);
    if (!WifiSendCommand("AT+CWMODE=2\r\n", "OK", 3000U)) return false;
    CLK_SysTickDelay(kWifiCommandGapUs);
    std::snprintf(command, sizeof(command),
        "AT+CWSAP=\"%s\",\"%s\",5,3\r\n", kWifiSsid, kWifiPassword);
    if (!WifiSendCommand(command, "OK", 5000U)) return false;
    CLK_SysTickDelay(kWifiCommandGapUs);
    if (!WifiSendCommand("AT+CIPMUX=1\r\n", "OK", 3000U)) return false;
    CLK_SysTickDelay(kWifiCommandGapUs);
    WifiSendCommand("AT+CIPSERVER=0\r\n", "OK", 3000U);
    CLK_SysTickDelay(kWifiCommandGapUs);
    std::snprintf(command, sizeof(command), "AT+CIPSERVER=1,%u\r\n", kWifiServerPort);
    if (!WifiSendCommand(command, "OK", 5000U)) return false;
    printf("[WiFi] SoftAP ready. SSID=%s PASS=%s PORT=%u\n",
           kWifiSsid, kWifiPassword, (unsigned)kWifiServerPort);
    return true;
}

bool WifiInitServer()
{
    for (size_t attempt = 0; attempt < kWifiInitRetryCount; ++attempt) {
        printf("[WiFi] Init attempt %u/%u\n",
            (unsigned)(attempt + 1U), (unsigned)kWifiInitRetryCount);
        if (WifiTryInitServerOnce()) return true;
        printf("[WiFi] Init attempt %u failed\n", (unsigned)(attempt + 1U));
    }
    return false;
}

void WifiSendDecisionForLabel(size_t labelIndex)
{
    if (!g_wifiReady) return;
    const char* label = eog::kLabels[labelIndex];
    char payload = '\0';
    if (std::strcmp(label, "up") == 0) payload = '1';
    else if (std::strcmp(label, "down") == 0) payload = '0';
    else return;

    if (g_wifiActiveLinkId < 0) {
        printf("[WiFi] No active TCP client. Dropped payload [%c]\n", payload);
        return;
    }
    char command[32] = {0};
    std::snprintf(command, sizeof(command), "AT+CIPSEND=%d,1\r\n", g_wifiActiveLinkId);
    if (!WifiSendCommand(command, ">", 2000U)) return;
    char text[2] = {payload, '\0'};
    printf("[WiFi][DATA] %c\n", payload);
    WifiWriteRaw(text);
    WifiWaitForToken("SEND OK", 3000U);
}

// =====================================================================
//  Help 訊息（小改：說明新行格式）
// =====================================================================
void PrintStreamingHelp()
{
    printf("\n=== EOG raw-cycle mode ready ===\n");
        printf("Sensor UART : UART2 (PB3=TX, PB2=RX), %u 8N1\n",
            (unsigned)kSensorUartBaud);
    printf("Log UART    : DEBUG_PORT / USB virtual COM\n");
    // ★ 改：說明新格式
    printf("Line format : seq,ch0,ch1,chk\\n   (chk = XOR seq_lo, seq_hi, ch0, ch1 in hex)\n");
    printf("              ex. \"0,116,107,12\"\n");
    printf("Cycle uses %u frames (%u ms).\n",
           (unsigned)eog::kCycleSamples, (unsigned)eog::kCycleDurationMs);
    printf("Preprocess  : drift removal MA %u ms, per-cycle z-score\n",
           (unsigned)eog::kDriftWindowMs);
    printf("Sliding scan: stride %u samples, win %u samples\n",
           (unsigned)kSlidingWindowStrideSamples, (unsigned)eog::kWindowSamples);
    printf("Commands (over Sensor UART): help | reset | infer\n");
}

// =====================================================================
//  ★ 新解析：seq,ch0,ch1,chk + 驗證
// =====================================================================
bool TryParseSampleLine(const char* line, float& outCh0, float& outCh1)
{
    if (line == nullptr || line[0] == '\0') return false;

    unsigned int seq = 0, c0 = 0, c1 = 0, chk = 0;
    const int n = std::sscanf(line, "%u,%u,%u,%x", &seq, &c0, &c1, &chk);
    if (n != 4) {
        if (g_badFormatCount < 100) {
            printf("[M55] BAD FORMAT (n=%d): \"%s\"\n", n, line);
        }
        g_badFormatCount++;
        return false;
    }

    if ((seq > 65535U) || (c0 > 255U) || (c1 > 255U) || (chk > 255U)) {
        g_badFormatCount++;
        return false;
    }

    // 驗 XOR checksum
    const uint8_t calc =
        static_cast<uint8_t>((seq      ) & 0xFFU) ^
        static_cast<uint8_t>((seq >> 8 ) & 0xFFU) ^
        static_cast<uint8_t>(c0) ^
        static_cast<uint8_t>(c1);
    if (calc != static_cast<uint8_t>(chk)) {
        g_chkFailCount++;
        return false;
    }

    // 驗 seq 連續性
    const uint16_t seq16 = static_cast<uint16_t>(seq);
    if (g_seqInitialized) {
        if (seq16 != g_expectedSeq) {
            g_seqMissCount++;
            //printf("[M55] SEQ MISS: expect=%u got=%u -> reset cycle\n",(unsigned)g_expectedSeq, (unsigned)seq16);
            //g_cycleWriteIndex = 0;   // 跳號 → cycle 重置避免推論視窗污染
        }
    } else {
        g_seqInitialized = true;
    }
    g_expectedSeq = static_cast<uint16_t>(seq16 + 1U);

    if (!g_firstSampleLogged) {
        printf("[M55] FIRST SAMPLE: seq=%u ch0=%u ch1=%u chk=%02X  (rx pipeline OK)\n",
            seq, c0, c1, (unsigned)chk);
        g_firstSampleLogged = true;
    }

    outCh0 = static_cast<float>(c0);
    outCh1 = static_cast<float>(c1);
    g_okLineCount++;
    return true;
}

// =====================================================================
//  PollUartLine 不變（PollUartLine 不寫死 UART，靠 kSensorUart）
// =====================================================================
bool PollUartLine(char* outLine)
{
    while (UART_IS_RX_READY(kSensorUart))
    {
        const char raw = static_cast<char>(UART_READ(kSensorUart));
        if (raw == '\r') continue;

        if (raw == '\n') {
            g_lineBuffer[g_lineLength] = '\0';
            std::memcpy(outLine, g_lineBuffer, g_lineLength + 1);
            g_lineLength = 0;
            return true;
        }
        
        // ★ 修正：過濾 Sensor 進來的雜訊
        if (raw >= 32 && raw <= 126) {
            if (g_lineLength < (kUartLineBufferSize - 1)) {
                g_lineBuffer[g_lineLength++] = raw;
            } else {
                g_lineLength = 0;
                printf("Input line too long. Dropped.\n");
            }
        }
    }
    return false;
}

// =====================================================================
//  以下：訊號處理 + 推論（完全不變）
// =====================================================================
void MovingAverage(const float* input, size_t length, size_t windowSize, float* output)
{
    if ((input == nullptr) || (output == nullptr) || (length == 0U)) return;
    windowSize = std::max<size_t>(1U, windowSize);
    if (windowSize == 1U) {
        for (size_t i = 0; i < length; ++i) output[i] = input[i];
        return;
    }
    const size_t padLeft = windowSize / 2U;
    const size_t padRight = windowSize - 1U - padLeft;
    float runningSum = 0.0f;
    for (size_t k = 0; k < windowSize; ++k) {
        long long srcIndex = (long long)k - (long long)padLeft;
        if (srcIndex < 0) srcIndex = 0;
        else if (srcIndex >= (long long)length) srcIndex = (long long)(length - 1U);
        runningSum += input[(size_t)srcIndex];
    }
    for (size_t i = 0; i < length; ++i) {
        output[i] = runningSum / (float)windowSize;
        long long removeIndex = (long long)i - (long long)padLeft;
        if (removeIndex < 0) removeIndex = 0;
        else if (removeIndex >= (long long)length) removeIndex = (long long)(length - 1U);
        long long addIndex = (long long)i + (long long)padRight + 1LL;
        if (addIndex < 0) addIndex = 0;
        else if (addIndex >= (long long)length) addIndex = (long long)(length - 1U);
        runningSum -= input[(size_t)removeIndex];
        runningSum += input[(size_t)addIndex];
    }
}

void StandardizeCenteredSignal(const float* input, size_t length,
    size_t driftWindowSamples, float* scratchBaseline, float* output)
{
    MovingAverage(input, length, driftWindowSamples, scratchBaseline);
    float mean = 0.0f;
    for (size_t i = 0; i < length; ++i) {
        output[i] = input[i] - scratchBaseline[i];
        mean += output[i];
    }
    mean /= (float)length;
    float variance = 0.0f;
    for (size_t i = 0; i < length; ++i) {
        const float c = output[i] - mean;
        variance += c * c;
    }
    variance /= (float)length;
    const float stddev = std::sqrt(std::max(variance, 1.0e-12f));
    for (size_t i = 0; i < length; ++i) output[i] = (output[i] - mean) / stddev;
}

bool PrepareInputTensorFromProcessedWindow(TfLiteTensor* inputTensor, size_t windowStart)
{
    if ((inputTensor == nullptr) || (inputTensor->data.int8 == nullptr)) return false;
    if ((windowStart + eog::kWindowSamples) > eog::kCycleSamples) return false;
    size_t writeIndex = 0;
    for (size_t i = windowStart; i < (windowStart + eog::kWindowSamples); ++i) {
        inputTensor->data.int8[writeIndex++] =
            QuantizeFloatToInt8(g_ch0Processed[i], eog::kInputScale, eog::kInputZeroPoint);
        inputTensor->data.int8[writeIndex++] =
            QuantizeFloatToInt8(g_ch1Processed[i], eog::kInputScale, eog::kInputZeroPoint);
    }
    return writeIndex == eog::kInputElementCount;
}

float SoftmaxProbability(const std::array<float, eog::kClassCount>& logits, size_t targetIdx)
{
    float maxLogit = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) maxLogit = std::max(maxLogit, logits[i]);
    float denom = 0.0f, numer = 0.0f;
    for (size_t i = 0; i < logits.size(); ++i) {
        const float v = std::exp(logits[i] - maxLogit);
        denom += v;
        if (i == targetIdx) numer = v;
    }
    return (denom > 0.0f) ? (numer / denom) : 0.0f;
}

struct PredictionResult {
    std::array<float, eog::kClassCount> logits = {0.0f};
    std::array<float, eog::kClassCount> probabilities = {0.0f};
    std::array<int8_t, eog::kClassCount> quantized = {0};
    size_t bestIdx = 0;
    float bestProbability = 0.0f;
};

PredictionResult DecodePrediction(const TfLiteTensor* outputTensor)
{
    PredictionResult result;
    const size_t count = std::min<size_t>(eog::kClassCount, outputTensor->bytes);
    float bestLogit = -1.0e30f;
    for (size_t i = 0; i < count; ++i) {
        result.quantized[i] = outputTensor->data.int8[i];
        result.logits[i] = ((int32_t)outputTensor->data.int8[i] - eog::kOutputZeroPoint)
                         * eog::kOutputScale;
        if ((i == 0U) || (result.logits[i] > bestLogit)) {
            bestLogit = result.logits[i];
            result.bestIdx = i;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        result.probabilities[i] = SoftmaxProbability(result.logits, i);
    }
    result.bestProbability = result.probabilities[result.bestIdx];
    return result;
}

void PrintPrediction(const PredictionResult& result)
{
    const size_t count = eog::kClassCount;
    printf("\nPrediction probabilities:\n");
    for (size_t i = 0; i < count; ++i) {
        printf("  %-8s : %.4f (q=%d, logit=%.4f)\n",
               eog::kLabels[i], (double)result.probabilities[i],
               (int)result.quantized[i], (double)result.logits[i]);
    }
    printf("Predicted class: %s\n", eog::kLabels[result.bestIdx]);
}

bool RunInferenceOnCurrentCycle(arm::app::NNModel& model, TfLiteTensor* inputTensor)
{
    if (g_cycleWriteIndex != eog::kCycleSamples) {
        printf("Need %u frames, currently have %u.\n",
               (unsigned)eog::kCycleSamples, (unsigned)g_cycleWriteIndex);
        return true;
    }

    StandardizeCenteredSignal(g_ch0Cycle, eog::kCycleSamples, eog::kDriftWindowSamples,
                              g_ch0Baseline, g_ch0Processed);
    StandardizeCenteredSignal(g_ch1Cycle, eog::kCycleSamples, eog::kDriftWindowSamples,
                              g_ch1Baseline, g_ch1Processed);

    std::vector<size_t> windowStarts;
    for (size_t s = 0; (s + eog::kWindowSamples) <= eog::kCycleSamples;
         s += kSlidingWindowStrideSamples) {
        windowStarts.push_back(s);
    }
    const size_t lastStart = eog::kCycleSamples - eog::kWindowSamples;
    if (windowStarts.empty() || windowStarts.back() != lastStart) windowStarts.push_back(lastStart);

    TfLiteTensor* outputTensor = model.GetOutputTensor(0);
    std::array<float, eog::kClassCount> summed = {0.0f};
    std::array<float, eog::kClassCount> peak = {0.0f};
    std::array<size_t, eog::kClassCount> votes = {0U};
    std::array<size_t, eog::kClassCount> peakStarts = {0U};
    std::array<PredictionResult, eog::kClassCount> peakResults = {};
    std::array<bool, eog::kClassCount> havePeak = {false};
    const size_t downIdx = FindLabelIndex("down");
    const size_t upIdx   = FindLabelIndex("up");
    size_t currentControlRunIdx = eog::kClassCount;
    size_t currentControlRunLen = 0U;
    size_t bestControlRunIdx = eog::kClassCount;
    size_t bestControlRunLen = 0U;
    float bestControlRunPeak = 0.0f;

    printf("\nSliding-window search (count=%u):\n", (unsigned)windowStarts.size());

    for (size_t wi = 0; wi < windowStarts.size(); ++wi) {
        const size_t s = windowStarts[wi];
        if (!PrepareInputTensorFromProcessedWindow(inputTensor, s)) {
            printf_err("Failed to prepare input tensor.\n");
            return false;
        }
        if (!model.RunInference()) {
            printf_err("Inference failed.\n");
            return false;
        }
        const PredictionResult r = DecodePrediction(outputTensor);
        printf("  win[%u] [%u..%u] -> %-8s (conf=%.4f)\n",
               (unsigned)wi, (unsigned)s, (unsigned)(s + eog::kWindowSamples - 1U),
               eog::kLabels[r.bestIdx], (double)r.bestProbability);

        size_t windowControlIdx = eog::kClassCount;
        if (r.bestIdx == downIdx || r.bestIdx == upIdx) {
            windowControlIdx = r.bestIdx;
        }
        if (windowControlIdx < eog::kClassCount) {
            if (currentControlRunIdx == windowControlIdx) {
                ++currentControlRunLen;
            } else {
                currentControlRunIdx = windowControlIdx;
                currentControlRunLen = 1U;
            }

            const float runPeak = r.probabilities[windowControlIdx];
            if ((currentControlRunLen > bestControlRunLen) ||
                (currentControlRunLen == bestControlRunLen && runPeak > bestControlRunPeak)) {
                bestControlRunIdx = windowControlIdx;
                bestControlRunLen = currentControlRunLen;
                bestControlRunPeak = runPeak;
            }
        } else {
            currentControlRunIdx = eog::kClassCount;
            currentControlRunLen = 0U;
        }

        votes[r.bestIdx]++;
        for (size_t c = 0; c < eog::kClassCount; ++c) {
            summed[c] += r.probabilities[c];
            if (!havePeak[c] || r.probabilities[c] > peak[c]) {
                peak[c] = r.probabilities[c];
                peakStarts[c] = s;
                peakResults[c] = r;
                havePeak[c] = true;
            }
        }
    }

    size_t finalIdx = 0U;
    for (size_t c = 1; c < eog::kClassCount; ++c) {
        if (summed[c] > summed[finalIdx]) { finalIdx = c; continue; }
        if (summed[c] == summed[finalIdx]) {
            if (peak[c] > peak[finalIdx]) { finalIdx = c; continue; }
            if (peak[c] == peak[finalIdx] && votes[c] > votes[finalIdx]) finalIdx = c;
        }
    }

    printf("\nAggregated:\n");
    for (size_t c = 0; c < eog::kClassCount; ++c) {
        printf("  %-8s : mean=%.4f peak=%.4f votes=%u\n",
               eog::kLabels[c], (double)(summed[c] / windowStarts.size()),
               (double)peak[c], (unsigned)votes[c]);
    }
    const float finalMeanConfidence = summed[finalIdx] / static_cast<float>(windowStarts.size());
    printf("Final: %s (mean=%.4f, threshold=%.4f)\n",
           eog::kLabels[finalIdx],
           (double)finalMeanConfidence,
           (double)kMinPredictionConfidence);

    if (finalMeanConfidence < kMinPredictionConfidence) {
        printf("Prediction suppressed: confidence below threshold.\n");
        return true;
    }

    PrintPrediction(peakResults[finalIdx]);

    const size_t blinkIdx = FindLabelIndex("blink");
    if (blinkIdx < eog::kClassCount && finalIdx == blinkIdx) {
        printf("Control suppressed: final class is blink/background.\n");
        return true;
    }

    if (bestControlRunLen < kMinConsecutiveControlWindows ||
        bestControlRunIdx >= eog::kClassCount) {
        printf("Control suppressed: need %u consecutive windows with the same direction.\n",
               (unsigned)kMinConsecutiveControlWindows);
        return true;
    }

    printf("Control: %s (run=%u, peak=%.4f)\n",
           eog::kLabels[bestControlRunIdx],
           (unsigned)bestControlRunLen,
           (double)bestControlRunPeak);
    WifiSendDecisionForLabel(bestControlRunIdx);
    return true;
}

bool HandleLine(arm::app::NNModel& model, TfLiteTensor* inputTensor, char* line)
{
    //printf("RX: %s\n", line);

    if (std::strcmp(line, "help")  == 0) { PrintStreamingHelp(); return true; }
    if (std::strcmp(line, "reset") == 0) {
        ResetCycleBuffer();
        g_seqInitialized = false;
        printf("Cycle buffer cleared.\n");
        return true;
    }
    if (std::strcmp(line, "infer") == 0) return RunInferenceOnCurrentCycle(model, inputTensor);

    // ★ 改：呼叫新解析函式
    float ch0 = 0.0f, ch1 = 0.0f;
    if (!TryParseSampleLine(line, ch0, ch1)) {
        return true;   // 細節已在 TryParseSampleLine 內統計
    }

    if (g_cycleWriteIndex >= eog::kCycleSamples) {
        printf("Cycle full. Inferring & resetting.\n");
        if (!RunInferenceOnCurrentCycle(model, inputTensor)) return false;
        ResetCycleBuffer();
    }

    g_ch0Cycle[g_cycleWriteIndex] = ch0;
    g_ch1Cycle[g_cycleWriteIndex] = ch1;
    ++g_cycleWriteIndex;

    if ((g_cycleWriteIndex % 250U) == 0U || g_cycleWriteIndex == eog::kCycleSamples) {
        printf("Buffered %u / %u\r\n",
               (unsigned)g_cycleWriteIndex, (unsigned)eog::kCycleSamples);
    }

    if (g_cycleWriteIndex == eog::kCycleSamples) {
        const bool ok = RunInferenceOnCurrentCycle(model, inputTensor);
        ResetCycleBuffer();
        return ok;
    }
    return true;
}

// ★ 新：每收滿 500 筆 OK 印一次接收統計（≈ 每秒）
void PrintRxStatsIfNeeded()
{
    if (g_okLineCount - g_lastStatsLineCount >= 500U) {
        printf("[M55] RX stats: OK=+%lu (total=%lu)  ChkFail=%lu  SeqMiss=%lu  BadFmt=%lu  cycleIdx=%u\n",
               (unsigned long)(g_okLineCount - g_lastStatsLineCount),
               (unsigned long)g_okLineCount,
               (unsigned long)g_chkFailCount,
               (unsigned long)g_seqMissCount,
               (unsigned long)g_badFormatCount,
               (unsigned)g_cycleWriteIndex);
        g_lastStatsLineCount = g_okLineCount;
    }
}

} /* namespace */

// =====================================================================
//  ★ 新：UART1 (PG0/PG1, 115200) 初始化
// =====================================================================
static void SensorUart_Init()
{
    SYS_UnlockReg();

    CLK_EnableModuleClock(UART2_MODULE);
    CLK_SetModuleClock(UART2_MODULE,
                       CLK_UARTSEL0_UART2SEL_HIRC,
                       CLK_UARTDIV0_UART2DIV(1));

    SET_UART2_RXD_PB0();
    SET_UART2_TXD_PB1();

    UART_Open(UART2, kSensorUartBaud);
    UART_RESET_RXFIFO(UART2);
    UART_RESET_TXFIFO(UART2);

    SYS_LockReg();
}

int main()
{
    printf("Starting EOG 1D-CNN demo on M55M1\n");
    BoardInit();


    // ★ 新：感測 UART1 初始化（在 BoardInit 後、其他事情之前）
    SensorUart_Init();

    arm::app::NNModel model;
    if (!model.Init(arm::app::tensorArena, sizeof(arm::app::tensorArena),
                    arm::app::nn::GetModelPointer(), arm::app::nn::GetModelLen())) {
        printf_err("Failed to init EOG model.\n");
        return 1;
    }

    //info("Tensor arena cache policy: WTRA\n");
    const std::vector<ARM_MPU_Region_t> mpuConfig = {
        {
            ARM_MPU_RBAR(((unsigned)arm::app::tensorArena), ARM_MPU_SH_NON, 0, 1, 1),
            ARM_MPU_RLAR((((unsigned)arm::app::tensorArena) + ACTIVATION_BUF_SZ - 1),
                         eMPU_ATTR_CACHEABLE_WTRA),
        },
    };
    InitPreDefMPURegion(&mpuConfig[0], mpuConfig.size());

    TfLiteTensor* inputTensor  = model.GetInputTensor(0);
    TfLiteTensor* outputTensor = model.GetOutputTensor(0);

    printf("\n=== EOG 1D-CNN on M55M1 (UART2 input) ===\n");
    printf("Model size : %lu bytes\n", (unsigned long)arm::app::nn::GetModelLen());
    printf("Input shape: [1, %u, %u]\n",
           (unsigned)eog::kInputFrames, (unsigned)eog::kInputChannels);
    printf("Cycle size : %u frames @ %u Hz\n",
           (unsigned)eog::kCycleSamples, (unsigned)eog::kBoardSampleRateHz);
    printf("Sensor UART: UART2 PG0/PG1 @ %u\n", (unsigned)kSensorUartBaud);
    printf("Output size: %lu bytes\n", (unsigned long)outputTensor->bytes);
    printf("Mode       : %s\n",
#if defined(EOG_USE_ETHOS_U)
           "Ethos-U / Vela");
#else
           "TFLM CPU");
#endif

    g_wifiReady = WifiInitServer();
    if (!g_wifiReady) {
        printf("[WiFi] Init failed. Continue without network.\n");
    }
    PrintStreamingHelp();
    ResetCycleBuffer();

    char line[kUartLineBufferSize] = {0};

    while (1)
    {
        WifiPollRx();
        if (PollUartLine(line)) {
            if (!HandleLine(model, inputTensor, line)) return 2;
        }
        PrintRxStatsIfNeeded();
    }
}
