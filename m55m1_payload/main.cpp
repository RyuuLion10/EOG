/**************************************************************************//**
 * @file     main.cpp
 * @version  V1.00
 * @brief    EOG 5-class inference sample for NuMaker-M55M1
 ******************************************************************************/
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
} /* namespace nn */
} /* namespace app */
} /* namespace arm */

namespace
{
constexpr size_t kUartLineBufferSize = 96;
static UART_T* const kSensorUart = DEBUG_PORT;
static UART_T* const kWifiUart = UART8;
constexpr uint32_t kWifiResetLowDelayUs = 3000000U;
constexpr uint32_t kWifiResetReleaseDelayUs = 1000000U;
constexpr uint32_t kWifiBootDelayUs = 5000000U;
constexpr uint32_t kWifiCommandGapUs = 200000U;
constexpr size_t kWifiInitRetryCount = 3;
constexpr const char* kWifiSsid = "M55_EOG";
constexpr const char* kWifiPassword = "12345678";
constexpr uint16_t kWifiServerPort = 5000U;
constexpr size_t kSlidingWindowStrideSamples = 250U;
constexpr float kControlDecisionMinPeakProbability = 0.70f;
constexpr size_t kControlDecisionMinVotes = 2U;

static float g_ch0Cycle[eog::kCycleSamples] ACTIVATION_BUF_ATTRIBUTE;
static float g_ch1Cycle[eog::kCycleSamples] ACTIVATION_BUF_ATTRIBUTE;
static float g_ch0Baseline[eog::kCycleSamples] ACTIVATION_BUF_ATTRIBUTE;
static float g_ch1Baseline[eog::kCycleSamples] ACTIVATION_BUF_ATTRIBUTE;
static float g_ch0Processed[eog::kCycleSamples] ACTIVATION_BUF_ATTRIBUTE;
static float g_ch1Processed[eog::kCycleSamples] ACTIVATION_BUF_ATTRIBUTE;
static char g_lineBuffer[kUartLineBufferSize] = {0};
static char g_wifiLineBuffer[128] = {0};
static size_t g_lineLength = 0;
static size_t g_wifiLineLength = 0;
static size_t g_cycleWriteIndex = 0;
static int g_wifiActiveLinkId = -1;
static bool g_wifiReady = false;
static bool g_wifiModuleReadySeen = false;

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
    if (label == nullptr)
    {
        return eog::kClassCount;
    }

    for (size_t i = 0; i < eog::kClassCount; ++i)
    {
        if (std::strcmp(eog::kLabels[i], label) == 0)
        {
            return i;
        }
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

void WifiProcessLine(const char* line)
{
    if ((line == nullptr) || (line[0] == '\0'))
    {
        return;
    }

    int linkId = -1;
    if (std::sscanf(line, "%d,CONNECT", &linkId) == 1)
    {
        g_wifiActiveLinkId = linkId;
        printf("[WiFi] Client connected on link %d\n", linkId);
        return;
    }

    if (std::sscanf(line, "%d,CLOSED", &linkId) == 1)
    {
        if (g_wifiActiveLinkId == linkId)
        {
            g_wifiActiveLinkId = -1;
        }
        printf("[WiFi] Client closed on link %d\n", linkId);
        return;
    }

    if (std::strstr(line, "ready") != nullptr)
    {
        g_wifiModuleReadySeen = true;
        printf("[WiFi] Module ready\n");
        return;
    }

    printf("[WiFi] %s\n", line);
}

void WifiPollRx()
{
    while (UART_IS_RX_READY(kWifiUart))
    {
        const char raw = static_cast<char>(UART_READ(kWifiUart));
        if (raw == '\r')
        {
            continue;
        }

        if (raw == '\n')
        {
            g_wifiLineBuffer[g_wifiLineLength] = '\0';
            WifiProcessLine(g_wifiLineBuffer);
            g_wifiLineLength = 0;
            continue;
        }

        if (g_wifiLineLength < (sizeof(g_wifiLineBuffer) - 1U))
        {
            g_wifiLineBuffer[g_wifiLineLength++] = raw;
        }
        else
        {
            g_wifiLineBuffer[sizeof(g_wifiLineBuffer) - 1U] = '\0';
            WifiProcessLine(g_wifiLineBuffer);
            g_wifiLineLength = 0;
        }
    }
}

void WifiWriteRaw(const char* text)
{
    if (text == nullptr)
    {
        return;
    }
    UART_Write(kWifiUart, reinterpret_cast<uint8_t*>(const_cast<char*>(text)), std::strlen(text));
}

bool WifiWaitForToken(const char* token, uint32_t timeoutMs)
{
    char recent[256] = {0};
    size_t recentLength = 0;
    const uint32_t iterations = timeoutMs;

    for (uint32_t i = 0; i < iterations; ++i)
    {
        while (UART_IS_RX_READY(kWifiUart))
        {
            const char raw = static_cast<char>(UART_READ(kWifiUart));

            if (recentLength < (sizeof(recent) - 1U))
            {
                recent[recentLength++] = raw;
            }
            else
            {
                std::memmove(recent, recent + 1, sizeof(recent) - 2U);
                recent[sizeof(recent) - 2U] = raw;
                recentLength = sizeof(recent) - 1U;
            }
            recent[recentLength] = '\0';

            if (raw == '\r')
            {
                continue;
            }

            if (raw == '\n')
            {
                g_wifiLineBuffer[g_wifiLineLength] = '\0';
                WifiProcessLine(g_wifiLineBuffer);
                g_wifiLineLength = 0;
            }
            else if (g_wifiLineLength < (sizeof(g_wifiLineBuffer) - 1U))
            {
                g_wifiLineBuffer[g_wifiLineLength++] = raw;
            }
            else
            {
                g_wifiLineBuffer[sizeof(g_wifiLineBuffer) - 1U] = '\0';
                WifiProcessLine(g_wifiLineBuffer);
                g_wifiLineLength = 0;
            }
        }

        if (std::strstr(recent, token) != nullptr)
        {
            return true;
        }

        CLK_SysTickDelay(1000U);
    }

    return false;
}

bool WifiSendCommand(const char* command, const char* expectToken, uint32_t timeoutMs)
{
    printf("[WiFi][TX] %s", command);
    WifiWriteRaw(command);
    const bool ok = WifiWaitForToken(expectToken, timeoutMs);
    if (!ok)
    {
        printf("[WiFi] Timeout waiting for [%s]\n", expectToken);
    }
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
    const uint32_t iterations = timeoutMs;
    for (uint32_t i = 0; i < iterations; ++i)
    {
        WifiPollRx();
        if (g_wifiModuleReadySeen)
        {
            return true;
        }
        CLK_SysTickDelay(1000U);
    }

    if (!g_wifiModuleReadySeen)
    {
        printf("[WiFi] Module ready token not observed\n");
    }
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

    if (!WifiWaitForReady(8000U))
    {
        return false;
    }
    CLK_SysTickDelay(kWifiCommandGapUs);

    if (!WifiSendCommand("AT\r\n", "OK", 2000U))
    {
        return false;
    }
    CLK_SysTickDelay(kWifiCommandGapUs);
    WifiSendCommand("ATE0\r\n", "OK", 2000U);
    CLK_SysTickDelay(kWifiCommandGapUs);
    WifiSendCommand("AT+GMR\r\n", "OK", 3000U);
    CLK_SysTickDelay(kWifiCommandGapUs);
    if (!WifiSendCommand("AT+CWMODE=2\r\n", "OK", 3000U))
    {
        return false;
    }
    CLK_SysTickDelay(kWifiCommandGapUs);

    std::snprintf(
        command,
        sizeof(command),
        "AT+CWSAP=\"%s\",\"%s\",5,3\r\n",
        kWifiSsid,
        kWifiPassword);
    if (!WifiSendCommand(command, "OK", 5000U))
    {
        return false;
    }
    CLK_SysTickDelay(kWifiCommandGapUs);

    if (!WifiSendCommand("AT+CIPMUX=1\r\n", "OK", 3000U))
    {
        return false;
    }
    CLK_SysTickDelay(kWifiCommandGapUs);
    WifiSendCommand("AT+CIPSERVER=0\r\n", "OK", 3000U);
    CLK_SysTickDelay(kWifiCommandGapUs);
    std::snprintf(command, sizeof(command), "AT+CIPSERVER=1,%u\r\n", kWifiServerPort);
    if (!WifiSendCommand(command, "OK", 5000U))
    {
        return false;
    }

    printf("[WiFi] SoftAP ready. SSID=%s PASS=%s PORT=%u\n",
           kWifiSsid,
           kWifiPassword,
           (unsigned)kWifiServerPort);
    return true;
}

bool WifiInitServer()
{
    for (size_t attempt = 0; attempt < kWifiInitRetryCount; ++attempt)
    {
        printf("[WiFi] Init attempt %u/%u\n",
               static_cast<unsigned>(attempt + 1U),
               static_cast<unsigned>(kWifiInitRetryCount));
        if (WifiTryInitServerOnce())
        {
            return true;
        }

        printf("[WiFi] Init attempt %u failed\n", static_cast<unsigned>(attempt + 1U));
    }

    return false;
}

void WifiSendDecisionForLabel(size_t labelIndex)
{
    if (!g_wifiReady)
    {
        return;
    }

    const char* label = eog::kLabels[labelIndex];
    char payload = '\0';

    if (std::strcmp(label, "right") == 0)
    {
        payload = '1';
    }
    else if (std::strcmp(label, "left") == 0)
    {
        payload = '0';
    }
    else
    {
        return;
    }

    if (g_wifiActiveLinkId < 0)
    {
        printf("[WiFi] No active TCP client. Dropped payload [%c]\n", payload);
        return;
    }

    char command[32] = {0};
    std::snprintf(command, sizeof(command), "AT+CIPSEND=%d,1\r\n", g_wifiActiveLinkId);
    if (!WifiSendCommand(command, ">", 2000U))
    {
        return;
    }

    char text[2] = {payload, '\0'};
    printf("[WiFi][DATA] %c\n", payload);
    WifiWriteRaw(text);
    WifiWaitForToken("SEND OK", 3000U);
}

void PrintStreamingHelp()
{
    printf("\nUART raw-cycle mode ready.\n");
    printf("Input UART: DEBUG_PORT / USB virtual COM, 115200 8N1\n");
    printf("Send raw EOG samples at 500 Hz as: ch0,ch1\n");
    printf("One inference uses exactly %u frames (%u ms).\n",
           (unsigned)eog::kCycleSamples,
           (unsigned)eog::kCycleDurationMs);
    printf("Board-side preprocessing:\n");
    printf("  drift removal : moving average %u ms\n", (unsigned)eog::kDriftWindowMs);
    printf("  normalization : per-cycle z-score\n");
    printf("  base window   : %u samples per inference\n",
           (unsigned)eog::kWindowSamples);
    printf("  sliding scan  : full cycle, stride %u samples\n",
           (unsigned)kSlidingWindowStrideSamples);
    printf("  legacy window : samples %u..%u (%u samples)\n",
           (unsigned)eog::kWindowStartSample,
           (unsigned)(eog::kWindowEndSample - 1),
           (unsigned)eog::kWindowSamples);
    printf("  final result  : aggregate all window scores into one class\n");
    printf("  control out   : use strongest left/right action window\n");
    printf("Commands: help | reset | infer\n");
    printf("Input and log share the same COM port in this build.\n");
}

bool TryParseTwoFloats(char* line, float& ch0, float& ch1)
{
    char* cursor = line;
    ch0 = std::strtof(cursor, &cursor);
    if (cursor == line)
    {
        return false;
    }

    while ((*cursor == ' ') || (*cursor == '\t') || (*cursor == ','))
    {
        ++cursor;
    }

    char* secondStart = cursor;
    ch1 = std::strtof(cursor, &cursor);
    if (cursor == secondStart)
    {
        return false;
    }

    while ((*cursor == ' ') || (*cursor == '\t'))
    {
        ++cursor;
    }

    return (*cursor == '\0');
}

bool PollUartLine(char* outLine)
{
    while (UART_IS_RX_READY(kSensorUart))
    {
        const char raw = static_cast<char>(UART_READ(kSensorUart));

        if (raw == '\r')
        {
            continue;
        }

        if (raw == '\n')
        {
            g_lineBuffer[g_lineLength] = '\0';
            std::memcpy(outLine, g_lineBuffer, g_lineLength + 1);
            g_lineLength = 0;
            return true;
        }

        if (g_lineLength < (kUartLineBufferSize - 1))
        {
            g_lineBuffer[g_lineLength++] = raw;
        }
        else
        {
            g_lineLength = 0;
            printf("Input line too long. Dropped.\n");
        }
    }

    return false;
}

void MovingAverage(
    const float* input,
    size_t length,
    size_t windowSize,
    float* output)
{
    if ((input == nullptr) || (output == nullptr) || (length == 0U))
    {
        return;
    }

    windowSize = std::max<size_t>(1U, windowSize);
    if (windowSize == 1U)
    {
        for (size_t i = 0; i < length; ++i)
        {
            output[i] = input[i];
        }
        return;
    }

    const size_t padLeft = windowSize / 2U;
    const size_t padRight = windowSize - 1U - padLeft;
    float runningSum = 0.0f;

    for (size_t k = 0; k < windowSize; ++k)
    {
        long long srcIndex = static_cast<long long>(k) - static_cast<long long>(padLeft);
        if (srcIndex < 0)
        {
            srcIndex = 0;
        }
        else if (srcIndex >= static_cast<long long>(length))
        {
            srcIndex = static_cast<long long>(length - 1U);
        }
        runningSum += input[static_cast<size_t>(srcIndex)];
    }

    for (size_t i = 0; i < length; ++i)
    {
        output[i] = runningSum / static_cast<float>(windowSize);

        long long removeIndex = static_cast<long long>(i) - static_cast<long long>(padLeft);
        if (removeIndex < 0)
        {
            removeIndex = 0;
        }
        else if (removeIndex >= static_cast<long long>(length))
        {
            removeIndex = static_cast<long long>(length - 1U);
        }

        long long addIndex =
            static_cast<long long>(i) + static_cast<long long>(padRight) + 1LL;
        if (addIndex < 0)
        {
            addIndex = 0;
        }
        else if (addIndex >= static_cast<long long>(length))
        {
            addIndex = static_cast<long long>(length - 1U);
        }

        runningSum -= input[static_cast<size_t>(removeIndex)];
        runningSum += input[static_cast<size_t>(addIndex)];
    }
}

void StandardizeCenteredSignal(
    const float* input,
    size_t length,
    size_t driftWindowSamples,
    float* scratchBaseline,
    float* output)
{
    MovingAverage(input, length, driftWindowSamples, scratchBaseline);

    float mean = 0.0f;
    for (size_t i = 0; i < length; ++i)
    {
        output[i] = input[i] - scratchBaseline[i];
        mean += output[i];
    }
    mean /= static_cast<float>(length);

    float variance = 0.0f;
    for (size_t i = 0; i < length; ++i)
    {
        const float centered = output[i] - mean;
        variance += centered * centered;
    }
    variance /= static_cast<float>(length);

    const float stddev = std::sqrt(std::max(variance, 1.0e-12f));
    for (size_t i = 0; i < length; ++i)
    {
        output[i] = (output[i] - mean) / stddev;
    }
}

bool PrepareInputTensorFromProcessedWindow(TfLiteTensor* inputTensor, size_t windowStart)
{
    if ((inputTensor == nullptr) || (inputTensor->data.int8 == nullptr))
    {
        return false;
    }

    if ((windowStart + eog::kWindowSamples) > eog::kCycleSamples)
    {
        return false;
    }

    size_t writeIndex = 0;
    for (size_t i = windowStart; i < (windowStart + eog::kWindowSamples); ++i)
    {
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
    for (size_t i = 1; i < logits.size(); ++i)
    {
        maxLogit = std::max(maxLogit, logits[i]);
    }

    float denom = 0.0f;
    float numer = 0.0f;
    for (size_t i = 0; i < logits.size(); ++i)
    {
        const float value = std::exp(logits[i] - maxLogit);
        denom += value;
        if (i == targetIdx)
        {
            numer = value;
        }
    }

    return (denom > 0.0f) ? (numer / denom) : 0.0f;
}

struct PredictionResult
{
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

    for (size_t i = 0; i < count; ++i)
    {
        result.quantized[i] = outputTensor->data.int8[i];
        result.logits[i] =
            (static_cast<int32_t>(outputTensor->data.int8[i]) - eog::kOutputZeroPoint) *
            eog::kOutputScale;
        if ((i == 0U) || (result.logits[i] > bestLogit))
        {
            bestLogit = result.logits[i];
            result.bestIdx = i;
        }
    }

    for (size_t i = 0; i < count; ++i)
    {
        result.probabilities[i] = SoftmaxProbability(result.logits, i);
    }

    result.bestProbability = result.probabilities[result.bestIdx];
    return result;
}

void PrintPrediction(const PredictionResult& result)
{
    const size_t count = eog::kClassCount;

    printf("\nPrediction probabilities:\n");
    for (size_t i = 0; i < count; ++i)
    {
        printf("  %-8s : %.4f (q=%d, logit=%.4f)\n",
               eog::kLabels[i],
               (double)result.probabilities[i],
               (int)result.quantized[i],
               (double)result.logits[i]);
    }

    printf("Predicted class: %s\n", eog::kLabels[result.bestIdx]);
}

bool RunInferenceOnCurrentCycle(arm::app::NNModel& model, TfLiteTensor* inputTensor)
{
    if (g_cycleWriteIndex != eog::kCycleSamples)
    {
        printf("Need %u frames, currently have %u.\n",
               (unsigned)eog::kCycleSamples,
               (unsigned)g_cycleWriteIndex);
        return true;
    }

    StandardizeCenteredSignal(
        g_ch0Cycle,
        eog::kCycleSamples,
        eog::kDriftWindowSamples,
        g_ch0Baseline,
        g_ch0Processed);
    StandardizeCenteredSignal(
        g_ch1Cycle,
        eog::kCycleSamples,
        eog::kDriftWindowSamples,
        g_ch1Baseline,
        g_ch1Processed);

    std::vector<size_t> windowStarts;
    for (size_t start = 0; (start + eog::kWindowSamples) <= eog::kCycleSamples; start += kSlidingWindowStrideSamples)
    {
        windowStarts.push_back(start);
    }

    const size_t lastWindowStart = eog::kCycleSamples - eog::kWindowSamples;
    if (windowStarts.empty() || windowStarts.back() != lastWindowStart)
    {
        windowStarts.push_back(lastWindowStart);
    }

    TfLiteTensor* outputTensor = model.GetOutputTensor(0);
    std::array<float, eog::kClassCount> summedProbabilities = {0.0f};
    std::array<float, eog::kClassCount> peakProbabilities = {0.0f};
    std::array<size_t, eog::kClassCount> voteCounts = {0U};
    std::array<size_t, eog::kClassCount> peakWindowStarts = {0U};
    std::array<PredictionResult, eog::kClassCount> peakWindowResults = {};
    std::array<bool, eog::kClassCount> havePeakWindow = {false};

    printf("\nSliding-window search:\n");
    printf("  window size : %u samples\n", (unsigned)eog::kWindowSamples);
    printf("  stride      : %u samples\n", (unsigned)kSlidingWindowStrideSamples);
    printf("  window count: %u\n", (unsigned)windowStarts.size());

    for (size_t windowIndex = 0; windowIndex < windowStarts.size(); ++windowIndex)
    {
        const size_t windowStart = windowStarts[windowIndex];
        const size_t windowEnd = windowStart + eog::kWindowSamples - 1U;

        if (!PrepareInputTensorFromProcessedWindow(inputTensor, windowStart))
        {
            printf_err("Failed to prepare sliding window input tensor.\n");
            return false;
        }

        if (!model.RunInference())
        {
            printf_err("Inference failed on sliding window.\n");
            return false;
        }

        const PredictionResult result = DecodePrediction(outputTensor);
        printf("  window %u [%u..%u] -> %-8s (conf=%.4f)\n",
               (unsigned)windowIndex,
               (unsigned)windowStart,
               (unsigned)windowEnd,
               eog::kLabels[result.bestIdx],
               (double)result.bestProbability);

        voteCounts[result.bestIdx] += 1U;
        for (size_t classIdx = 0; classIdx < eog::kClassCount; ++classIdx)
        {
            summedProbabilities[classIdx] += result.probabilities[classIdx];
            if (!havePeakWindow[classIdx] ||
                (result.probabilities[classIdx] > peakProbabilities[classIdx]))
            {
                peakProbabilities[classIdx] = result.probabilities[classIdx];
                peakWindowStarts[classIdx] = windowStart;
                peakWindowResults[classIdx] = result;
                havePeakWindow[classIdx] = true;
            }
        }
    }

    size_t finalIdx = 0U;
    for (size_t classIdx = 1; classIdx < eog::kClassCount; ++classIdx)
    {
        if (summedProbabilities[classIdx] > summedProbabilities[finalIdx])
        {
            finalIdx = classIdx;
            continue;
        }

        if (summedProbabilities[classIdx] == summedProbabilities[finalIdx])
        {
            if (peakProbabilities[classIdx] > peakProbabilities[finalIdx])
            {
                finalIdx = classIdx;
                continue;
            }

            if ((peakProbabilities[classIdx] == peakProbabilities[finalIdx]) &&
                (voteCounts[classIdx] > voteCounts[finalIdx]))
            {
                finalIdx = classIdx;
            }
        }
    }

    printf("\nAggregated sliding-window scores:\n");
    for (size_t classIdx = 0; classIdx < eog::kClassCount; ++classIdx)
    {
        const float meanProbability =
            summedProbabilities[classIdx] / static_cast<float>(windowStarts.size());
        printf("  %-8s : mean=%.4f peak=%.4f votes=%u peakWindow=[%u..%u]\n",
               eog::kLabels[classIdx],
               (double)meanProbability,
               (double)peakProbabilities[classIdx],
               (unsigned)voteCounts[classIdx],
               (unsigned)peakWindowStarts[classIdx],
               (unsigned)(peakWindowStarts[classIdx] + eog::kWindowSamples - 1U));
    }

    printf("\nFinal class after sliding-window aggregation: %s\n",
           eog::kLabels[finalIdx]);
    printf("Peak window for final class: [%u..%u]\n",
           (unsigned)peakWindowStarts[finalIdx],
           (unsigned)(peakWindowStarts[finalIdx] + eog::kWindowSamples - 1U));
    PrintPrediction(peakWindowResults[finalIdx]);

    const size_t leftIdx = FindLabelIndex("left");
    const size_t rightIdx = FindLabelIndex("right");
    size_t controlIdx = eog::kClassCount;

    if ((leftIdx < eog::kClassCount) && (rightIdx < eog::kClassCount))
    {
        controlIdx = (peakProbabilities[rightIdx] > peakProbabilities[leftIdx]) ?
            rightIdx :
            leftIdx;
    }

    if ((controlIdx < eog::kClassCount) &&
        (peakProbabilities[controlIdx] >= kControlDecisionMinPeakProbability) &&
        (voteCounts[controlIdx] >= kControlDecisionMinVotes))
    {
        printf("\nControl decision: %s (peak=%.4f, votes=%u, window=[%u..%u])\n",
               eog::kLabels[controlIdx],
               (double)peakProbabilities[controlIdx],
               (unsigned)voteCounts[controlIdx],
               (unsigned)peakWindowStarts[controlIdx],
               (unsigned)(peakWindowStarts[controlIdx] + eog::kWindowSamples - 1U));
        WifiSendDecisionForLabel(controlIdx);
    }
    else
    {
        printf("\nControl decision: suppressed");
        if (controlIdx < eog::kClassCount)
        {
            printf(" (best action=%s, peak=%.4f, votes=%u, need peak>=%.2f and votes>=%u)",
                   eog::kLabels[controlIdx],
                   (double)peakProbabilities[controlIdx],
                   (unsigned)voteCounts[controlIdx],
                   (double)kControlDecisionMinPeakProbability,
                   (unsigned)kControlDecisionMinVotes);
        }
        printf("\n");
    }

    return true;
}

bool HandleLine(arm::app::NNModel& model, TfLiteTensor* inputTensor, char* line)
{
    if (std::strcmp(line, "help") == 0)
    {
        PrintStreamingHelp();
        return true;
    }

    if (std::strcmp(line, "reset") == 0)
    {
        ResetCycleBuffer();
        printf("Cycle buffer cleared.\n");
        return true;
    }

    if (std::strcmp(line, "infer") == 0)
    {
        return RunInferenceOnCurrentCycle(model, inputTensor);
    }

    float ch0 = 0.0f;
    float ch1 = 0.0f;
    if (!TryParseTwoFloats(line, ch0, ch1))
    {
        printf("Ignored line. Use: ch0,ch1 or ch0 ch1\n");
        return true;
    }

    if (g_cycleWriteIndex >= eog::kCycleSamples)
    {
        printf("Cycle already full. Running inference and resetting.\n");
        if (!RunInferenceOnCurrentCycle(model, inputTensor))
        {
            return false;
        }
        ResetCycleBuffer();
    }

    g_ch0Cycle[g_cycleWriteIndex] = ch0;
    g_ch1Cycle[g_cycleWriteIndex] = ch1;
    ++g_cycleWriteIndex;

    if ((g_cycleWriteIndex % 250U) == 0U || g_cycleWriteIndex == eog::kCycleSamples)
    {
        printf("Buffered %u / %u frames\r\n",
               (unsigned)g_cycleWriteIndex,
               (unsigned)eog::kCycleSamples);
    }

    if (g_cycleWriteIndex == eog::kCycleSamples)
    {
        const bool ok = RunInferenceOnCurrentCycle(model, inputTensor);
        ResetCycleBuffer();
        return ok;
    }

    return true;
}
} /* namespace */

int main()
{
    BoardInit();

    arm::app::NNModel model;
    if (!model.Init(arm::app::tensorArena,
                    sizeof(arm::app::tensorArena),
                    arm::app::nn::GetModelPointer(),
                    arm::app::nn::GetModelLen()))
    {
        printf_err("Failed to initialise EOG model.\n");
        return 1;
    }

    info("Tensor arena cache policy: WTRA\n");
    const std::vector<ARM_MPU_Region_t> mpuConfig = {
        {
            ARM_MPU_RBAR(((unsigned int)arm::app::tensorArena), ARM_MPU_SH_NON, 0, 1, 1),
            ARM_MPU_RLAR((((unsigned int)arm::app::tensorArena) + ACTIVATION_BUF_SZ - 1),
                         eMPU_ATTR_CACHEABLE_WTRA),
        },
    };
    InitPreDefMPURegion(&mpuConfig[0], mpuConfig.size());

    TfLiteTensor* inputTensor = model.GetInputTensor(0);
    TfLiteTensor* outputTensor = model.GetOutputTensor(0);

    printf("\n=== EOG 1D-CNN on M55M1 ===\n");
    printf("Model size : %lu bytes\n", (unsigned long)arm::app::nn::GetModelLen());
    printf("Input shape: [1, %u, %u]\n",
           (unsigned)eog::kInputFrames,
           (unsigned)eog::kInputChannels);
    printf("Cycle size : %u raw frames (%u ms @ %u Hz)\n",
           (unsigned)eog::kCycleSamples,
           (unsigned)eog::kCycleDurationMs,
           (unsigned)eog::kBoardSampleRateHz);
    printf("Output size: %lu bytes\n", (unsigned long)outputTensor->bytes);
    printf("Mode       : %s\n",
#if defined(EOG_USE_ETHOS_U)
           "Ethos-U / Vela model"
#else
           "TFLM CPU model"
#endif
    );
    g_wifiReady = WifiInitServer();
    if (!g_wifiReady)
    {
        printf("[WiFi] Init failed. Inference will continue without network output.\n");
    }
    PrintStreamingHelp();
    ResetCycleBuffer();

    char line[kUartLineBufferSize] = {0};

    while (1)
    {
        WifiPollRx();
        if (PollUartLine(line))
        {
            if (!HandleLine(model, inputTensor, line))
            {
                return 2;
            }
        }
    }
}
