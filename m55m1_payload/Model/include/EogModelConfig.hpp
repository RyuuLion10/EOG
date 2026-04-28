#ifndef EOG_MODEL_CONFIG_HPP
#define EOG_MODEL_CONFIG_HPP

#include <cstddef>
#include <cstdint>

namespace eog
{
static constexpr size_t kBoardSampleRateHz = 500;
static constexpr size_t kCycleDurationMs = 4000;
static constexpr size_t kCycleSamples =
    (kBoardSampleRateHz * kCycleDurationMs) / 1000;

static constexpr size_t kWindowDurationMs = 1500;
static constexpr size_t kWindowSamples =
    (kBoardSampleRateHz * kWindowDurationMs) / 1000;
static constexpr size_t kWindowStartSample = 500;
static constexpr size_t kWindowEndSample = kWindowStartSample + kWindowSamples;

static constexpr size_t kDriftWindowMs = 600;
static constexpr size_t kDriftWindowSamples =
    (kBoardSampleRateHz * kDriftWindowMs) / 1000;

static constexpr size_t kInputFrames = kWindowSamples;
static constexpr size_t kInputChannels = 2;
static constexpr size_t kInputElementCount = kInputFrames * kInputChannels;
static constexpr size_t kClassCount = 5;

static constexpr float kInputScale = 0.08188153058290482f;
static constexpr int32_t kInputZeroPoint = 21;
static constexpr float kOutputScale = 0.04140302538871765f;
static constexpr int32_t kOutputZeroPoint = 0;

static constexpr const char* kLabels[kClassCount] = {
    "blink",
    "down",
    "left",
    "right",
    "up"
};
} /* namespace eog */

#endif /* EOG_MODEL_CONFIG_HPP */
