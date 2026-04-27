#pragma once

#include <cstddef>
#include <cstdint>

namespace eog {

constexpr int kBoardSampleRateHz = 500;
constexpr int kCycleDurationMs = 4000;
constexpr int kCycleSamples = kBoardSampleRateHz * kCycleDurationMs / 1000;
constexpr int kWindowDurationMs = 1500;
constexpr int kWindowSamples = kBoardSampleRateHz * kWindowDurationMs / 1000;
constexpr int kWindowStartSample = 500;
constexpr int kWindowEndSample = kWindowStartSample + kWindowSamples;
constexpr int kDriftWindowMs = 600;
constexpr int kDriftWindowSamples = kBoardSampleRateHz * kDriftWindowMs / 1000;
constexpr int kInputZeroPoint = 21;
constexpr float kInputScale = 0.08188150078058243f;
constexpr int kNumClasses = 5;

struct PredictionResult {
  int label_index;
  float confidence;
  float probabilities[kNumClasses];
};

// Convert one 4-second raw cycle of CH1/CH2 samples into the quantized
// [1, 2000, 2] int8 tensor expected by the deployed CNN.
bool PrepareInputTensor(
    const float* ch1_cycle,
    const float* ch2_cycle,
    int cycle_samples,
    int8_t* output_tensor,
    int output_elements);

// Convert int8 output logits/probabilities to a friendly result.
PredictionResult DecodeOutput(
    const int8_t* output_tensor,
    int output_elements,
    float output_scale,
    int output_zero_point);

const char* LabelFromIndex(int index);

}  // namespace eog
