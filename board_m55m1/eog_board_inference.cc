#include "eog_board_inference.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace eog {
namespace {

constexpr std::array<const char*, kNumClasses> kLabels = {
    "blink",
    "down",
    "left",
    "right",
    "up",
};

float ClampFloat(float value, float low, float high) {
  return std::max(low, std::min(value, high));
}

void MovingAverage(
    const float* input,
    int length,
    int window_size,
    float* output) {
  if (length <= 0) {
    return;
  }
  window_size = std::max(1, window_size);
  if (window_size == 1) {
    for (int i = 0; i < length; ++i) {
      output[i] = input[i];
    }
    return;
  }

  const int pad_left = window_size / 2;
  const int pad_right = window_size - 1 - pad_left;
  float running_sum = 0.0f;

  for (int i = -pad_left; i < window_size - pad_left; ++i) {
    const int clamped_index = std::max(0, std::min(length - 1, i));
    running_sum += input[clamped_index];
  }

  for (int i = 0; i < length; ++i) {
    output[i] = running_sum / static_cast<float>(window_size);
    const int remove_index = std::max(0, std::min(length - 1, i - pad_left));
    const int add_index = std::max(0, std::min(length - 1, i + pad_right + 1));
    running_sum -= input[remove_index];
    running_sum += input[add_index];
  }
}

void StandardizeCenteredSignal(
    const float* input,
    int length,
    int drift_window_samples,
    float* output) {
  std::array<float, kCycleSamples> baseline{};
  MovingAverage(input, length, drift_window_samples, baseline.data());

  float mean = 0.0f;
  for (int i = 0; i < length; ++i) {
    output[i] = input[i] - baseline[i];
    mean += output[i];
  }
  mean /= static_cast<float>(length);

  float variance = 0.0f;
  for (int i = 0; i < length; ++i) {
    const float centered = output[i] - mean;
    variance += centered * centered;
  }
  variance /= static_cast<float>(length);
  const float stddev = std::sqrt(std::max(variance, 1e-12f));

  for (int i = 0; i < length; ++i) {
    output[i] = (output[i] - mean) / stddev;
  }
}

float SoftmaxConfidence(const float* logits, int length, int target_index) {
  float max_logit = logits[0];
  for (int i = 1; i < length; ++i) {
    max_logit = std::max(max_logit, logits[i]);
  }

  float denom = 0.0f;
  float numer = 0.0f;
  for (int i = 0; i < length; ++i) {
    const float value = std::exp(logits[i] - max_logit);
    denom += value;
    if (i == target_index) {
      numer = value;
    }
  }
  return denom > 0.0f ? numer / denom : 0.0f;
}

}  // namespace

bool PrepareInputTensor(
    const float* ch1_cycle,
    const float* ch2_cycle,
    int cycle_samples,
    int8_t* output_tensor,
    int output_elements) {
  if (!ch1_cycle || !ch2_cycle || !output_tensor) {
    return false;
  }
  if (cycle_samples != kCycleSamples || output_elements != kWindowSamples * 2) {
    return false;
  }

  std::array<float, kCycleSamples> ch1_processed{};
  std::array<float, kCycleSamples> ch2_processed{};
  StandardizeCenteredSignal(
      ch1_cycle,
      cycle_samples,
      kDriftWindowSamples,
      ch1_processed.data());
  StandardizeCenteredSignal(
      ch2_cycle,
      cycle_samples,
      kDriftWindowSamples,
      ch2_processed.data());

  int write_index = 0;
  for (int i = kWindowStartSample; i < kWindowEndSample; ++i) {
    const float q1 = std::round(ch1_processed[i] / kInputScale) + kInputZeroPoint;
    const float q2 = std::round(ch2_processed[i] / kInputScale) + kInputZeroPoint;
    output_tensor[write_index++] = static_cast<int8_t>(ClampFloat(q1, -128.0f, 127.0f));
    output_tensor[write_index++] = static_cast<int8_t>(ClampFloat(q2, -128.0f, 127.0f));
  }
  return true;
}

PredictionResult DecodeOutput(
    const int8_t* output_tensor,
    int output_elements,
    float output_scale,
    int output_zero_point) {
  PredictionResult result{};
  result.label_index = 0;
  result.confidence = 0.0f;

  std::array<float, kNumClasses> logits{};
  const int count = std::min(output_elements, kNumClasses);
  for (int i = 0; i < count; ++i) {
    logits[i] =
        (static_cast<int>(output_tensor[i]) - output_zero_point) * output_scale;
  }

  int best_index = 0;
  float best_value = logits[0];
  for (int i = 1; i < count; ++i) {
    if (logits[i] > best_value) {
      best_value = logits[i];
      best_index = i;
    }
  }

  for (int i = 0; i < count; ++i) {
    result.probabilities[i] = SoftmaxConfidence(logits.data(), count, i);
  }
  result.label_index = best_index;
  result.confidence = result.probabilities[best_index];
  return result;
}

const char* LabelFromIndex(int index) {
  if (index < 0 || index >= kNumClasses) {
    return "unknown";
  }
  return kLabels[index];
}

}  // namespace eog
