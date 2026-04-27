#include <cinttypes>
#include <cstdint>
#include <cstdio>

#include "eog_board_inference.h"
#include "eog_model_ethosu_u55_256_data.h"

// Replace these includes with the paths used by your M55M1 SDK / TFLM port.
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

namespace {

constexpr int kTensorArenaSize = 256 * 1024;
alignas(16) uint8_t g_tensor_arena[kTensorArenaSize];

// TODO: replace this stub with real ADC / DMA data for one 4-second cycle.
void AcquireCycle(float* ch1_buffer, float* ch2_buffer, int sample_count) {
  for (int i = 0; i < sample_count; ++i) {
    ch1_buffer[i] = 0.0f;
    ch2_buffer[i] = 0.0f;
  }
}

}  // namespace

int main() {
  tflite::InitializeTarget();

  const tflite::Model* model = tflite::GetModel(g_eog_model_ethosu_u55_256_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    std::printf("Model schema mismatch: %d vs %d\n", model->version(), TFLITE_SCHEMA_VERSION);
    return 1;
  }

  tflite::MicroMutableOpResolver<16> resolver;
  // If your Ethos-U port uses a dedicated registration helper, add it here.
  // Example:
  // resolver.AddEthosU();

  tflite::MicroInterpreter interpreter(model, resolver, g_tensor_arena, kTensorArenaSize);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    std::printf("AllocateTensors failed\n");
    return 1;
  }

  TfLiteTensor* input = interpreter.input(0);
  TfLiteTensor* output = interpreter.output(0);
  if (!input || !output) {
    std::printf("Interpreter tensors unavailable\n");
    return 1;
  }

  float ch1_cycle[eog::kCycleSamples];
  float ch2_cycle[eog::kCycleSamples];
  AcquireCycle(ch1_cycle, ch2_cycle, eog::kCycleSamples);

  if (!eog::PrepareInputTensor(
          ch1_cycle,
          ch2_cycle,
          eog::kCycleSamples,
          input->data.int8,
          eog::kWindowSamples * 2)) {
    std::printf("Input preparation failed\n");
    return 1;
  }

  if (interpreter.Invoke() != kTfLiteOk) {
    std::printf("Invoke failed\n");
    return 1;
  }

  const auto result = eog::DecodeOutput(
      output->data.int8,
      output->bytes,
      0.0586693100631237f,
      5);

  std::printf("Predicted label: %s\n", eog::LabelFromIndex(result.label_index));
  std::printf("Confidence: %.4f\n", result.confidence);
  for (int i = 0; i < eog::kNumClasses; ++i) {
    std::printf("  %s: %.4f\n", eog::LabelFromIndex(i), result.probabilities[i]);
  }
  std::printf("Model bytes: %" PRIu32 "\n", g_eog_model_ethosu_u55_256_tflite_len);
  return 0;
}
