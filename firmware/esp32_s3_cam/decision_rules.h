#pragma once

#if defined(ARDUINO)
  #include <Arduino.h>
#else
  #include <cstdint>
  #include <cmath>
  #include <algorithm>
#endif

// Mirrors configs/decision.yaml and src/objectdetection/decision.py.
// Keep these thresholds identical so CI evaluation matches on-device behavior.

enum class Verdict : uint8_t {
  SUGAR_BAG = 0,
  WRONG_ITEM = 1,
  EMPTY_TRIGGER = 2,
  CHECK_ITEM = 3,
};

struct DecisionThresholds {
  float sugar_min_prob = 0.85f;
  float sugar_min_margin = 0.30f;
  float empty_min_prob = 0.70f;
  float min_luma = 35.0f;
  float max_luma = 225.0f;
};

struct DecisionOutput {
  Verdict verdict;
  const char* status_str;
  const char* label;
  uint8_t conf_pct;
};

inline uint8_t toPct(float p) {
  if (p < 0.0f) return 0;
  if (p > 1.0f) return 100;
  return static_cast<uint8_t>(std::lround(p * 100.0f));
}

inline DecisionOutput decideItem(
    float p_sugar,
    float p_wrong,
    float p_empty,
    float mean_luma,
    const DecisionThresholds& th = DecisionThresholds{}) {
  if (mean_luma < th.min_luma || mean_luma > th.max_luma) {
    return {Verdict::CHECK_ITEM, "CHECK_ITEM", "lighting_error", 0};
  }

  if (p_empty >= th.empty_min_prob && p_empty > p_sugar && p_empty > p_wrong) {
    return {Verdict::EMPTY_TRIGGER, "EMPTY_TRIGGER", "empty_belt", toPct(p_empty)};
  }

  const float max_other = (p_wrong > p_empty) ? p_wrong : p_empty;
  const float sugar_margin = p_sugar - max_other;
  if (p_sugar >= th.sugar_min_prob && sugar_margin >= th.sugar_min_margin) {
    return {Verdict::SUGAR_BAG, "SUGAR_BAG", "sugar_bag", toPct(p_sugar)};
  }

  if (p_wrong >= p_sugar && p_wrong >= p_empty) {
    return {Verdict::WRONG_ITEM, "WRONG_ITEM", "wrong_item", toPct(p_wrong)};
  }

  const float max_any = (p_sugar > max_other) ? p_sugar : max_other;
  return {Verdict::WRONG_ITEM, "WRONG_ITEM", "unknown", toPct(max_any)};
}
