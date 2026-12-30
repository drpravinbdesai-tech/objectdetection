/*
 * Factory-Grade Standalone Sugar Bag Counter & Wrong-Item Detector
 * Board: ESP32-S3-WROOM-1 (N16R8) CAM — 16 MB Flash, 8 MB Octal PSRAM, OV2640, MicroSD
 *
 * Operating Modes:
 *   CAPTURE_MODE = 1 -> Data Collection Mode: saves every IR-triggered conveyor photo to /dataset/
 *   CAPTURE_MODE = 0 -> Production RUN Mode: runs INT8 TensorFlow Lite Micro classifier directly
 *                       on ESP32-S3-CAM, applies open-set safety rules (decision_rules.h), archives
 *                       wrong-item JPEGs + CSV audit rows to /wrong/, and sends checksummed
 *                       $RES / $HB packets to Arduino Uno over 9600-baud UART.
 *
 * Bidirectional Sync:
 *   When the operator holds the ACK/Reset button on Arduino Uno for 3 seconds, the Uno sends
 *   $CMD,RESET*CS back to ESP32-S3-CAM so both boards zero shift counters together.
 *
 * USB Serial Diagnostic Commands (115200 baud, newline-terminated):
 *   STATUS -> print uptime, mode, SD state, counters, PSRAM free bytes, TFLM status
 *   TEST   -> force a single camera capture + inference (or SD save) right now
 *   RESET  -> zero sugar_total, wrong_total, and seq_num (and sync Uno via $RES)
 *   HELP   -> list available commands
 *
 * Arduino IDE Settings:
 *   Board:            ESP32S3 Dev Module
 *   Flash Size:       16MB (128Mb)
 *   PSRAM:            OPI PSRAM
 *   Partition Scheme: Huge APP (3MB No OTA/1MB SPIFFS) or 16M Flash (3MB APP/9.9MB FATFS)
 *   USB CDC On Boot:  Enabled
 *
 * Libraries (for CAPTURE_MODE = 0):
 *   - Chirale_TensorFlowLite (or compatible ESP32 TFLite Micro library providing
 *     <TensorFlowLite.h> + tflite::MicroInterpreter + tflite::AllOpsResolver)
 *   - Built-in: esp_camera, SD_MMC, FS, esp_task_wdt, Preferences
 *
 * Power & Isolation:
 *   - Dedicated DIN-rail 5V / 2.4A SMPS (e.g., Mean Well HDR-15-5) + 470uF + 0.1uF caps.
 *   - Industrial 12-24V NPN photoelectric sensor (e.g., Omron E3Z) via PC817 optocoupler -> GPIO 1.
 *   - Arduino Uno TX (D11, 5V) -> 1k/2k divider or PC817 Ch2 -> GPIO 42 (3.3V RX).
 */

#include <Arduino.h>
#include <Preferences.h>
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_task_wdt.h"
#include "FS.h"
#include "SD_MMC.h"

#include "board_pins.h"
#include "decision_rules.h"
#include "protocol.h"

// =====================================================================
// User-Configurable Site Parameters (Tune using Sheet 4 of Excel BOM)
// =====================================================================
#define CAPTURE_MODE         1       // 1 = save dataset photos to SD; 0 = live INT8 TinyML RUN mode
#define MODEL_INPUT_SIZE    96       // Must match configs/train_tinyml.yaml (96 or 128)
#define IR_ACTIVE_STATE    LOW       // NPN photoelectric sensor via PC817 pulls LOW on bag detect
#define DEBUG_PRINT_PROBS    1       // 1 = print raw class probabilities on USB Serial

// Optional manual exposure lock once IP65 24V LED bar lighting is mounted (0 = auto, 1 = locked)
#define LOCK_MANUAL_EXPOSURE 0
#define MANUAL_AEC_VALUE   180       // Typical 0..1200; lower = faster shutter / less motion blur
#define MANUAL_AGC_GAIN      4       // Typical 0..30

// Conveyor Timing (paste values from Timing & Sizing Calc sheet in docs/sugar_bag_conveyor_bom.xlsx):
const uint32_t DEBOUNCE_MS      = 50;   // Filter optical chatter / bag flap flutter
const uint32_t TRIGGER_DELAY_MS = 0;    // d_offset / v_belt (0 if IR aligned with camera center)
const uint32_t COOLDOWN_MS      = 950;  // ~0.6 * (bag_length / belt_speed), prevents double-counting
const uint32_t REARM_CLEAR_MS   = 100;  // IR must stay clear continuously before re-arming
const uint32_t HEARTBEAT_MS     = 2000; // $HB interval sent to Arduino Uno
const uint32_t WDT_TIMEOUT_S    = 10;   // Hardware watchdog timeout
const size_t   TENSOR_ARENA_SZ  = 768 * 1024; // 768 KB allocated in 8 MB Octal PSRAM

// =====================================================================
// TensorFlow Lite Micro Setup (Active when CAPTURE_MODE == 0)
// =====================================================================
#if CAPTURE_MODE == 0
  #include "model_data.h"
  #include <Chirale_TensorFlowLite.h>
  #include "tensorflow/lite/micro/all_ops_resolver.h"
  #include "tensorflow/lite/micro/micro_interpreter.h"
  #include "tensorflow/lite/schema/schema_generated.h"

  namespace {
    const tflite::Model* g_tfl_model = nullptr;
    tflite::MicroInterpreter* g_interpreter = nullptr;
    TfLiteTensor* g_input = nullptr;
    TfLiteTensor* g_output = nullptr;
    uint8_t* g_tensor_arena = nullptr;
    bool g_tflm_ready = false;
  }  // namespace

  bool initTFLM() {
    g_tensor_arena = static_cast<uint8_t*>(
        heap_caps_malloc(TENSOR_ARENA_SZ, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!g_tensor_arena) {
      Serial.println("[ERR] Failed to allocate TFLM tensor arena in PSRAM");
      return false;
    }

    g_tfl_model = tflite::GetModel(g_model_data);
    if (g_tfl_model->version() != TFLITE_SCHEMA_VERSION) {
      Serial.printf(
          "[ERR] Model schema version %lu != supported %d\n",
          static_cast<unsigned long>(g_tfl_model->version()),
          TFLITE_SCHEMA_VERSION);
      return false;
    }

    static tflite::AllOpsResolver resolver;
    static tflite::MicroInterpreter static_interpreter(
        g_tfl_model, resolver, g_tensor_arena, TENSOR_ARENA_SZ);
    g_interpreter = &static_interpreter;

    if (g_interpreter->AllocateTensors() != kTfLiteOk) {
      Serial.println("[ERR] TFLM AllocateTensors() failed — increase TENSOR_ARENA_SZ");
      return false;
    }

    g_input = g_interpreter->input(0);
    g_output = g_interpreter->output(0);
    if (!g_input || !g_output) {
      Serial.println("[ERR] Invalid TFLM input/output tensor pointers");
      return false;
    }

    const int expected_elems = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3;
    if (g_input->bytes < static_cast<size_t>(expected_elems)) {
      Serial.printf("[ERR] Input tensor bytes (%u) < expected (%d)\n",
                    static_cast<unsigned>(g_input->bytes), expected_elems);
      return false;
    }

    Serial.printf(
        "[TFLM] Ready | arena_used=%u/%u bytes | in_type=%d | out_type=%d | model_bytes=%u\n",
        static_cast<unsigned>(g_interpreter->arena_used_bytes()),
        static_cast<unsigned>(TENSOR_ARENA_SZ),
        static_cast<int>(g_input->type),
        static_cast<int>(g_output->type),
        static_cast<unsigned>(g_model_data_len));
    return true;
  }

  bool runModelInference(
      const uint8_t* rgb_input,
      float& p_sugar,
      float& p_wrong,
      float& p_empty) {
    if (!g_tflm_ready || !g_input || !g_output) {
      p_sugar = 0.0f;
      p_wrong = 0.0f;
      p_empty = 0.0f;
      return false;
    }

    const int total_vals = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3;
    if (g_input->type == kTfLiteInt8) {
      const float in_scale = g_input->params.scale;
      const int32_t in_zero = g_input->params.zero_point;
      int8_t* dst = g_input->data.int8;
      for (int i = 0; i < total_vals; ++i) {
        int32_t q = static_cast<int32_t>(lroundf(static_cast<float>(rgb_input[i]) / in_scale)) + in_zero;
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        dst[i] = static_cast<int8_t>(q);
      }
    } else if (g_input->type == kTfLiteUInt8) {
      memcpy(g_input->data.uint8, rgb_input, static_cast<size_t>(total_vals));
    } else if (g_input->type == kTfLiteFloat32) {
      float* dst = g_input->data.f;
      for (int i = 0; i < total_vals; ++i) {
        dst[i] = static_cast<float>(rgb_input[i]);
      }
    } else {
      Serial.printf("[ERR] Unsupported input tensor type: %d\n", static_cast<int>(g_input->type));
      return false;
    }

    if (g_interpreter->Invoke() != kTfLiteOk) {
      Serial.println("[ERR] TFLM Invoke() failed");
      return false;
    }

    // Class order matches configs/dataset.example.yaml: [0]=sugar_bag, [1]=wrong_item, [2]=empty_belt
    float probs[3] = {0.0f, 0.0f, 0.0f};
    if (g_output->type == kTfLiteInt8) {
      const float out_scale = g_output->params.scale;
      const int32_t out_zero = g_output->params.zero_point;
      for (int i = 0; i < 3; ++i) {
        probs[i] = (static_cast<float>(g_output->data.int8[i]) - static_cast<float>(out_zero)) * out_scale;
      }
    } else if (g_output->type == kTfLiteUInt8) {
      const float out_scale = g_output->params.scale;
      const int32_t out_zero = g_output->params.zero_point;
      for (int i = 0; i < 3; ++i) {
        probs[i] = (static_cast<float>(g_output->data.uint8[i]) - static_cast<float>(out_zero)) * out_scale;
      }
    } else if (g_output->type == kTfLiteFloat32) {
      for (int i = 0; i < 3; ++i) {
        probs[i] = g_output->data.f[i];
      }
    }

    p_sugar = probs[0];
    p_wrong = probs[1];
    p_empty = probs[2];
    return true;
  }
#else
  namespace { bool g_tflm_ready = false; }
  bool initTFLM() { return true; }
  bool runModelInference(const uint8_t*, float& p_s, float& p_w, float& p_e) {
    p_s = p_w = p_e = 0.0f;
    return false;
  }
#endif

// =====================================================================
// State Machine & Persistent Counters
// =====================================================================
enum class TriggerState : uint8_t {
  ARMED,
  DEBOUNCE,
  DELAY_WAIT,
  COOLDOWN,
  WAIT_CLEAR,
};

HardwareSerial UnoSerial(1);
Preferences prefs;

TriggerState state = TriggerState::ARMED;
uint32_t state_ts = 0;
uint32_t last_hb_ts = 0;
uint32_t seq_num = 0;
uint32_t sugar_total = 0;
uint32_t wrong_total = 0;
uint32_t last_nvs_saved = 0;
bool sd_ready = false;
bool cam_ready = false;

char uno_rx_buf[96];
uint8_t uno_rx_len = 0;
char usb_rx_buf[64];
uint8_t usb_rx_len = 0;

static DecisionThresholds g_thresholds;

void loadCountersNVS() {
  prefs.begin("sugar_cnt", false);
  sugar_total = prefs.getUInt("sugar", 0);
  wrong_total = prefs.getUInt("wrong", 0);
  seq_num = prefs.getUInt("seq", 0);
  last_nvs_saved = sugar_total + wrong_total;
}

void saveCountersNVS(bool force = false) {
  const uint32_t total = sugar_total + wrong_total;
  if (!force && (total - last_nvs_saved) < 5) return;
  prefs.putUInt("sugar", sugar_total);
  prefs.putUInt("wrong", wrong_total);
  prefs.putUInt("seq", seq_num);
  last_nvs_saved = total;
}

void resetCounters(const char* source) {
  sugar_total = 0;
  wrong_total = 0;
  seq_num = 0;
  saveCountersNVS(true);
  sendResultPacket(UnoSerial, 0, "EMPTY_TRIGGER", "reset", 0, 0, 0);
  Serial.printf("[RESET] Counters cleared by %s\n", source);
}

// =====================================================================
// Camera & MicroSD Initialization
// =====================================================================
bool initCamera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = CAM_PIN_Y2;
  config.pin_d1 = CAM_PIN_Y3;
  config.pin_d2 = CAM_PIN_Y4;
  config.pin_d3 = CAM_PIN_Y5;
  config.pin_d4 = CAM_PIN_Y6;
  config.pin_d5 = CAM_PIN_Y7;
  config.pin_d6 = CAM_PIN_Y8;
  config.pin_d7 = CAM_PIN_Y9;
  config.pin_xclk = CAM_PIN_XCLK;
  config.pin_pclk = CAM_PIN_PCLK;
  config.pin_vsync = CAM_PIN_VSYNC;
  config.pin_href = CAM_PIN_HREF;
  config.pin_sccb_sda = CAM_PIN_SIOD;
  config.pin_sccb_scl = CAM_PIN_SIOC;
  config.pin_pwdn = CAM_PIN_PWDN;
  config.pin_reset = CAM_PIN_RESET;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_RGB565;  // Raw pixels for fast resize + luma check
  config.frame_size = FRAMESIZE_QVGA;      // 320x240
  config.fb_count = 2;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_LATEST;
  config.jpeg_quality = 12;

  if (esp_camera_init(&config) != ESP_OK) {
    Serial.println("[ERR] Camera init failed — check OV2640 ribbon & board_pins.h");
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (s != nullptr) {
    s->set_brightness(s, 0);
    s->set_contrast(s, 0);
#if LOCK_MANUAL_EXPOSURE
    s->set_exposure_ctrl(s, 0);
    s->set_aec_value(s, MANUAL_AEC_VALUE);
    s->set_gain_ctrl(s, 0);
    s->set_agc_gain(s, MANUAL_AGC_GAIN);
    s->set_whitebal(s, 0);
#else
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_exposure_ctrl(s, 1);
    s->set_aec2(s, 1);
#endif
  }
  return true;
}

bool initSD() {
  SD_MMC.setPins(SD_PIN_CLK, SD_PIN_CMD, SD_PIN_D0);
  if (!SD_MMC.begin("/sdcard", true /* 1-bit mode */)) {
    Serial.println("[WARN] MicroSD mount failed; continuing without SD logging");
    return false;
  }
  SD_MMC.mkdir("/dataset");
  SD_MMC.mkdir("/wrong");
  return true;
}

// =====================================================================
// Image Processing: Center Square Crop + Resize + Mean Luma
// =====================================================================
float computeMeanLumaAndResizeRgb(
    const camera_fb_t* fb,
    uint8_t* out_rgb,
    int out_size) {
  const int src_w = fb->width;
  const int src_h = fb->height;
  const int crop = (src_w < src_h) ? src_w : src_h;
  const int x0 = (src_w - crop) / 2;
  const int y0 = (src_h - crop) / 2;

  const uint16_t* pixels = reinterpret_cast<const uint16_t*>(fb->buf);
  uint64_t luma_sum = 0;

  for (int dy = 0; dy < out_size; ++dy) {
    const int sy = y0 + (dy * crop) / out_size;
    for (int dx = 0; dx < out_size; ++dx) {
      const int sx = x0 + (dx * crop) / out_size;
      const uint16_t p = pixels[sy * src_w + sx];
      // OV2640 outputs big-endian RGB565
      const uint16_t px = (p >> 8) | (p << 8);
      const uint8_t r = static_cast<uint8_t>(((px >> 11) & 0x1F) * 255 / 31);
      const uint8_t g = static_cast<uint8_t>(((px >> 5) & 0x3F) * 255 / 63);
      const uint8_t b = static_cast<uint8_t>((px & 0x1F) * 255 / 31);

      const int idx = (dy * out_size + dx) * 3;
      out_rgb[idx + 0] = r;
      out_rgb[idx + 1] = g;
      out_rgb[idx + 2] = b;

      luma_sum += (299UL * r + 587UL * g + 114UL * b) / 1000UL;
    }
  }
  return static_cast<float>(luma_sum) / static_cast<float>(out_size * out_size);
}

void saveFrameJpegToSD(const camera_fb_t* fb, const char* folder, uint32_t seq) {
  if (!sd_ready || fb == nullptr) return;
  uint8_t* jpg_buf = nullptr;
  size_t jpg_len = 0;
  if (!frame2jpg(const_cast<camera_fb_t*>(fb), 82, &jpg_buf, &jpg_len)) {
    Serial.println("[WARN] JPEG encode failed");
    return;
  }
  char path[64];
  snprintf(path, sizeof(path), "%s/img_%06lu.jpg", folder, static_cast<unsigned long>(seq));
  File file = SD_MMC.open(path, FILE_WRITE);
  if (file) {
    file.write(jpg_buf, jpg_len);
    file.close();
    Serial.printf("[SD] Saved %s (%u bytes)\n", path, static_cast<unsigned>(jpg_len));
  }
  free(jpg_buf);
}

void appendAuditLog(uint32_t seq, const DecisionOutput& dec, float luma, uint32_t latency_ms) {
  if (!sd_ready) return;
  File f = SD_MMC.open("/wrong/audit.csv", FILE_APPEND);
  if (!f) return;
  if (f.size() == 0) {
    f.println("seq,uptime_s,verdict,label,conf_pct,luma,latency_ms,sugar_total,wrong_total");
  }
  f.printf(
      "%lu,%lu,%s,%s,%u,%.1f,%lu,%lu,%lu\n",
      static_cast<unsigned long>(seq),
      static_cast<unsigned long>(millis() / 1000UL),
      dec.status_str,
      dec.label,
      static_cast<unsigned>(dec.conf_pct),
      luma,
      static_cast<unsigned long>(latency_ms),
      static_cast<unsigned long>(sugar_total),
      static_cast<unsigned long>(wrong_total));
  f.close();
}

// =====================================================================
// Trigger Handler
// =====================================================================
void handleBagTrigger() {
  static uint8_t rgb_buf[MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3];
  ++seq_num;
  digitalWrite(PIN_STATUS_LED, HIGH);

  if (!cam_ready) {
    sendResultPacket(UnoSerial, seq_num, "CHECK_ITEM", "cam_err", 0, sugar_total, wrong_total);
    digitalWrite(PIN_STATUS_LED, LOW);
    return;
  }

  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("[ERR] Frame capture failed");
    sendResultPacket(UnoSerial, seq_num, "CHECK_ITEM", "fb_null", 0, sugar_total, wrong_total);
    digitalWrite(PIN_STATUS_LED, LOW);
    return;
  }

#if CAPTURE_MODE == 1
  saveFrameJpegToSD(fb, "/dataset", seq_num);
  sendResultPacket(UnoSerial, seq_num, "CHECK_ITEM", "dataset_cap", 0, sugar_total, wrong_total);
  Serial.printf("[CAPTURE] seq=%lu saved to /dataset\n", static_cast<unsigned long>(seq_num));
#else
  const uint32_t t0 = millis();
  const float mean_luma = computeMeanLumaAndResizeRgb(fb, rgb_buf, MODEL_INPUT_SIZE);

  float p_sugar = 0.0f, p_wrong = 0.0f, p_empty = 0.0f;
  const bool ok = runModelInference(rgb_buf, p_sugar, p_wrong, p_empty);

  DecisionOutput dec;
  if (!ok) {
    dec = {Verdict::CHECK_ITEM, "CHECK_ITEM", "model_err", 0};
  } else {
    dec = decideItem(p_sugar, p_wrong, p_empty, mean_luma, g_thresholds);
  }
  const uint32_t latency_ms = millis() - t0;

  if (dec.verdict == Verdict::SUGAR_BAG) {
    ++sugar_total;
  } else if (dec.verdict == Verdict::WRONG_ITEM) {
    ++wrong_total;
    saveFrameJpegToSD(fb, "/wrong", seq_num);
    appendAuditLog(seq_num, dec, mean_luma, latency_ms);
  } else if (dec.verdict == Verdict::CHECK_ITEM) {
    appendAuditLog(seq_num, dec, mean_luma, latency_ms);
  }

  saveCountersNVS(false);
  sendResultPacket(
      UnoSerial,
      seq_num,
      dec.status_str,
      dec.label,
      dec.conf_pct,
      sugar_total,
      wrong_total);

  #if DEBUG_PRINT_PROBS
    Serial.printf("[PROBS] sugar=%.3f wrong=%.3f empty=%.3f\n", p_sugar, p_wrong, p_empty);
  #endif
  Serial.printf(
      "[RUN] seq=%lu verdict=%s label=%s conf=%u%% luma=%.1f latency=%lums sugar=%lu wrong=%lu\n",
      static_cast<unsigned long>(seq_num),
      dec.status_str,
      dec.label,
      static_cast<unsigned>(dec.conf_pct),
      mean_luma,
      static_cast<unsigned long>(latency_ms),
      static_cast<unsigned long>(sugar_total),
      static_cast<unsigned long>(wrong_total));
#endif

  esp_camera_fb_return(fb);
  digitalWrite(PIN_STATUS_LED, LOW);
}

// =====================================================================
// Bidirectional Command Handlers (Uno UART + USB Debug Serial)
// =====================================================================
void pollUnoCommands() {
  while (UnoSerial.available() > 0) {
    const char c = static_cast<char>(UnoSerial.read());
    if (c == '\r') continue;
    if (c == '\n') {
      uno_rx_buf[uno_rx_len] = '\0';
      char* body = nullptr;
      if (uno_rx_len > 0 && verifyAndStripPacket(uno_rx_buf, &body)) {
        if (strcmp(body, "CMD,RESET") == 0) {
          resetCounters("UNO_ACK_LONG_PRESS");
        }
      }
      uno_rx_len = 0;
    } else if (uno_rx_len < sizeof(uno_rx_buf) - 1) {
      uno_rx_buf[uno_rx_len++] = c;
    } else {
      uno_rx_len = 0;
    }
  }
}

void printStatus() {
  Serial.printf(
      "[STATUS] mode=%s cam=%s sd=%s tflm=%s psram_free=%u sugar=%lu wrong=%lu seq=%lu uptime=%lus\n",
      CAPTURE_MODE ? "CAPTURE" : "RUN",
      cam_ready ? "OK" : "ERR",
      sd_ready ? "OK" : "OFF",
      g_tflm_ready ? "OK" : "OFF",
      static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),
      static_cast<unsigned long>(sugar_total),
      static_cast<unsigned long>(wrong_total),
      static_cast<unsigned long>(seq_num),
      static_cast<unsigned long>(millis() / 1000UL));
}

void pollUsbSerial() {
  while (Serial.available() > 0) {
    const char c = static_cast<char>(Serial.read());
    if (c == '\r') continue;
    if (c == '\n') {
      usb_rx_buf[usb_rx_len] = '\0';
      if (strcasecmp(usb_rx_buf, "STATUS") == 0) {
        printStatus();
      } else if (strcasecmp(usb_rx_buf, "TEST") == 0) {
        handleBagTrigger();
      } else if (strcasecmp(usb_rx_buf, "RESET") == 0) {
        resetCounters("USB_SERIAL");
      } else if (strcasecmp(usb_rx_buf, "HELP") == 0) {
        Serial.println("Commands: STATUS | TEST | RESET | HELP");
      }
      usb_rx_len = 0;
    } else if (usb_rx_len < sizeof(usb_rx_buf) - 1) {
      usb_rx_buf[usb_rx_len++] = c;
    } else {
      usb_rx_len = 0;
    }
  }
}

// =====================================================================
// Setup & Main Loop
// =====================================================================
void setup() {
  Serial.begin(115200);
  UnoSerial.begin(9600, SERIAL_8N1, PIN_UART_RX, PIN_UART_TX);

  pinMode(PIN_IR_SENSOR, INPUT_PULLUP);
  pinMode(PIN_STATUS_LED, OUTPUT);
  digitalWrite(PIN_STATUS_LED, LOW);

  loadCountersNVS();
  cam_ready = initCamera();
  sd_ready = initSD();
  g_tflm_ready = initTFLM();

#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 0, 0)
  esp_task_wdt_config_t wdt_cfg = {
      .timeout_ms = WDT_TIMEOUT_S * 1000U,
      .idle_core_mask = 0,
      .trigger_panic = true,
  };
  esp_task_wdt_reconfigure(&wdt_cfg);
#else
  esp_task_wdt_init(WDT_TIMEOUT_S, true);
#endif
  esp_task_wdt_add(nullptr);

  printStatus();
  Serial.println("[BOOT] Type HELP on USB Serial for bench commands.");
}

void loop() {
  esp_task_wdt_reset();
  const uint32_t now = millis();
  const bool ir_detected = (digitalRead(PIN_IR_SENSOR) == IR_ACTIVE_STATE);

  pollUnoCommands();
  pollUsbSerial();

  if (now - last_hb_ts >= HEARTBEAT_MS) {
    last_hb_ts = now;
    sendHeartbeatPacket(UnoSerial, now / 1000UL, CAPTURE_MODE ? "CAP" : "RUN");
  }

  switch (state) {
    case TriggerState::ARMED:
      if (ir_detected) {
        state = TriggerState::DEBOUNCE;
        state_ts = now;
      }
      break;

    case TriggerState::DEBOUNCE:
      if (!ir_detected) {
        state = TriggerState::ARMED;
      } else if (now - state_ts >= DEBOUNCE_MS) {
        state = TriggerState::DELAY_WAIT;
        state_ts = now;
      }
      break;

    case TriggerState::DELAY_WAIT:
      if (now - state_ts >= TRIGGER_DELAY_MS) {
        handleBagTrigger();
        state = TriggerState::COOLDOWN;
        state_ts = now;
      }
      break;

    case TriggerState::COOLDOWN:
      if (now - state_ts >= COOLDOWN_MS) {
        state = TriggerState::WAIT_CLEAR;
        state_ts = now;
      }
      break;

    case TriggerState::WAIT_CLEAR:
      if (ir_detected) {
        state_ts = now;
      } else if (now - state_ts >= REARM_CLEAR_MS) {
        state = TriggerState::ARMED;
      }
      break;
  }
}
