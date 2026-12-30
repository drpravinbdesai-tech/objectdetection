/*
 * Factory-Grade Conveyor Controller (Arduino Uno R3)
 *
 * Receives checksummed ASCII packets from ESP32-S3-WROOM-1 (N16R8) CAM over SoftwareSerial (9600 baud):
 *   $RES,<seq>,<status>,<label>,<conf_pct>,<sugar_total>,<wrong_total>*<HEX_CS>\n
 *   $HB,<uptime_s>,<mode>*<HEX_CS>\n
 *
 * Sends bidirectional command back to ESP32-S3-CAM on 3-second shift reset:
 *   $CMD,RESET*<HEX_CS>\n
 *
 * Factory-Grade Features:
 *   - Power-on self-test (LCD splash + brief Green/Red lamp + Buzzer chirp)
 *   - 16x2 I2C LCD showing live SUGAR count, WRONG count, "!! WRONG ITEM !!", & "CAM OFFLINE!"
 *   - Opto-isolated relay outputs for 24V tower stack light (Green/Red) + Siren + Belt Contactor
 *   - Optional STOP_CONVEYOR_ON_WRONG flag (0 = alert only; 1 = pause belt relay until ACK press)
 *   - 22mm industrial ACK / Shift-Reset button (short press = clear/resume; hold 3s = reset both boards)
 *   - EEPROM counter backup (saved every 5 events & on reset to reduce wear)
 *   - Camera heartbeat watchdog (6.5s timeout -> "CAM OFFLINE!")
 *   - USB Serial bench diagnostic commands (115200 baud):
 *       STATUS | SIM_SUGAR | SIM_WRONG | RESET | HELP
 *
 * Required Libraries:
 *   - LiquidCrystal_I2C (by Frank de Brabander)
 *   - SoftwareSerial, Wire, EEPROM (built-in)
 *
 * Wiring Safety:
 *   - Arduino Uno D11 (TX, 5V) MUST pass through a 1k/2k divider or PC817 optocoupler
 *     before entering ESP32-S3 GPIO 42 (3.3V RX).
 */

#include <Arduino.h>
#include <EEPROM.h>
#include <LiquidCrystal_I2C.h>
#include <SoftwareSerial.h>
#include <Wire.h>

// =====================================================================
// Factory-Grade Options & Pin Mapping
// =====================================================================
#define STOP_CONVEYOR_ON_WRONG 0  // 0 = alert only (keep belt running); 1 = pause belt until ACK
#define RELAY_ACTIVE_LOW       1  // Most 4-ch opto-isolated relay modules energize on LOW
#define ENABLE_SELF_TEST       1  // Brief lamp + buzzer test on power-up

const uint8_t PIN_CAM_RX       = 10; // From ESP32-S3 TX (GPIO 41, 3.3V -> Uno 5V OK)
const uint8_t PIN_CAM_TX       = 11; // To ESP32-S3 RX (GPIO 42) via 1k/2k divider or PC817!
const uint8_t PIN_GREEN_LAMP   = 4;  // Relay Ch1 -> 24V Green Tower Lamp
const uint8_t PIN_RED_LAMP     = 5;  // Relay Ch2 -> 24V Red Tower Lamp
const uint8_t PIN_SIREN_BUZZER = 6;  // Relay Ch3 -> 24V Siren / Active Buzzer
const uint8_t PIN_ACK_BTN      = 7;  // 22mm NO push button to GND (INPUT_PULLUP)
const uint8_t PIN_BELT_RELAY   = 8;  // Relay Ch4 -> Optional Conveyor Contactor / VFD Enable

const uint32_t ALARM_AUTO_OFF_MS  = 2500; // Auto-silence buzzer when STOP_CONVEYOR_ON_WRONG == 0
const uint32_t GREEN_PULSE_MS     = 400;
const uint32_t HB_TIMEOUT_MS      = 6500; // >3 missed 2s heartbeats => CAM OFFLINE
const uint32_t RESET_HOLD_MS      = 3000; // Hold ACK button 3s to clear shift counts on BOTH boards
const uint32_t BTN_DEBOUNCE_MS    = 40;
const uint32_t EEPROM_MAGIC       = 0x53424731UL; // "SBG1"

struct PersistData {
  uint32_t magic;
  uint32_t sugar_total;
  uint32_t wrong_total;
};

SoftwareSerial CamSerial(PIN_CAM_RX, PIN_CAM_TX);
LiquidCrystal_I2C lcd(0x27, 16, 2);

char rx_buf[128];
uint8_t rx_len = 0;
char usb_buf[32];
uint8_t usb_len = 0;

uint32_t sugar_total = 0;
uint32_t wrong_total = 0;
uint32_t last_hb_ms = 0;
uint32_t last_save_count = 0;

bool cam_online = false;
bool alarm_latched = false;
bool conveyor_running = true;
uint32_t green_off_at = 0;
uint32_t red_off_at = 0;
uint32_t btn_down_at = 0;
bool btn_was_down = false;

void setRelay(uint8_t pin, bool on) {
#if RELAY_ACTIVE_LOW
  digitalWrite(pin, on ? LOW : HIGH);
#else
  digitalWrite(pin, on ? HIGH : LOW);
#endif
}

void setConveyor(bool run) {
  conveyor_running = run;
  setRelay(PIN_BELT_RELAY, run);
}

void loadCounts() {
  PersistData data;
  EEPROM.get(0, data);
  if (data.magic == EEPROM_MAGIC) {
    sugar_total = data.sugar_total;
    wrong_total = data.wrong_total;
    last_save_count = sugar_total + wrong_total;
  } else {
    sugar_total = 0;
    wrong_total = 0;
    last_save_count = 0;
  }
}

void saveCounts() {
  PersistData data = {EEPROM_MAGIC, sugar_total, wrong_total};
  EEPROM.put(0, data);
  last_save_count = sugar_total + wrong_total;
}

uint8_t calcXorChecksum(const char* payload) {
  uint8_t cs = 0;
  for (size_t i = 0; payload[i] != '\0'; ++i) {
    cs ^= static_cast<uint8_t>(payload[i]);
  }
  return cs;
}

void sendCommandToCam(const char* action) {
  char payload[32];
  snprintf(payload, sizeof(payload), "CMD,%s", action);
  const uint8_t cs = calcXorChecksum(payload);
  CamSerial.print('$');
  CamSerial.print(payload);
  CamSerial.print('*');
  if (cs < 0x10) CamSerial.print('0');
  CamSerial.println(cs, HEX);
}

void showNormalScreen() {
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("SUGAR: ");
  lcd.print(sugar_total);
  lcd.setCursor(0, 1);
  lcd.print("WRONG: ");
  lcd.print(wrong_total);
  if (!cam_online) {
    lcd.setCursor(11, 1);
    lcd.print("OFF!");
  }
}

void showAlertScreen(const char* line1, const char* line2) {
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print(line1);
  lcd.setCursor(0, 1);
  lcd.print(line2);
}

void applyDecision(const char* status, const char* label) {
  if (strcmp(status, "SUGAR_BAG") == 0) {
    setRelay(PIN_GREEN_LAMP, true);
    green_off_at = millis() + GREEN_PULSE_MS;
    if (!alarm_latched) {
      showNormalScreen();
    }
  } else if (strcmp(status, "WRONG_ITEM") == 0) {
    setRelay(PIN_RED_LAMP, true);
    setRelay(PIN_SIREN_BUZZER, true);
#if STOP_CONVEYOR_ON_WRONG
    alarm_latched = true;
    setConveyor(false);
    showAlertScreen("!! WRONG ITEM !!", "PRESS ACK RESET");
#else
    red_off_at = millis() + ALARM_AUTO_OFF_MS;
    showAlertScreen("!! WRONG ITEM !!", label);
#endif
  } else if (strcmp(status, "CHECK_ITEM") == 0) {
    showAlertScreen("CHECK ITEM/LENS", label);
    red_off_at = millis() + 1500;
  } else if (strcmp(status, "EMPTY_TRIGGER") == 0 && strcmp(label, "reset") == 0) {
    sugar_total = 0;
    wrong_total = 0;
    saveCounts();
    if (!alarm_latched) showNormalScreen();
  }
}

void handleResultPacket(char* body) {
  // Format: RES,<seq>,<status>,<label>,<conf_pct>,<sugar_total>,<wrong_total>
  char* tok = strtok(body, ",");  // RES
  (void)tok;
  char* seq_s = strtok(nullptr, ",");
  char* status = strtok(nullptr, ",");
  char* label = strtok(nullptr, ",");
  char* conf_s = strtok(nullptr, ",");
  char* sugar_s = strtok(nullptr, ",");
  char* wrong_s = strtok(nullptr, ",");
  if (!seq_s || !status || !label || !conf_s || !sugar_s || !wrong_s) return;

  sugar_total = strtoul(sugar_s, nullptr, 10);
  wrong_total = strtoul(wrong_s, nullptr, 10);
  last_hb_ms = millis();
  cam_online = true;

  applyDecision(status, label);

  if ((sugar_total + wrong_total) - last_save_count >= 5) {
    saveCounts();
  }
}

void processLine(char* line) {
  if (line[0] != '$') return;
  char* star = strrchr(line, '*');
  if (!star || strlen(star + 1) < 2) return;
  *star = '\0';
  char* endptr = nullptr;
  const unsigned long expected = strtoul(star + 1, &endptr, 16);
  if (endptr != star + 3) return;
  const uint8_t actual = calcXorChecksum(line + 1);
  if (actual != static_cast<uint8_t>(expected)) {
    Serial.println("[WARN] UART checksum mismatch");
    return;
  }

  char* body = line + 1;
  if (strncmp(body, "RES,", 4) == 0) {
    handleResultPacket(body);
  } else if (strncmp(body, "HB,", 3) == 0) {
    last_hb_ms = millis();
    if (!cam_online) {
      cam_online = true;
      if (!alarm_latched) showNormalScreen();
    }
  }
}

void pollCameraSerial() {
  while (CamSerial.available() > 0) {
    const char c = static_cast<char>(CamSerial.read());
    if (c == '\r') continue;
    if (c == '\n') {
      rx_buf[rx_len] = '\0';
      if (rx_len > 0) processLine(rx_buf);
      rx_len = 0;
    } else if (rx_len < sizeof(rx_buf) - 1) {
      rx_buf[rx_len++] = c;
    } else {
      rx_len = 0;
    }
  }
}

void performReset(bool notify_cam) {
  sugar_total = 0;
  wrong_total = 0;
  saveCounts();
  if (notify_cam) {
    sendCommandToCam("RESET");
  }
  alarm_latched = false;
  setRelay(PIN_RED_LAMP, false);
  setRelay(PIN_SIREN_BUZZER, false);
  setConveyor(true);
  showNormalScreen();
  Serial.println("[RESET] Shift counters cleared");
}

void pollAckButton(uint32_t now) {
  const bool pressed = (digitalRead(PIN_ACK_BTN) == LOW);
  if (pressed && !btn_was_down) {
    btn_was_down = true;
    btn_down_at = now;
  } else if (!pressed && btn_was_down) {
    btn_was_down = false;
    const uint32_t held_ms = now - btn_down_at;
    if (held_ms < BTN_DEBOUNCE_MS) return;

    if (held_ms >= RESET_HOLD_MS) {
      performReset(true);
    } else {
      // Short press clears alarm and resumes conveyor
      alarm_latched = false;
      setRelay(PIN_RED_LAMP, false);
      setRelay(PIN_SIREN_BUZZER, false);
      setConveyor(true);
      showNormalScreen();
    }
  }
}

void pollUsbDiag() {
  while (Serial.available() > 0) {
    const char c = static_cast<char>(Serial.read());
    if (c == '\r') continue;
    if (c == '\n') {
      usb_buf[usb_len] = '\0';
      if (strcasecmp(usb_buf, "STATUS") == 0) {
        Serial.print("sugar="); Serial.print(sugar_total);
        Serial.print(" wrong="); Serial.print(wrong_total);
        Serial.print(" cam="); Serial.print(cam_online ? "ONLINE" : "OFFLINE");
        Serial.print(" belt="); Serial.println(conveyor_running ? "RUN" : "STOP");
      } else if (strcasecmp(usb_buf, "SIM_SUGAR") == 0) {
        ++sugar_total;
        applyDecision("SUGAR_BAG", "sugar_bag");
      } else if (strcasecmp(usb_buf, "SIM_WRONG") == 0) {
        ++wrong_total;
        applyDecision("WRONG_ITEM", "sim_wrong");
      } else if (strcasecmp(usb_buf, "RESET") == 0) {
        performReset(true);
      } else if (strcasecmp(usb_buf, "HELP") == 0) {
        Serial.println("Commands: STATUS | SIM_SUGAR | SIM_WRONG | RESET | HELP");
      }
      usb_len = 0;
    } else if (usb_len < sizeof(usb_buf) - 1) {
      usb_buf[usb_len++] = c;
    } else {
      usb_len = 0;
    }
  }
}

void selfTest() {
#if ENABLE_SELF_TEST
  setRelay(PIN_GREEN_LAMP, true);
  delay(200);
  setRelay(PIN_GREEN_LAMP, false);
  setRelay(PIN_RED_LAMP, true);
  setRelay(PIN_SIREN_BUZZER, true);
  delay(200);
  setRelay(PIN_RED_LAMP, false);
  setRelay(PIN_SIREN_BUZZER, false);
#endif
}

void setup() {
  Serial.begin(115200);
  CamSerial.begin(9600);

  pinMode(PIN_GREEN_LAMP, OUTPUT);
  pinMode(PIN_RED_LAMP, OUTPUT);
  pinMode(PIN_SIREN_BUZZER, OUTPUT);
  pinMode(PIN_BELT_RELAY, OUTPUT);
  pinMode(PIN_ACK_BTN, INPUT_PULLUP);

  setRelay(PIN_GREEN_LAMP, false);
  setRelay(PIN_RED_LAMP, false);
  setRelay(PIN_SIREN_BUZZER, false);
  setConveyor(true);

  lcd.init();
  lcd.backlight();
  loadCounts();
  showAlertScreen("SUGAR CONVEYOR", STOP_CONVEYOR_ON_WRONG ? "MODE: AUTO-STOP" : "MODE: ALERT ONLY");
  selfTest();
  delay(600);
  showAlertScreen("WAITING FOR CAM", "ESP32-S3-CAM...");
  last_hb_ms = millis();
  Serial.println("[BOOT] Arduino Uno Ready. Type HELP for bench test commands.");
}

void loop() {
  const uint32_t now = millis();
  pollCameraSerial();
  pollAckButton(now);
  pollUsbDiag();

  if (green_off_at != 0 && static_cast<int32_t>(now - green_off_at) >= 0) {
    setRelay(PIN_GREEN_LAMP, false);
    green_off_at = 0;
  }

  if (!alarm_latched && red_off_at != 0 && static_cast<int32_t>(now - red_off_at) >= 0) {
    setRelay(PIN_RED_LAMP, false);
    setRelay(PIN_SIREN_BUZZER, false);
    red_off_at = 0;
    showNormalScreen();
  }

  if (cam_online && (now - last_hb_ms > HB_TIMEOUT_MS)) {
    cam_online = false;
    if (!alarm_latched) {
      showAlertScreen("CAM OFFLINE!", "CHECK S3 POWER");
    }
  }
}
