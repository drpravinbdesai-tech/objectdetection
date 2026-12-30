#pragma once

#if defined(ARDUINO)
  #include <Arduino.h>
#endif

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Shared ASCII UART protocol (9600 baud, LF-terminated for reliable Uno SoftwareSerial):
//   ESP32 -> Uno: $RES,<seq>,<status>,<label>,<conf_pct>,<sugar_total>,<wrong_total>*<HEX_CS>\n
//   ESP32 -> Uno: $HB,<uptime_s>,<mode>*<HEX_CS>\n
//   Uno -> ESP32: $CMD,<ACTION>*<HEX_CS>\n   (e.g., $CMD,RESET*XX\n)

inline uint8_t calcXorChecksum(const char* payload) {
  uint8_t cs = 0;
  for (size_t i = 0; payload[i] != '\0'; ++i) {
    cs ^= static_cast<uint8_t>(payload[i]);
  }
  return cs;
}

inline int formatResultPacket(
    char* out_buf,
    size_t out_size,
    uint32_t seq,
    const char* status,
    const char* label,
    uint8_t conf_pct,
    uint32_t sugar_total,
    uint32_t wrong_total) {
  char payload[128];
  snprintf(
      payload,
      sizeof(payload),
      "RES,%lu,%s,%s,%u,%lu,%lu",
      static_cast<unsigned long>(seq),
      status,
      label,
      static_cast<unsigned>(conf_pct),
      static_cast<unsigned long>(sugar_total),
      static_cast<unsigned long>(wrong_total));
  const uint8_t cs = calcXorChecksum(payload);
  return snprintf(out_buf, out_size, "$%s*%02X\n", payload, cs);
}

inline int formatHeartbeatPacket(
    char* out_buf,
    size_t out_size,
    uint32_t uptime_s,
    const char* mode) {
  char payload[64];
  snprintf(
      payload,
      sizeof(payload),
      "HB,%lu,%s",
      static_cast<unsigned long>(uptime_s),
      mode);
  const uint8_t cs = calcXorChecksum(payload);
  return snprintf(out_buf, out_size, "$%s*%02X\n", payload, cs);
}

inline int formatCommandPacket(char* out_buf, size_t out_size, const char* action) {
  char payload[48];
  snprintf(payload, sizeof(payload), "CMD,%s", action);
  const uint8_t cs = calcXorChecksum(payload);
  return snprintf(out_buf, out_size, "$%s*%02X\n", payload, cs);
}

inline bool verifyAndStripPacket(char* line, char** out_body) {
  if (!line || line[0] != '$') return false;
  char* star = strrchr(line, '*');
  if (!star || strlen(star + 1) < 2) return false;
  *star = '\0';
  char* endptr = nullptr;
  const unsigned long expected = strtoul(star + 1, &endptr, 16);
  if (endptr != star + 3) return false;
  const uint8_t actual = calcXorChecksum(line + 1);
  if (actual != static_cast<uint8_t>(expected)) return false;
  *out_body = line + 1;
  return true;
}

#if defined(ARDUINO)
inline void sendResultPacket(
    Stream& out,
    uint32_t seq,
    const char* status,
    const char* label,
    uint8_t conf_pct,
    uint32_t sugar_total,
    uint32_t wrong_total) {
  char frame[160];
  formatResultPacket(frame, sizeof(frame), seq, status, label, conf_pct, sugar_total, wrong_total);
  out.print(frame);
}

inline void sendHeartbeatPacket(Stream& out, uint32_t uptime_s, const char* mode) {
  char frame[96];
  formatHeartbeatPacket(frame, sizeof(frame), uptime_s, mode);
  out.print(frame);
}

inline void sendCommandPacket(Stream& out, const char* action) {
  char frame[64];
  formatCommandPacket(frame, sizeof(frame), action);
  out.print(frame);
}
#endif
