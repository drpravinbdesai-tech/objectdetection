#pragma once

// Board profile: ESP32-S3-WROOM-1 (N16R8) CAM (16 MB Flash, 8 MB Octal PSRAM, OV2640, MicroSD)
// Standard Freenove / generic ESP32-S3-WROOM CAM pin mapping.
// Verify against your vendor PCB silkscreen/schematic before powering on!
//
// RESERVED - DO NOT USE:
//   GPIO 35, 36, 37  -> Octal PSRAM (N16R8)
//   GPIO 19, 20      -> Native USB D- / D+
//   GPIO 0, 3, 45, 46 -> Boot strapping pins

// --- OV2640 DVP Camera Pins ---
#define CAM_PIN_PWDN    -1
#define CAM_PIN_RESET   -1
#define CAM_PIN_XCLK    15
#define CAM_PIN_SIOD     4
#define CAM_PIN_SIOC     5
#define CAM_PIN_Y9      16
#define CAM_PIN_Y8      17
#define CAM_PIN_Y7      18
#define CAM_PIN_Y6      12
#define CAM_PIN_Y5      10
#define CAM_PIN_Y4       8
#define CAM_PIN_Y3       9
#define CAM_PIN_Y2      11
#define CAM_PIN_VSYNC    6
#define CAM_PIN_HREF     7
#define CAM_PIN_PCLK    13

// --- Onboard MicroSD Card (SDMMC 1-bit mode) ---
#define SD_PIN_CMD      38
#define SD_PIN_CLK      39
#define SD_PIN_D0       40

// --- Free Safe External I/O Pins (Factory-Grade Isolation Required) ---
// IR / Photoelectric Sensor Input:
//   Factory-grade: 12-24V NPN retro-reflective / through-beam sensor -> PC817 optocoupler -> GPIO 1
//   Bench option:  E18-D80NK (5V NPN) -> 1k/2k voltage divider (5V -> 3.3V) -> GPIO 1
//   Active-LOW when bag breaks the beam (INPUT_PULLUP enabled).
#define PIN_IR_SENSOR    1

// UART link to Arduino Uno (9600 baud, 3.3V logic on ESP32-S3):
//   ESP32-S3 TX (GPIO 41) -> Arduino Uno D10 (SoftSerial RX) [direct OK]
//   Arduino Uno TX (D11)  -> 1k/2k voltage divider (or opto/level shifter) -> ESP32-S3 RX (GPIO 42)
#define PIN_UART_TX     41
#define PIN_UART_RX     42

// Optional local heartbeat / capture indicator LED (active-HIGH, via 220 ohm resistor)
#define PIN_STATUS_LED   2
