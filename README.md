# objectdetection

Standalone **sugar bag counting & wrong-item detection** system for continuously moving conveyors using:
- **ESP32-S3-WROOM-1 (`N16R8`) CAM** (16 MB Flash, 8 MB Octal PSRAM, OV2640, MicroSD) running an **INT8 TinyML classifier** on-device (no PC, no Raspberry Pi, no Wi-Fi required)
- **Industrial photoelectric sensor** (`12–24 V` NPN + `PC817` optocoupler isolation) for leading-edge continuous-motion triggering
- **Arduino Uno R3** conveyor controller driving a `16×2 I2C LCD`, `24 V` tower stack light/siren via opto-isolated relays, ACK/reset button, EEPROM shift backup, and optional conveyor-stop contactor relay

> The original Colab YOLOv8 image detection demo ([ObjectDetectionYolo8nipynb.ipynb](ObjectDetectionYolo8nipynb.ipynb)) plus sample images (`image.jpeg`, `result.png`) are preserved for reference.

---

## Documentation & Factory-Grade BOM

- **User Manual PDF:** **[docs/sugar_bag_conveyor_user_manual.pdf](docs/sugar_bag_conveyor_user_manual.pdf)** — 8-page illustrated installation, wiring, TinyML deployment, operator guide, troubleshooting & commissioning checklist.
- **Factory-Grade Bill of Materials (Excel):** **[docs/sugar_bag_conveyor_bom.xlsx](docs/sugar_bag_conveyor_bom.xlsx)** — live INR formulas, GST estimate, **Prototype vs Factory-Grade** comparison, **Wiring & Pin Map**, and **Continuous-Motion Timing Calculator**.

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml              # Ruff lint/format + pytest (Python 3.10 & 3.12)
├── configs/
│   ├── dataset.example.yaml              # 3-class dataset spec (sugar_bag, wrong_item, empty_belt)
│   ├── train_tinyml.yaml                 # MobileNetV2 α=0.35 + INT8 quantization config
│   └── decision.yaml                     # Shared open-set thresholds mirrored in firmware
├── docs/
│   └── sugar_bag_conveyor_bom.xlsx       # Factory-grade BOM, comparison, wiring & timing workbook
├── firmware/
│   ├── esp32_s3_cam/
│   │   ├── board_pins.h                  # Verified N16R8 CAM + opto-isolated I/O pin map
│   │   ├── decision_rules.h              # C++ port of src/objectdetection/decision.py
│   │   ├── protocol.h                    # Checksummed $RES / $HB UART framing (9600 baud)
│   │   ├── model_data.h.example          # Placeholder until od-export generates model_data.h
│   │   └── esp32_s3_cam.ino              # CAPTURE_MODE (SD dataset) & RUN_MODE (live TinyML)
│   └── arduino_uno/
│       └── conveyor_controller.ino       # LCD, tower lamp/siren relays, ACK/reset, EEPROM, HB timeout
├── src/objectdetection/
│   ├── config.py                         # YAML/CLI config loader & validator
│   ├── dataset.py                        # Image integrity & cross-split leakage validator
│   ├── decision.py                       # Open-set sugar/wrong/empty/lighting rules
│   ├── protocol.py                       # Checksummed UART packet encoder/decoder
│   ├── train_tinyml.py                   # MobileNetV2 transfer learning + INT8 TFLite export
│   ├── evaluate.py                       # Metrics + wrong-item escape-rate CI quality gates
│   └── export_header.py                  # .tflite -> aligned C++ header exporter
└── tests/                                # Offline pytest unit tests
```

---

## Quickstart

### 1. Install (Development / CI)
```bash
pip install -e ".[dev]"
```

For model training & INT8 quantization on a local machine/Colab:
```bash
pip install -e ".[train,dev]"
```

### 2. Collect Dataset on the Real Conveyor
1. Open [firmware/esp32_s3_cam/esp32_s3_cam.ino](firmware/esp32_s3_cam/esp32_s3_cam.ino) in Arduino IDE (`ESP32S3 Dev Module`, **Flash:** `16MB`, **PSRAM:** `OPI PSRAM`, **USB CDC On Boot:** `Enabled`).
2. Keep `#define CAPTURE_MODE 1`, insert a FAT32 MicroSD card, and run the conveyor. Every IR trigger saves a real moving-belt photo to `/dataset/`.
3. Sort images into `data/{train,val,test}/{sugar_bag,wrong_item,empty_belt}/` split **by capture session/time** (never random frame shuffling).

### 3. Validate, Train, Evaluate & Export
```bash
cp configs/dataset.example.yaml configs/dataset.yaml
# Edit configs/dataset.yaml if your dataset path differs

od-validate --config configs/dataset.yaml
od-train    --data configs/dataset.yaml --config configs/train_tinyml.yaml
od-eval     --model runs/tinyml/<run>/model_int8.tflite \
            --split-dir data/test \
            --min-accuracy 0.96 \
            --max-escape-rate 0.01 \
            --output runs/tinyml/<run>/metrics.json
od-export   --model runs/tinyml/<run>/model_int8.tflite \
            --labels runs/tinyml/<run>/labels.json \
            --out-dir firmware/esp32_s3_cam
```

### 4. Deploy Standalone Firmware
- Set `#define CAPTURE_MODE 0` in `esp32_s3_cam.ino`, wire in your ESP32 TFLite Micro interpreter inside `runModelInference(...)`, tune `TRIGGER_DELAY_MS` and `COOLDOWN_MS` (use Sheet 4 of `docs/sugar_bag_conveyor_bom.xlsx`), and flash the ESP32-S3-CAM.
- Flash [firmware/arduino_uno/conveyor_controller.ino](firmware/arduino_uno/conveyor_controller.ino) to the Arduino Uno (`LiquidCrystal_I2C` library required). Set `#define STOP_CONVEYOR_ON_WRONG 1` if wrong items should pause the belt contactor relay until ACK is pressed.

### 5. Important Safety & Wiring Notes
- **3.3 V logic only:** ESP32-S3 pins are **not 5 V tolerant**. Always feed `24 V` sensor signals through a **`PC817` optocoupler** and `5 V` Arduino Uno TX (`D11`) through a **`1 kΩ + 2 kΩ` divider or optocoupler** before `GPIO 42`.
- **Dedicated power:** Power ESP32-S3-CAM from a dedicated **DIN-rail `5 V / 2.4 A` SMPS** (+ `470 µF` cap), never from the Arduino Uno `5 V` pin.
- **UART baud rate:** Both boards use **`9600` baud** so Arduino Uno `SoftwareSerial` never drops bytes.
- **Open-set safety:** Any item failing `p(sugar_bag) >= 0.85` **and** margin `>= 0.30` is safely rejected as **`WRONG_ITEM`** (never silently counted as sugar).

---

## Automated Tests & CI

```bash
ruff check src tests
ruff format --check src tests
pytest -v
```

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs linting, formatting checks, and offline `pytest` unit tests across Python `3.10` and `3.12` on every push and pull request to `main`.
