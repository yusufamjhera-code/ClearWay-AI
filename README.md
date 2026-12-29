# ClearWay AI

A non-blocking, multi-threaded, fully offline real-time assistive navigation system for visually impaired individuals. ClearWay AI combines edge-optimized object detection (YOLOv8n fine-tuned on Open Images V7), IoU-based object tracking, monocular distance estimation, asynchronous OCR, and serialized text-to-speech (TTS) feedback on consumer hardware.

## Features

- **601-Class Offline Object Detection** using `clearway_oiv7_finetuned.pt` (YOLOv8n-OIV7, distilled from YOLOv8s-OIV7)
- **Non-Blocking 3-Thread Architecture** separating the main vision loop, asynchronous OCR worker, and unified TTS worker so the camera feed does not freeze
- **IoU-Based Object Tracking** assigning persistent IDs to prevent duplicate audio announcements
- **Monocular Distance & Direction Estimation** via the Pinhole Camera Model (`left`, `ahead`, `right`)
- **Asynchronous OCR Pipeline** using EasyOCR with Bilateral Filter denoising
- **Cross-Platform Hardware Support** (`auto` detection for CUDA, Apple MPS, or CPU)

## Repository Structure

```text
ClearWay-AI/
├── main.py                     # Main real-time assistive navigation pipeline
├── config.yaml                 # Runtime configuration (camera, detection, OCR, TTS)
├── clearway_oiv7_finetuned.pt  # Fine-tuned YOLOv8n-OIV7 model weights (601 classes)
├── requirements.txt            # Cross-platform Python dependencies
├── requirements_mac.txt        # macOS (Apple Silicon) dependencies
├── setup_mac.sh                # Automated macOS setup script (Python 3.13 + venv)
├── Setup_ClearWayAI.bat        # Automated Windows setup script (Python 3.13 + venv)
├── Run_ClearWayAI.command      # One-click macOS launcher
└── src/
    ├── detection/              # YOLOv8 detector & image preprocessor
    ├── ocr/                    # Async OCR extractor & text postprocessor
    ├── tracking/               # IoU object tracker & pinhole distance estimator
    ├── tts/                    # Non-blocking text-to-speech speaker
    └── utils/                  # Config loader, logger, metrics, visualizer
```

## Installation

### Prerequisites

- **Python 3.10–3.13** (the included `setup_mac.sh` and `Setup_ClearWayAI.bat` scripts target **Python 3.13**)
- Webcam (or a video file via `--source`)
- Speakers or headphones for audio feedback

### Option 1: Manual Setup (All Platforms)

```bash
git clone https://github.com/yusufamjhera-code/ClearWay-AI.git
cd ClearWay-AI

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### Option 2: macOS Quick Setup (Apple Silicon)

```bash
git clone https://github.com/yusufamjhera-code/ClearWay-AI.git
cd ClearWay-AI
chmod +x setup_mac.sh Run_ClearWayAI.command
./setup_mac.sh
```

After setup, double-click `Run_ClearWayAI.command` to launch ClearWay AI.

### Option 3: Windows Quick Setup

1. Ensure **Python 3.13** is installed (available via the `py -3.13` launcher).
2. Double-click `Setup_ClearWayAI.bat`.
3. Use the generated `Run_ClearWayAI.bat` or Desktop shortcut to launch.

## Usage

```bash
# Default webcam with full pipeline (detection + tracking + distance + OCR + TTS)
python main.py

# Video file input
python main.py --source path/to/video.mp4

# Fast mode (detection only, OCR disabled)
python main.py --fast

# Disable audio or display window
python main.py --no-speak
python main.py --no-display
python main.py --no-ocr

# Custom config or debug logging
python main.py --config config.yaml --debug
```

### Runtime Controls (Display Window)

| Key | Action |
|-----|--------|
| `q` / `ESC` | Exit application |
| `s` | Save screenshot |
| `m` | Toggle audio mute |

## Configuration

Edit `config.yaml` to customize:
- `camera`: `source`, `width`, `height`, `fps`
- `detection`: `model_path` (default: `clearway_oiv7_finetuned.pt`), `confidence_threshold`, `iou_threshold`, `device` (`auto`, `cpu`, `cuda`, `mps`)
- `ocr`: `engine` (`easyocr` / `tesseract`), `languages`, `min_confidence`, preprocessing options
- `tts`: `engine` (`pyttsx3` / `gtts`), `rate`, `volume`, `speak_interval`
- `pipeline`: `detection_interval`, `ocr_interval`, `async_ocr`, `async_tts`

## Notes

- EasyOCR downloads its English recognition model automatically on first run when OCR is enabled.
- Logs are created automatically inside `logs/` at runtime.
- For macOS users, `requirements_mac.txt` provides a lighter dependency list focused on Apple Silicon runtime.
- If using Tesseract instead of EasyOCR, install the system `tesseract-ocr` binary separately.

## License

MIT License
