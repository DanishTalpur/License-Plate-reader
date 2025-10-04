# License Plate Reader (YOLOv8 + EasyOCR)

Real-time and batch license plate detection using YOLOv8, with OCR via EasyOCR.

## Features
- YOLOv8 detection for license plates
- OCR with EasyOCR per detection
- Video processing pipeline with simple IoU-based tracking
- Exports annotated video/image outputs

## Project Structure
- `main.py`: single-image detection + OCR example
- `savingvideo.py`: video pipeline, tracking and OCR, saves annotated video
- `License-Plate-Recognition-11/`: dataset folder (ignored by git)
- `runs/`: training artifacts and weights (ignored by git)

## Requirements
- Python 3.10+
- Windows/Linux/macOS
- Optional: NVIDIA GPU for faster inference

## Installation
```bash
python -m venv .venv
.venv\Scripts\activate  # On Windows
# source .venv/bin/activate  # On macOS/Linux
pip install --upgrade pip
pip install -r requirements.txt
```

## Weights
Place your trained weights at `runs/detect/train3/weights/best.pt` (or update the `YOLO_WEIGHTS` path in code).

## Usage
### Single Image
```bash
python main.py
```

### Video Processing
Adjust the user config at the top of `savingvideo.py`, then run:
```bash
python savingvideo.py
```
The output video will be written to the path specified by `OUTPUT_VIDEO`.

## Training (Optional)
See `main.ipynb` for dataset download via Roboflow and YOLOv8 training flow.

## Notes
- Large artifacts (datasets, weights, videos, images) are gitignored by default.
- If you need to share small demo assets, place them under a new `assets/` folder and unignore selectively.

## License
MIT. See `LICENSE`.
