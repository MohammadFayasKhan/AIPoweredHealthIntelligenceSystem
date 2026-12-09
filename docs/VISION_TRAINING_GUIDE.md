# Reproducible Health Vision Training & Kaggle GPU Workflow Guide

## 1. Environment & Dependency Separation
Core Health Monitoring runs without GPU/heavy CV bloat. On training workstations or Kaggle notebooks, install:
```bash
pip install -r requirements-vision.txt
```
Required packages include `ultralytics>=8.3.0`, `opencv-python-headless>=4.10.0`, `mediapipe>=0.10.14`, `torchvision>=0.20.0`, `langgraph>=0.2.0`, and `pyyaml>=6.0.1`.

## 2. Dataset Provenance & Label Taxonomy
| Dataset | License / Access | Task | Label Mapping Rules |
|---|---|---|---|
| `msambare/fer2013` | Public FER-2013 research benchmark | P0 Frame FER | 7 standard classes (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`). Do not synthesize `boring`/`stress` from FER-2013. |
| `stefanogiannini/crema-d-video` | CREMA-D Open Database | P0 Temporal CNN+LSTM | Actor-disjoint (`ActorID` group split) across `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`. |
| `gti-upm/leapgestrecog` | LeapGestRecog academic dataset | P1 Hand Gesture / Posture | Subject-disjoint splits (`00-06` train, `07` val, `08-09` test). Supplementary cues only. |
| `mdnymurrahmanshuvo/eye-emotion-dataset-diu` | DIU Eye Emotion academic release | P2 Secondary Eye CNN | Deduplicated SHA-256 split; kept separate from face classifier and EAR geometry. |
| `prasadvpatil/mrl-dataset` | MRL Eye Dataset | EAR Validation Reference | Subject-indexed open vs closed eye verification (`Closed_Eyes` / `Open_Eyes`). |

## 3. Kaggle GPU Notebook Pipeline
All notebooks live under `notebooks/vision/`:
1. `01_FER_YOLO11n_Training.ipynb`: Trains and compares `YOLO11n-cls` (128x128 & 48x48), `YOLOv8n-cls` (128x128), and `PaperGrayscaleCNN` (48x48 pure PyTorch) with SHA-256 deduplication and validation temperature scaling.
2. `02_FER_CNN_LSTM_Training.ipynb`: Trains `TemporalCNNLSTM` on genuine actor-disjoint CREMA-D multi-frame video sequences (`T=8`, `128x128 RGB`).
3. `03_Hand_Posture_MobileNetV2.ipynb`: Fine-tunes `MobileNetV2` on subject-disjoint hand movement frames.
4. `04_Eye_Emotion_CNN.ipynb`: Evaluates experimental `EyeEmotionCNN` on DIU Eye Emotion plus separate mathematical EAR geometry validation.
5. `05_Model_Evaluation.ipynb`: Consolidates test metrics and runs ESP32-CAM degradation stress tests (low-light, blur, JPEG compression, occlusion).
6. `06_Model_Calibration.ipynb`: Validation-only temperature scaling and abstention threshold calibration curves.

## 4. Pushing & Retrieving Artifacts via Kaggle CLI
```bash
kaggle kernels push -p runs/kaggle_staging/01
kaggle kernels status mohammadfayaskhan/health-vision-01-fer-yolo11n-training
kaggle kernels output mohammadfayaskhan/health-vision-01-fer-yolo11n-training -p runs/vision/fer_v1
```

## 5. Checkpoint Promotion & Verification
Verified checkpoints and metadata sidecars (`.meta.json` containing `sha256`, `classes`, `input_size`, `temperature`, `abstention_threshold`, and `metrics`) are promoted to `data/vision/models/`.
Verify locally before deployment:
```bash
.venv/bin/python scripts/vision/evaluate_vision_models.py --test-dir data/vision/datasets/prepared/res_128/test
.venv/bin/python -m pytest -q
```
