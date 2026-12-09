# Health Vision Model Training & Experimental Validation Report

**System**: AI Powered Health Intilligence System  
**Research Grounding**: *Integrating Facial Emotion Recognition and Wellness Monitoring to Enhance Human Computer Interaction in Workflows* (2025 IEEE 19th ICIIS, DOI `10.1109/ICIIS69028.2026.11450734`)  
**Training Environment**: Kaggle Cloud Containers (NVIDIA CUDA GPU `PyTorch 2.11.0+cu130` for P0 FER & CREMA-D Video; Kaggle CPU Workers for DIU Eye, MobileNetV2, Evaluation & Calibration) + Local Apple Silicon M1 Verification (`PyTorch 2.15.0`, `Ultralytics 8.4.231`, `OpenCV 4.11.0`)

---

## 1. Datasets Acquired, Audited & Split Strategy
| Dataset | Task | Access & License | Audit & Deduplication Outcome | Split Protocol |
|---|---|---|---|---|
| `msambare/fer2013` | Core 7-class Facial Expression (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`) | Public Kaggle FER-2013 benchmark | Zero corrupt images dropped; exact SHA-256 duplicates removed across train/test boundaries | Untouched `test` (`7,092` dedup / `7,178` raw); `85/15` stratified train/val |
| `stefanogiannini/crema-d-video` | Multi-frame Temporal Expression (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`) | CREMA-D Open Video Database | Parsed actor IDs & true clip emotions (`5,152` train / `1,142` val / `1,148` test clips) | Strict **actor-disjoint** `GroupShuffleSplit` (`1,800` train / `450` val / `450` test 8-frame sequences extracted) |
| `gti-upm/leapgestrecog` | Supplementary Hand Movement (`01_palm`..`10_down`) | LeapGestRecog Academic Dataset | Subject folders `00`-`09` indexed (`4,200` train / `800` val / `1,600` test sampled) | Strict **subject-disjoint** split: `00-06` train, `07` val, `08-09` test |
| `mdnymurrahmanshuvo/eye-emotion-dataset-diu` | Secondary Experimental Eye-Region CNN (6 classes) | DIU Academic Release | Exact SHA-256 deduplicated to `408` unique eye crops | Stratified `70/15/15` (`285` train / `61` val / `62` test) |
| `prasadvpatil/mrl-dataset` | EAR Validation Reference | MRL Eye Dataset | Referenced cleanly alongside geometric 6-point EAR threshold audit | Separate non-neural geometry verification |

*Taxonomy Integrity Note*: FER-2013 supports **7 standard classes**. `boring` and `stress` require authorized **AffectNet** or verified workplace stress datasets and were deliberately **not** fabricated or cross-mapped onto FER-2013.

---

## 2. Models Trained, Checkpoints & Independently Measured Results

### A. Frame-Level Facial Expression Comparison (`msambare/fer2013`, Untouched Test Set)
| Model | Resolution | Top-1 Acc | Balanced Acc | Macro-F1 | OvR ROC-AUC | ECE (Raw -> Calibrated) | Validation Temp `T` | Checkpoint SHA-256 |
|---|---|---|---|---|---|---|---|---|
| **`YOLOv8n-cls`** | 128x128 RGB | **0.6623** | **0.6293** | **0.6330** | 0.9146 | 0.0712 -> 0.0141 | `1.3670` | `84c6b4bea10758cd324f19e60002e15aae7c1a6efe8e12a4211b6b6a6f7db2ad` |
| **`YOLO11n-cls`** | 128x128 RGB | 0.6589 | 0.6107 | 0.6165 | **0.9149** | 0.0526 -> **0.0133** | `1.2395` | `31256962c45d004b66abfac47561f952edc2ff37fbeb42bc49e69d67d1798643` |
| `PaperGrayscaleCNN` | 48x48 Gray | 0.4493 | 0.4245 | 0.3907 | - | Calibrated | `0.6184` | `b240914a93def5db1f17073adbd9b698b1c368e39770908166fdd59f499a93a2` |

**Per-Class Highlight (`YOLO11n-cls`, `n=7092`)**: `happy` F1 `0.871` (`support=1767`), `surprise` F1 `0.760` (`792`), `neutral` F1 `0.633` (`1225`), `angry` F1 `0.582` (`946`), `sad` F1 `0.548` (`1240`), `disgust` F1 `0.487` (`109`), `fear` F1 `0.435` (`1013`). Underrepresented `disgust` and subtle `fear`/`sad` boundaries are the primary error modes.

### B. Temporal, Supplementary Posture, and Eye Models
1. **Temporal `TemporalCNNLSTM` (`02_FER_CNN_LSTM_Training.ipynb`, CREMA-D Actor-Disjoint `n=450` Test Clips)**:
   - Best Val Macro-F1: `0.5474` (trained in `79.6s` on CUDA)
   - Held-Out Actor Test: **Top-1 `0.4978`**, **Balanced Accuracy `0.4865`**, **Macro-F1 `0.4808`**, Single-Frame Flip Rate `0.4119`, Sequence Latency `0.55 ms/seq`, `T = 1.5618`.
   - Checkpoint: `data/vision/models/temporal_cnn_lstm.pt` (`0.98 MB`, SHA-256 `bb9da4c8f2394c59ea5929499f65702bb868d509e3c656908ff67d774f4339fd`).
2. **Hand Movement `MobileNetV2` (`03_Hand_Posture_MobileNetV2.ipynb`, Subject-Disjoint `08-09`)**:
   - Held-Out Subject Test: **Top-1 `0.8944`**, **Balanced Accuracy `0.8944`**, **Macro-F1 `0.8918`**.
   - Checkpoint: `data/vision/models/hand_posture_mobilenetv2.pt` (`9.19 MB`, SHA-256 `a3c576e6d02957c83d163c951b5e7fbcee4a70279881eb1cd4ff72f3f124b6ea`).
3. **Experimental `EyeEmotionCNN` (`04_Eye_Emotion_CNN.ipynb`, DIU `n=62` Test)**:
   - Held-Out Test: **Top-1 `0.5000`**, **Balanced Accuracy `0.4996`**, **Macro-F1 `0.5053`**. Confirms standalone eye crop emotion accuracy is limited; primary drowsiness detection uses mathematical EAR geometry (`open=0.6667`, `closed=0.0667`, `threshold=0.21`).
   - Checkpoint: `data/vision/models/eye_emotion_cnn.pt` (`0.29 MB`, SHA-256 `64ffe94cc190b147f0fb4353f787fb0be9082564dad1838698ddd5f1cfdb777a`).

---

## 3. ESP32-CAM Degradation Stress Test & Calibration Abstention (`Kernels 05 & 06`)
Measured on `n=831` class-balanced FER-2013 test images (`YOLO11n-cls`):
- **Clean**: Top-1 `0.6197` | Macro-F1 `0.6154`
- **Low-Light (60% brightness)**: Top-1 `0.6065` | Macro-F1 `0.6029`
- **Gaussian Blur (`r=1.5`)**: Top-1 `0.5704` | Macro-F1 `0.5518`
- **Upper-Face Eye Occlusion**: Top-1 `0.5331` | Macro-F1 `0.5186`
- **Heavy JPEG Compression (`Q=22`)**: Top-1 `0.5054` | Macro-F1 `0.4828`

**Abstention Threshold Sweep (`YOLO11n-cls`, calibrated `T=1.2395`)**:
- `conf >= 0.35`: `93.73%` coverage -> `65.10%` selective accuracy
- `conf >= 0.40` (deployed default): `85.91%` coverage -> `67.77%` selective accuracy
- `conf >= 0.50`: `69.58%` coverage -> `73.33%` selective accuracy
- `conf >= 0.60`: `53.38%` coverage -> `81.28%` selective accuracy

**Local Apple M1 CPU Inference Latency**:
- `YOLO11n-cls`: `7.04 ms / frame`
- `YOLOv8n-cls`: `6.16 ms / frame`
- `PaperGrayscaleCNN`: `8.54 ms / frame`

---

## 4. Remaining Gaps & Honest Scope
- **9-Class Extension (`boring`, `stress`)**: Awaits user-authorized access to AffectNet or verified workplace stress image/video datasets (`DATASET_MANIFEST.json`).
- **Live Physical ESP32-CAM Hardware Session**: ESP32-CAM WebSocket frame pipeline (`SPRV` + `SCAP`) is verified via WebSocket & HTTP integration tests; physical webcam/ESP32-CAM accuracy under user room lighting should be verified interactively when hardware is powered on.
- **Note on `01` Kaggle Run**: All three FER models (`yolo11n-cls.pt`, `yolov8n-cls.pt`, `paper_grayscale_cnn.pt`) completed training and evaluation in Kernel 01; only a final `shutil.SameFileError` prevented the `YOLO11n-cls 48x48` summary JSON from copying at the end, and both `01_FER_YOLO11n_Training.ipynb` and `PaperGrayscaleCNN` full test evaluation (`05_Model_Evaluation.ipynb`) were fixed and completed.
