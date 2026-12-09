# Health Vision Model Cards

All trained model checkpoints live under `data/vision/models/` with matching `.meta.json` sidecar files and SHA-256 verification. Reference-paper metrics and our independently measured Kaggle/local metrics are strictly separated below.

## Independently Measured Results (Trained on Kaggle & Verified Locally)

| Model Name | Weight File (Size) | SHA-256 (Prefix) | Dataset & Split Protocol | Measured Test Top-1 | Balanced Acc | Macro-F1 | Calibrated ECE (`T`) | Local M1 CPU Latency |
|---|---|---|---|---|---|---|---|---|
| `fer_yolo11n_cls` | `yolo11n-cls.pt` (3.20 MB) | `31256962c45d` | `msambare/fer2013` (7 classes, SHA-256 dedup, `n=7092`) | **0.6589** | 0.6107 | 0.6165 | **0.0133** (`T=1.2395`) | 7.04 ms/frame |
| `fer_yolov8n_cls` | `yolov8n-cls.pt` (2.98 MB) | `84c6b4bea107` | `msambare/fer2013` (7 classes, SHA-256 dedup, `n=7092`) | **0.6623** | **0.6293** | **0.6330** | 0.0141 (`T=1.3670`) | **6.16 ms/frame** |
| `fer_grayscale_cnn` | `paper_grayscale_cnn.pt` (1.29 MB) | `b240914a93de` | `msambare/fer2013` (7 classes, `n=7178` test) | 0.4493 | 0.4245 | 0.3907 | `T=0.6184` | 8.54 ms/frame |
| `temporal_cnn_lstm` | `temporal_cnn_lstm.pt` (0.98 MB) | `bb9da4c8f239` | `stefanogiannini/crema-d-video` (6 classes, actor-disjoint `n=450` clips) | 0.4978 | 0.4865 | 0.4808 | `T=1.5618` | 0.55 ms/seq (GPU) |
| `hand_posture_mobilenetv2` | `hand_posture_mobilenetv2.pt` (9.19 MB) | `a3c576e6d029` | `gti-upm/leapgestrecog` (10 classes, unseen subjects 08-09) | **0.8944** | **0.8944** | **0.8918** | `T=1.0000` | Supplementary only |
| `eye_emotion_cnn` | `eye_emotion_cnn.pt` (0.29 MB) | `64ffe94cc190` | `mdnymurrahmanshuvo/eye-emotion-dataset-diu` (6 classes, `n=62` test) | 0.5000 | 0.4996 | 0.5053 | `T=1.0000` | Secondary experimental |

## IEEE Paper Reference Figures (Not Our Measured Metrics)
The 2025 IEEE ICIIS paper (DOI `10.1109/ICIIS69028.2026.11450734`) reported `94.5%` validation Top-1 for `YOLO11n-cls` on their combined AffectNet+custom 9-class split, `78.2%` for their `CNN+LSTM`, `85.31%` for `MobileNetV2`, and `61.83%` for `EyeEmotionCNN`. Our FER-2013 7-class benchmark cleanly establishes `65.89%` (`YOLO11n-cls`) and `66.23%` (`YOLOv8n-cls`) on `msambare/fer2013` after strict SHA-256 deduplication, and `89.44%` on unseen `leapgestrecog` subjects for `MobileNetV2`. Note `boring` and `stress` from the 9-class ontology require licensed AffectNet or Stress Faces datasets and were NOT fabricated from FER-2013.

## Scope & Ethical Limits
- **Non-Diagnostic**: Outputs estimate visible facial expression, eye-closure, and hand/posture cues only; they never diagnose depression, clinical stress, fatigue disorders, or medical conditions.
- **No Identity Recognition**: Zero facial embeddings, identity tracking, or demographic profiling.
- **Abstention Gate**: Low-confidence predictions below the checkpoint's `abstention_threshold` (`0.35`-`0.40`) return `uncertain` rather than forcing an arbitrary class.
