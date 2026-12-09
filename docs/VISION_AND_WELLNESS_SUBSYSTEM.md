# Health Vision & Wellness Monitoring Subsystem

## Overview
This module adds opt-in real-time Facial Expression Recognition (FER), mathematical Eye Aspect Ratio (EAR) drowsiness tracking, temporal CNN+LSTM sequence modeling, optional posture/hand cues, and a 6-agent LangGraph wellness workflow to **AI Powered Health Intilligence System**.

Research grounding: *Integrating Facial Emotion Recognition and Wellness Monitoring to Enhance Human Computer Interaction in Workflows* (2025 IEEE 19th ICIIS, DOI `10.1109/ICIIS69028.2026.11450734`).

## Architectural Isolation & Zero Core Interference
- **Toggleable Isolation**: Controlled by `VISION_ENABLED` (default `true`; setting `VISION_ENABLED=false` returns HTTP 503 on `/api/v1/vision/*` and hides vision tools while leaving ESP8266 vitals, HW-227 pulse, GY-906 IR temp, DHT11 room climate, Hybrid RAG, Groq STT/LLM, Fish Audio TTS, and XiaoZhi 100% unaffected).
- **Separate Firmware**: `firmware/ESP32_CAM_HealthVision/` streams capture-only `SPRV` preview and `SCAP` high-res frames over WebSocket without modifying `firmware/HealthMonitor_ESP8266/`.
- **Separate SQLite Tables**: Migration v7 adds `vision_consent_state`, `vision_observations`, `vision_checkins`, `vision_recommendations`, and `vision_workflow_events` without altering v1-v6 tables.
- **Privacy-First Local Processing**: Use `scripts/vision/local_vision_gateway.py` on LAN/workstation to run face detection and FER locally so only non-identifiable aggregated observations reach the cloud backend.

## Privacy, Consent & 24-Hour Retention
- Explicit opt-in switches govern camera access, facial analysis, temporal analysis, drowsiness alerts, posture cues, and audio alerts.
- Raw camera frames are decoded in-memory (with a 16 MP decompression-bomb guard) and never saved to disk by default.
- Stored summary observations, check-ins, and recommendations expire automatically after 24 hours (`VISION_RETENTION_HOURS=24`) or can be wiped immediately via `DELETE /api/v1/vision/privacy/wipe`.
- Zero biometric face recognition, age estimation, or demographic profiling is performed.

## Scientific Honesty & Limitations
- **Non-Diagnostic Cues**: The 9 paper classes (`angry`, `boring`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `stress`, `surprise`) estimate visible facial expressions only and cannot establish clinical stress, depression, anxiety, or medical conditions.
- **Separate Provenance**: Timestamp-aligned HW-227 heart rate and GY-906 skin surface temperature are surfaced alongside visual cues (`<= 120s` delta) without merging them into an invented combined stress score.
- **Honest Model Readiness**: If local model weights (`yolo11n-cls.pt`, `paper_grayscale_cnn.pt`, `temporal_cnn_lstm.pt`) are not yet trained or placed under `data/vision/models/`, the API reports `weights_missing` explicitly.
- **Experimental Remote rPPG**: Disabled by default (`VISION_ALLOW_REMOTE_RPPG_EXPERIMENTAL=false`); optical RGB frames never derive blood oxygen saturation, blood pressure, or body temperature.

## Reproducible Training & Evaluation
1. Install optional CV dependencies on a training/gateway machine: `pip install -r requirements-vision.txt`
2. Place upstream datasets listed in `data/vision/datasets/DATASET_MANIFEST.json` under `data/vision/datasets/raw/`.
3. Prepare deduplicated subject-independent splits: `python scripts/vision/prepare_datasets.py --resolution 128`
4. Train FER models: `python scripts/vision/train_fer_yolo.py --arch yolo11n` (or `--arch grayscale_cnn --data-dir data/vision/datasets/prepared/res_48`)
5. Train temporal model: `python scripts/vision/train_temporal_cnn_lstm.py`
6. Measure local metrics honestly: `python scripts/vision/evaluate_vision_models.py`


## 8. Explainability, Live Overlays, Multi-Stage Breakdown & Chatbot/RAG Integration

### Genuine Dynamic-Layer Grad-CAM (`backend/app/vision/explainability.py`)
- Dynamically discovers the deepest spatial `nn.Conv2d` layer (`H >= 2, W >= 2`) on the actual loaded PyTorch classifier (`YOLOv8n-cls` / `YOLO11n-cls` -> `model.9.conv.conv`, `[1, 1280, 4, 4]`, or `PaperGrayscaleCNN` fallback).
- Computes real forward activations and backward gradients for the predicted class or any user-selected class from the verified 7-class FER-2013 ontology.
- Reports `flat_gradient` honestly when a low-probability class has zero positive ReLU activation rather than fabricating a heatmap.
- Ephemeral per-analysis artifacts (original face crop, 128x128 normalized input, magnified eye crop, stage breakdown, and Grad-CAM PNGs) are held strictly in a bounded 16-entry RAM LRU cache (`vision_analysis_cache`) and cleared immediately on `/privacy/wipe`, `/session/reset`, or `/pause`. Raw facial images are never written to SQLite or sent to any LLM.

### New Explainability & Breakdown Endpoints
- `POST /api/v1/vision/analyze-frame`: accepts optional `frame_seq_id` (monotonic stale-frame guard) and `include_gradcam` (`false` for fast live webcam frames, `true` for uploaded photos), returning `analysis_id`, temporary non-biometric `track_id`, `processing_stages`, `stage_timings_ms`, and `ear_details`.
- `GET /api/v1/vision/analyses/recent`: lists recent ephemeral analyses in the active session.
- `GET /api/v1/vision/analyses/{analysis_id}`: returns the complete per-analysis breakdown and in-memory visual artifacts.
- `POST /api/v1/vision/analyses/{analysis_id}/gradcam`: computes or retrieves on-demand Grad-CAM for any supported class and blend opacity (`alpha`).

### Structured Read-Only Assistant & Hybrid RAG Tools (`backend/app/services/agent_tools.py`)
All gated by `settings.VISION_ENABLED` (completely hidden when `VISION_ENABLED=false`) and guaranteed to return zero raw image bytes:
1. `get_latest_vision_observation`
2. `get_vision_analysis_details`
3. `get_vision_processing_breakdown`
4. `get_vision_model_status`
5. `get_latest_drowsiness_observation`
6. `get_vision_confidence_details`
7. `retrieve_vision_wellness_guidance` (queries existing BM25 + FAISS `hybrid_retriever` using structured CV cues + user question, preserving citations and distinguishing clinical guidelines from educational references).

### Measured Local Gateway Latencies (Apple Silicon CPU, Live FastAPI Server)
- Image decode + 16 MP guard: `0.55 ms`
- Quality / blur / brightness gate: `0.81 ms`
- MediaPipe 478-point FaceLandmarker: `15.57 ms`
- YOLOv8n-cls FER classification (calibrated `T=1.37`): `21.29 ms`
- Mathematical 6-point EAR drowsiness: `0.02 ms`
- Cached optional EyeEmotionCNN: `14.41 ms`
- Total warm server inference (webcam, Grad-CAM off): `56.64 ms` (`64.78 ms` full HTTP round-trip)
- On-demand Grad-CAM (`model.9.conv.conv`): `20.19 ms` to `38.23 ms`
