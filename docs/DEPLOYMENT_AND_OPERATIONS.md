# Deployment, Operations & Hardware Setup Guide

This guide covers everything needed to deploy the **AI Powered Health Intilligence System** (FastAPI + Hybrid RAG + Live Sentence-Streaming Voice + NodeMCU ESP8266 hardware) locally, with Docker, or to the cloud.

---

## 1. Prerequisites & API Keys

Copy `.env.example` to `.env` and populate your credentials (never commit `.env`):

| Variable | Purpose | Recommended Value / Notes |
| --- | --- | --- |
| `GROQ_LLM_API_KEY` | Main Health RAG Chatbot reasoning | Required (`gsk_...`) |
| `GROQ_STT_API_KEY` | Microphone speech-to-text (Whisper v3 Turbo) | Required for voice input |
| `GROQ_TTS_API_KEY` | Fallback voice synthesis (Orpheus) | Recommended fallback |
| `FISH_API_KEY` | Primary natural voice synthesis | Required for Fish Audio |
| `FISH_TTS_MODEL` | Fish Audio synthesis model | `s3-pro` (verified low-latency) |
| `IOT_DEVICE_TOKEN` | Optional auth header for ESP8266 telemetry | Leave blank for open LAN or set a shared secret |

---

## 2. Option A: Local / LAN Deployment (Best for Live ESP8266 Demo)

1. **Create virtual environment & install dependencies:**
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```
2. **Bootstrap the medical guideline RAG corpus & FAISS index (first run only):**
   ```bash
   .venv/bin/python scripts/bootstrap_corpus_and_index.py
   ```
3. **Start the FastAPI + WebSocket + Frontend server on all interfaces (`0.0.0.0:8000`):**
   ```bash
   .venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --workers 1
   ```
   > **Important:** Always use `--workers 1` because SQLite, the in-memory WebSocket broadcast hub, and the FAISS vector index share a single process.
4. **Open the Dashboard:**
   - Local browser: `http://localhost:8000/` (microphone voice input works automatically on `localhost`).
   - Other devices on LAN/hotspot: `http://<YOUR_MAC_LAN_IP>:8000/`.

---

## 3. Option B: Docker & Docker Compose Deployment

Ideal for reproducible single-server or Raspberry Pi / Linux VPS hosting with persistent SQLite and FAISS storage:

```bash
cp .env.example .env
# Edit .env with your Groq and Fish Audio API keys

docker compose up --build -d
curl -f http://localhost:8000/health/live
```

- `./data` is bind-mounted to `/app/data` so `data/sqlite/health_monitor.db`, backups, trained NLP checkpoints, and `data/faiss/` survive container restarts and rebuilds.
- View logs: `docker compose logs -f health-monitor-api`
- Stop: `docker compose down`

---

## 4. Option C: Cloud Deployment (Render / Railway / Google Cloud Run)

Because browser microphone capture (`navigator.mediaDevices.getUserMedia`) requires **HTTPS** outside `localhost`, deploying to a managed HTTPS host gives you full voice + chat access from any phone or laptop.

### Deploy on Render (1-Click Blueprint via `render.yaml`)
1. Push this repository to GitHub (confirm `.env` is ignored by `.gitignore`).
2. In the Render dashboard, click **New -> Blueprint**, select your repository, and Render will automatically read `render.yaml`.
3. Fill in the secret environment variables (`GROQ_LLM_API_KEY`, `GROQ_STT_API_KEY`, `GROQ_TTS_API_KEY`, `FISH_API_KEY`, and optional `IOT_DEVICE_TOKEN`).
4. Render builds the `Dockerfile`, mounts a 2 GB persistent disk at `/app/data`, verifies `/health/live`, and serves your app over HTTPS (e.g. `https://health-monitoring-multimodal.onrender.com`).

### Deploy on Railway
1. Create a new project -> **Deploy from GitHub repo** (Railway detects `Dockerfile` automatically).
2. Add a **Volume** mounted at `/app/data`.
3. Add your `.env` keys in **Variables** (`PORT` is automatically injected by Railway and handled by `Dockerfile`).

### Deploy on Google Cloud Run
```bash
gcloud run deploy health-monitoring-multimodal \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --min-instances 1 \
  --max-instances 1 \
  --set-env-vars "ENVIRONMENT=production,FISH_TTS_MODEL=s3-pro,TTS_DEFAULT_PROVIDER=fish_audio"
```
> Set `GROQ_LLM_API_KEY`, `GROQ_STT_API_KEY`, `GROQ_TTS_API_KEY`, and `FISH_API_KEY` via Cloud Run Secrets or `--set-env-vars`. Keep `--max-instances 1` when using local SQLite/FAISS.

---

## 5. Connecting the NodeMCU ESP8266 Hardware Node

1. Open `firmware/HealthMonitor_ESP8266/HealthMonitor_ESP8266.ino` in Arduino IDE (`NodeMCU 1.0 (ESP-12E Module)`).
2. Copy `config.example.h` to `node_config.h` and set:
   - `WIFI_SSID` and `WIFI_PASSWORD` (2.4 GHz Wi-Fi or iPhone Personal Hotspot with *Maximize Compatibility* enabled).
   - `BACKEND_BASE_URL` = your Mac LAN IP (e.g. `"http://172.20.10.3:8000"`) or your deployed cloud server URL.
   - `IOT_DEVICE_TOKEN` (if enabled on the backend).
3. Flash the NodeMCU and confirm in Serial Monitor (`115200` baud):
   `HW(LCD=OK@0x27 GY906=OK HW227=OK DHT=OK)` and `API:200`.

---

## 6. Operations, Backups & Verification Checklist

- **Liveness probe:** `GET /health/live` -> `{"status": "alive"}`
- **Readiness probe:** `GET /health/ready` -> verifies SQLite, FAISS vectors, BM25 index, and NLP checkpoints
- **Online SQLite backup:** `POST /api/v1/admin/backup`
- **Restore backup:** `POST /api/v1/admin/restore` (runs `PRAGMA integrity_check` before swapping)
- **Prune old telemetry:** `POST /api/v1/admin/retention/prune`
- **Run test suites before every release:**
  ```bash
  node --check frontend/app.js
  node --test frontend/test_frontend.js
  .venv/bin/python -m pytest -q
  ```
