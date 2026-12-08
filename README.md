<div align="center">

# AI Powered Health Intilligence System 🩺🤖

**An end-to-end, production-grade Multimodal Health Telemetry, Clinical Hybrid RAG, and Zero-Delay Live Voice Intelligence Platform engineered for real-time NodeMCU ESP8266 physiological monitoring, explainable threshold alerts, and evidence-grounded conversational health guidance.**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-BiLSTM_&_DistilBERT-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FAISS](https://img.shields.io/badge/Hybrid_RAG-BM25_+_FAISS_RRF-0f8a62?style=flat-square)](backend/app/rag/)
[![PyTest](https://img.shields.io/badge/Backend_Tests-42_Passing-22c55e?style=flat-square&logo=pytest&logoColor=white)](tests/)
[![Frontend](https://img.shields.io/badge/Frontend_Tests-14_Passing-22c55e?style=flat-square&logo=nodedotjs&logoColor=white)](frontend/test_frontend.js)
[![Azure Deployed](https://img.shields.io/badge/Azure_Deployed-Central_India-0078D4?style=flat-square&logo=microsoftazure&logoColor=white)](https://aipoweredhealthintelligencesystem-fmedfcdwajdnfmac.centralindia-01.azurewebsites.net)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](Dockerfile)
[![Render](https://img.shields.io/badge/Render-Blueprint_Ready-46E3B7?style=flat-square&logo=render&logoColor=black)](render.yaml)
[![License](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)

<p align="center">
  🌐 <b>Azure Deployed Link:</b> <a href="https://aipoweredhealthintelligencesystem-fmedfcdwajdnfmac.centralindia-01.azurewebsites.net">aipoweredhealthintelligencesystem-fmedfcdwajdnfmac.centralindia-01.azurewebsites.net</a> &nbsp;&bull;&nbsp;
  💻 <b>GitHub Repository:</b> <a href="https://github.com/MohammadFayasKhan/AIPoweredHealthIntilligenceSystem">AIPoweredHealthIntilligenceSystem</a> &nbsp;&bull;&nbsp;
  📘 <b>Deployment Guide:</b> <a href="docs/DEPLOYMENT_AND_OPERATIONS.md">docs/DEPLOYMENT_AND_OPERATIONS.md</a>
</p>

</div>

---

## 📋 System Specification Summary

| Parameter | Official Specification |
| :--- | :--- |
| **Project Title** | **AI Powered Health Intilligence System** |
| **Hardware Node** | **NodeMCU ESP8266 (ESP-12E)** + **HW-227 Pulse** + **GY-906 (MLX90614) IR Temp** + **DHT11** + **16x2 I2C LCD** |
| **Backend Architecture** | **FastAPI + Uvicorn + WebSockets + SQLite (WAL) + Hybrid RAG (BM25 + FAISS RRF)** |
| **Clinical NLP Pipeline** | **BiLSTM-Attention & DistilBERT Intent Classifiers, Negation-Aware Clinical NER, Summarizer & Decoding Lab** |
| **Conversational Voice Agent** | **Zero-Delay Sentence-Streaming TTS (Fish Audio `s3-pro` + Groq Orpheus Fallback) & Groq Whisper STT (VAD)** |
| **Frontend Workspace** | **3-Tab Vanilla SPA (`Dashboard`, `NLP Chatbot`, `RAG`) with Fixed-Left / Scrollable-Right Light-Mode Layout** |
| **Live Azure Deployment** | **[`https://aipoweredhealthintelligencesystem-fmedfcdwajdnfmac.centralindia-01.azurewebsites.net`](https://aipoweredhealthintelligencesystem-fmedfcdwajdnfmac.centralindia-01.azurewebsites.net)** |
| **GitHub Repository** | **[`https://github.com/MohammadFayasKhan/AIPoweredHealthIntilligenceSystem`](https://github.com/MohammadFayasKhan/AIPoweredHealthIntilligenceSystem)** |
| **Technical Documentation** | **[`docs/`](docs/)** |

---

## 📖 System Overview

The **AI Powered Health Intilligence System** unifies real-time embedded physiological sensing, explainable physiological threshold alerts, hybrid clinical guideline retrieval (RAG), and a lively zero-delay voice assistant into a single cohesive platform.

Instead of presenting raw noisy sensor numbers or ungrounded generic chatbot text, every reading flows through a structured signal-processing, clinical alerting, and evidence-citation pipeline:

```text
[NodeMCU ESP8266 Sensor Node]  (HW-227 Pulse + GY-906 Skin IR + DHT11 Room + 16x2 I2C LCD)
        │
        ▼
[Signal Filtering & Quality Gate]  ──(Rolling Median + EMA, Outlier Flagging, Last-Held Persistence)
        │
        ▼
[Explainable Alert Engine]  ──(Hysteresis-Protected Thresholds + Plain-Language "Why" & Suggested Actions)
        │
        ▼
[Hybrid Medical RAG Engine]  ──(BM25 Lexical + FAISS Dense Embeddings + Reciprocal Rank Fusion + Citations)
        │
        ▼
[Clinical NLP & Guardrails]  ──(BiLSTM-Attention / DistilBERT Intent + Negation-Aware Clinical NER)
        │
        ▼
[Zero-Delay Streaming Voice Chatbot]  ──(SSE Token Stream -> Sentence 1 Immediate Fish Audio TTS + VAD Mic Barge-In)
        │
        ▼
[3-Tab Light-Mode Health Dashboard & Live 16x2 LCD Carousel]
```

---

## 🌟 Key Engineering Advantages

1. **Fixed-Left / Scrollable-Right Split Dashboard:** Inspired by high-density field telemetry consoles, the left `Sensor Telemetry` panel (2x2 live cards, manual sliders, quick presets, and signal freshness) stays locked in place while the right intelligence pane scrolls independently across AI Wellness Assessment, Explainable Alerts, Derived Window Metrics, and Telemetry Trends.
2. **Last-Held Reading Persistence:** Lifting a fingertip from the `HW-227` optical pulse sensor never blanks the dashboard to `--`; the last verified reading per metric is cleanly preserved with a `LAST HELD` indicator until the next live pulse arrives.
3. **Explainable Alerts with Actionable Suggestions:** Every physiological alert explains *why* it triggered, lists concrete safe wellness actions, filters out hardware/wiring noise, and includes a 1-click **Ask Chatbot** button to retrieve clinical guideline context immediately.
4. **Zero-Delay Live Sentence-Streaming Voice Agent:** Modeled after `OneeLpuAgent`, the chatbot dispatches Sentence 1 to Fish Audio (`s3-pro`, with automatic Groq Orpheus fallback) *while* the LLM is still streaming Sentence 2+, prefetching subsequent sentences in parallel with zero-CLS floating voice overlay and instant microphone barge-in.
5. **Hybrid Clinical RAG (BM25 + FAISS RRF):** Combines dense `all-MiniLM-L6-v2` semantic search with BM25 lexical scoring via Reciprocal Rank Fusion, supporting live PDF/Markdown/TXT uploads, background index rebuilds, and inline `[C1]` citation inspection.
6. **Dedicated Isolated-Pin ESP8266 Firmware:** Software-isolated I2C buses (`D2/D1` for GY-906 IR temp, `D6/D7` for 16x2 LCD at `0x27`/`0x3F`), `A0` adaptive PPG heart-rate detector for `HW-227`, `D5` for `DHT11`, flicker-free 5-screen LCD carousel, and non-blocking Wi-Fi auto-reconnect with LAN/hotspot auto-discovery.

---

## 🏗️ Architecture & Execution Flow

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                        EDGE HARDWARE & WEB WORKSPACE                        │
│  NodeMCU ESP8266 (HW-227, GY-906, DHT11, 16x2 LCD) • Browser SPA • Voice   │
│                                                                             │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │ Vanilla HTML5 / CSS3 / ES6 Dashboard (frontend/)                      │  │
│  │ ├─ Tab 1 (Dashboard): Fixed 2x2 Vitals + Explainable Alerts + Charts  │  │
│  │ ├─ Tab 2 (NLP Chatbot): SSE Stream + Sentence-Streaming TTS + VAD Mic │  │
│  │ └─ Tab 3 (RAG): Hybrid Search + Upload + BiLSTM/DistilBERT/NER Lab    │  │
│  └──────────────────────────────────┬────────────────────────────────────┘  │
└─────────────────────────────────────┼───────────────────────────────────────┘
                                      │ REST / SSE / WebSocket (/api/v1/*)
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    FASTAPI PRODUCTION BACKEND (backend/)                    │
│                                                                             │
│  ├─ IoT Ingestion & Signal Processing (Rolling Median, EMA, Quality Gate)   │
│  ├─ Physiological Alert Engine (Hysteresis Rules + Explainable Guidance)    │
│  ├─ Hybrid RAG Engine (SQLite Chunks + BM25 + FAISS Dense + RRF Rerank)     │
│  ├─ Clinical NLP Lab (BiLSTM-Attention, DistilBERT, NER, Attention, ROUGE)  │
│  ├─ Health Chatbot Orchestrator (Groq LLM + Clinical Tools + Guardrails)    │
│  └─ Dual-Provider Voice Router (Groq Whisper STT + Fish Audio / Groq TTS)   │
└─────────────────────────────────────┬───────────────────────────────────────┘
                                      │ Persistent Local / Mounted Storage
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PERSISTENT STORAGE & ARTIFACTS (data/)                   │
│  ├─ data/sqlite/health_monitor.db  (Telemetry, Alerts, Docs, Chat History)  │
│  ├─ data/faiss/medical_guidelines.index  (Dense Vector Index)               │
│  └─ data/models/  (BiLSTM-Attention & DistilBERT Intent Checkpoints)        │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Technology Stack

| Domain | Technology | Purpose |
| :--- | :--- | :--- |
| **Backend Service** | **FastAPI 0.115+**, **Uvicorn**, **WebSockets** | Async REST API, SSE token streaming, and real-time telemetry push |
| **Hybrid RAG & Search** | **FAISS**, **Sentence-Transformers**, **BM25** | Dense + lexical clinical guideline retrieval with RRF fusion |
| **Clinical NLP Models** | **PyTorch**, **Transformers (DistilBERT, Flan-T5)** | Intent classification, clinical NER, self-attention inspection, summarization |
| **LLM & Voice AI** | **Groq LLM**, **Groq Whisper STT**, **Fish Audio `s3-pro` TTS** | Grounded health reasoning, low-latency ASR, and streaming voice synthesis |
| **Frontend Dashboard** | **Vanilla HTML5**, **CSS3 (`light-dark()`)**, **ES6**, **Chart.js** | Zero-build-step 3-tab Light/Dark dashboard with zero-CLS voice UI |
| **Embedded Hardware** | **NodeMCU ESP8266**, **HW-227**, **GY-906**, **DHT11**, **16x2 LCD** | Real-time edge physiological sensing and local LCD readout |
| **Persistence** | **SQLite (WAL Mode)**, Online Backup/Restore | Single-file ACID storage for telemetry, alerts, corpus, and chats |
| **Testing & DevOps** | **PyTest (42 tests)**, **Node Test Runner (14 tests)**, **Docker** | End-to-end API, RAG, voice, security, and UI verification |

---

## 🔌 NodeMCU ESP8266 Hardware Pinout

| Module | Interface | NodeMCU ESP8266 Pins | Role |
| :--- | :--- | :--- | :--- |
| **HW-227 Optical Pulse** | Analog PPG | `A0` (Signal), `3V3`, `GND` | Adaptive 100 Hz heart-rate BPM detection |
| **GY-906 (MLX90614)** | Software I2C (`0x5A`) | `D2` (SDA), `D1` (SCL), `3V3`, `GND` | Non-contact IR skin surface temperature |
| **16x2 I2C LCD (HW-61)** | Software I2C (`0x27`/`0x3F`) | `D6` (SDA), `D7` (SCL), `VU/VIN` (5V), `GND` | Flicker-free 5-screen live vital carousel |
| **DHT11 Module** | Digital 1-Wire | `D5` (GPIO 14), `3V3`, `GND` | Ambient room temperature & relative humidity |

See [firmware/HARDWARE_WIRING.md](firmware/HARDWARE_WIRING.md) and [firmware/HealthMonitor_ESP8266/HealthMonitor_ESP8266.ino](firmware/HealthMonitor_ESP8266/HealthMonitor_ESP8266.ino) for full flashing instructions.

---

## 📁 Repository Organization

```text
AIPoweredHealthIntilligenceSystem/
├── README.md                                 # Project overview, architecture & deployment guide
├── Dockerfile                                # Production container build (dynamic $PORT)
├── docker-compose.yml                        # Single-command Docker deployment with /app/data mount
├── render.yaml                               # 1-click Render Blueprint (Docker + persistent disk)
├── requirements.txt                          # Production Python dependencies
├── .env.example                              # Environment configuration template (safe, no secrets)
├── app.py                                    # ASGI entrypoint
│
├── backend/                                  # FastAPI Production Backend
│   └── app/
│       ├── main.py                           # App lifespan, no-cache static headers, routing
│       ├── config.py                         # Typed Pydantic settings
│       ├── api/v1/endpoints/                 # iot, alerts, chat, voice, documents, nlp_lab, health
│       ├── db/                               # SQLite migrations, repositories, online backups
│       ├── rag/                              # PDF/MD parser, chunker, FAISS + BM25 RRF retriever
│       ├── nlp/                              # BiLSTM, DistilBERT, Clinical NER, attention, decoding
│       └── services/                         # Chatbot orchestrator, Fish Audio & Groq voice router
│
├── frontend/                                 # Zero-Build-Step 3-Tab Web Workspace
│   ├── index.html                            # AgriRover light-mode layout + OneeLpuAgent chatbot
│   ├── style.css                             # Adaptive light-dark() tokens, fixed-left split grid
│   ├── app.js                                # WebSocket telemetry, explainable alerts, streaming TTS
│   └── test_frontend.js                      # 14 automated Node.js unit & architecture tests
│
├── firmware/                                 # NodeMCU ESP8266 Firmware & Diagnostic Tools
│   ├── HealthMonitor_ESP8266/                # Main production firmware + config.example.h
│   ├── I2C_Bus_Scanner/                      # Pin-pair I2C hardware scanner
│   └── HARDWARE_WIRING.md                    # Pinout & troubleshooting guide
│
├── scripts/                                  # Corpus bootstrap & NLP training/evaluation scripts
├── docs/                                     # Architecture, API reference, and deployment guides
└── tests/                                    # 42 automated PyTest backend tests
```

---

## ⚙️ Installation & Local Development

### 1. Clone the Repository
```bash
git clone https://github.com/MohammadFayasKhan/AIPoweredHealthIntilligenceSystem.git
cd AIPoweredHealthIntilligenceSystem
```

### 2. Configure Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add GROQ_LLM_API_KEY, GROQ_STT_API_KEY, GROQ_TTS_API_KEY, and FISH_API_KEY
```

### 3. Bootstrap Clinical RAG Corpus & Start Server
```bash
python scripts/bootstrap_corpus_and_index.py
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --workers 1
```
Open `http://localhost:8000/` in your browser (OpenAPI docs at `http://localhost:8000/docs`).

---

## 🚀 Deployment Options (Render, Railway, Cloud Run, Docker vs. Vercel)

| Platform | Supported? | Why / Notes |
| :--- | :--- | :--- |
| **Render (`render.yaml`)** | **Recommended** | Native Docker runtime, HTTPS for browser microphone STT, persistent `/app/data` disk, WebSockets. |
| **Railway** | **Recommended** | Auto-detects `Dockerfile`, persistent `/app/data` volume, WebSockets, automatic HTTPS. |
| **Google Cloud Run** | **Supported** | Containerized FastAPI (`--max-instances 1`, `2Gi` RAM), HTTPS out of the box. |
| **Docker Compose (VPS / LAN)** | **Recommended** | Best for local live NodeMCU ESP8266 demos (`docker compose up --build -d`). |
| **Vercel** | **Not Recommended** | Vercel Serverless Functions have a 250 MB bundle limit, no persistent disk for SQLite/FAISS, no long-lived WebSockets, and short execution timeouts (incompatible with PyTorch/Sentence-Transformers + WebSocket IoT). |

Full step-by-step deployment instructions for **Render**, **Railway**, **Google Cloud Run**, **Docker**, and **NodeMCU ESP8266** are in [docs/DEPLOYMENT_AND_OPERATIONS.md](docs/DEPLOYMENT_AND_OPERATIONS.md).

---

## 🧪 Testing & Verification Matrix

```bash
# Run frontend verification suite (14 passing tests)
node --check frontend/app.js && node --test frontend/test_frontend.js

# Run backend PyTest suite (42 passing tests)
.venv/bin/python -m pytest -q
```

---

## 👨‍💻 Author & Credits

<div align="center">

**Mohammad Fayas Khan**  
*AI Systems, Embedded IoT Health Telemetry & Multimodal RAG Engineering*

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/MohammadFayasKhan/AIPoweredHealthIntilligenceSystem)

</div>

---

## 📝 License

This project is licensed under the [MIT License](LICENSE).
