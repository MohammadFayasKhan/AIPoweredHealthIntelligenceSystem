# System Architecture & Multimodal Data Contracts

## 1. Layered System Topology

```text
+-----------------------------------------------------------------------------+
|                    1. EDGE & VOICE HARDWARE LAYER                           |
|  ESP32 DevKit Vital Node (Arduino C++)     XiaoZhi ESP32-S3 (Optional)      |
|  - MAX30102 (0x57): HR & SpO2 (100Hz PPG)  - INMP441 I2S Mic + MAX98357A   |
|  - MLX90614ESF (0x5A): IR Skin Surface     - WakeNet + WS Audio/MCP        |
|  - DHT11 (GPIO 4): Ambient Temp & RH                                         |
|  - SSD1306 OLED (0x3C): Local Display                                        |
+---------------------------+------------------------------+------------------+
                            | HTTP POST /api/v1/iot/telemetry  | WS /api/v1/xiaozhi/ws
                            v                                  v
+-----------------------------------------------------------------------------+
|                    2. FASTAPI BACKEND & ORCHESTRATION                       |
|  - IoT Ingestion & Signal Quality Gate (DC/AC, Finger & PI gating, Median)  |
|  - Alert Hysteresis Engine (Consecutive Breaches, Device vs Clinical)       |
|  - Hybrid RAG (FAISS IndexFlatIP + BM25Okapi + RRF + Citation/Number Audit) |
|  - Clinical NLP Lab (BiLSTM+Attention, DistilBERT, NER, Flan-T5, DistilGPT2) |
|  - Controlled Agent Tool Registry (Read-only Pydantic schemas + Audit Log)  |
|  - Groq Cloud Providers (3 isolated API keys: LLM, Whisper STT, Orpheus TTS)|
+---------------------------+------------------------------+------------------+
                            | SQLite WAL + FAISS Disk       | WS /live-ws + REST
                            v                               v
+-----------------------------------------------------------------------------+
|            3. LOCAL PERSISTENCE             |  4. CLINICAL DASHBOARD SPA    |
|  - SQLite (`health_monitor.db`)             |  - Light / Dark / System Theme|
|  - Versioned Migrations + Online Backup     |  - Live Vitals & Trends       |
|  - FAISS (`medical_guidelines.index`)       |  - Grounded Chat + Voice UI   |
+---------------------------------------------+-------------------------------+
```

## 2. End-to-End Sequence Flows

```mermaid
sequenceDiagram
    participant ESP as ESP32 Vital Node
    participant API as FastAPI Backend
    participant DB as SQLite + FAISS
    participant LLM as Groq qwen/qwen3.8-27b
    participant UI as Browser Dashboard

    ESP->>API: POST /api/v1/iot/telemetry (JSON)
    API->>API: Finger & Quality Gate + Rolling Median/EMA
    API->>DB: Transactional Write (raw_telemetry + processed_observations)
    API->>API: Alert Hysteresis Evaluation
    API-->>UI: WS TELEMETRY_UPDATE / ALERT_TRIGGERED

    UI->>API: POST /api/v1/chat/ask
    API->>API: Gate 1 (Emergency/Advice Guardrail + Intent + NER)
    API->>DB: Agent Tools (get_latest_vitals, query_vital_trends)
    API->>DB: Hybrid Search (FAISS + BM25 RRF)
    API->>LLM: Grounded Synthesis Prompt
    LLM-->>API: Draft Answer with [C1] Markers
    API->>API: Gate 3 (Citation & Numeric Provenance Audit)
    API-->>UI: Answer + Citations + Tool Trace + Disclaimer
```

## 3. Data Isolation & Honest State Contracts
- **Raw vs Derived**: `raw_telemetry` persists unmodified hardware JSON; `processed_observations` stores filtered values and quality scores; `/api/v1/iot/analytics` derives windowed statistics (`min`, `max`, `mean`, `stdev`, `slope_per_sample`).
- **Hardware vs User-Entered**: Hardware packets set `is_simulated=false` (`source_mode="LIVE_DEVICE"`), while manual logs set `source_mode="USER_ENTERED"` (`device_id="manual-entry"`). Simulated payloads (`is_simulated=true`) are rejected at validation.
- **Temperature Semantics**: `ambient_temp_c` (DHT11 room air) and `skin_surface_temp_c` (MLX90614ESF non-contact forehead/wrist IR) are stored, plotted, and prompted separately from core body temperature.
