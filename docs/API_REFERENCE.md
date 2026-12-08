# REST & WebSocket API Reference

Base Prefix: `/api/v1` (plus root `/health/live` and `/health/ready`).

## 1. Health & Diagnostics
- `GET /api/v1/health`: General status, uptime, FAISS vector count.
- `GET /api/v1/health/live`: Liveness probe (`200 OK`).
- `GET /api/v1/health/ready`: Readiness probe auditing SQLite (`200` vs `503`), FAISS, and NLP checkpoints.
- `GET /api/v1/models/status`: Local NLP model status, `RELEASE_MANIFEST.json`, and masked Groq key readiness.
- `GET /api/v1/diagnostics`: Per-component health, registered ESP32 devices, and recent system events.

## 2. IoT Telemetry & WebSockets
- `POST /api/v1/iot/register`: Register ESP32 board metadata & active sensor list.
- `POST /api/v1/iot/telemetry`: Ingest `ESP32SensorPayload`, compute quality/filters, store raw+processed, run alerts, broadcast WS.
- `GET /api/v1/iot/latest`: Latest verified observation with dynamic freshness (`LIVE`, `RECENT`, `STALE`, `OFFLINE`, `USER_ENTERED`, `NO_DATA`) and computed device `connection_state`.
- `GET /api/v1/iot/history?window=1h&limit=120`: Windowed genuine observations (`5m`, `1h`, `6h`, `24h`, `7d`).
- `GET /api/v1/iot/analytics?window=1h`: Derived statistical summary & sample slopes over genuine telemetry.
- `POST /api/v1/iot/manual`: Log an explicit user-entered vital/ambient reading (`source_mode="USER_ENTERED"`).
- `WS /api/v1/iot/live-ws`: Real-time dashboard push (`INITIAL_STATE`, `TELEMETRY_UPDATE`, `ALERT_TRIGGERED`, `PING`/`PONG`).

## 3. Alerts & Thresholds
- `GET /api/v1/alerts?limit=100&unacknowledged_only=false`
- `POST /api/v1/alerts/{alert_id}/acknowledge`
- `GET /api/v1/alerts/thresholds`
- `PUT /api/v1/alerts/thresholds/{metric_key}`

## 4. Medical Knowledge & RAG
- `GET /api/v1/documents`
- `POST /api/v1/documents/upload`: Multipart PDF/MD/TXT ingestion with SHA-256 deduplication and FAISS rebuild.
- `GET /api/v1/documents/{doc_id}/chunks`
- `DELETE /api/v1/documents/{doc_id}`
- `POST /api/v1/documents/reindex`
- `POST /api/v1/documents/search`: Hybrid BM25 + FAISS RRF inspector.

## 5. Grounded Chatbot, Voice & XiaoZhi
- `POST /api/v1/chat/ask`: Multi-turn RAG + Agent Tool + 3-Gate Guardrail endpoint returning both the formatted `answer` and a validated concise `speech_summary` (`speech_summary_status`: `ready | unavailable`, `speech_unavailable_reason`).
- `POST /api/v1/chat/stream`: Server-Sent Events (`text/event-stream`) streaming agentic turns (`session`, `activity`, `tool_call`, `citations`, `token`, `suggestions`, `done`, `error`), persisting real `web_chat` turns to SQLite.
- `GET /api/v1/chat/sessions`, `POST /api/v1/chat/sessions`, `GET /api/v1/chat/sessions/{id}`, `DELETE /api/v1/chat/sessions/{id}` (delete solo chat), `DELETE /api/v1/chat/sessions` (delete entire chat history).
- `POST /api/v1/chat/suggestions`: Contextual follow-up prompt generation.
- `GET /api/v1/chat/tools/logs`: SQLite agent tool execution audit log.
- `GET /api/v1/voice/providers/status`, `GET /api/v1/voice/capabilities`, `POST /api/v1/voice/transcribe`, `POST /api/v1/voice/transcribe-json`, `POST /api/v1/voice/synthesize` (Fish Audio default `fish_audio` or explicit `groq`, `exact_text=true` for verbatim `speech_summary` playback), `POST /api/v1/voice/converse`.
- `WS /api/v1/xiaozhi/ws`, `GET /api/v1/xiaozhi/status`, `GET /api/v1/xiaozhi/mcp/tools`, `POST /api/v1/xiaozhi/mcp/execute`, `POST /api/v1/xiaozhi/chat` (XiaoZhi WS speaks only validated `speech_summary` and emits `audio_unavailable` if unavailable or rate-limited).

## 6. Settings & SQLite Admin
- `GET /api/v1/settings`, `PUT /api/v1/settings`
- `GET /api/v1/admin/backups`, `POST /api/v1/admin/backup`, `POST /api/v1/admin/restore`, `POST /api/v1/admin/retention/prune`
