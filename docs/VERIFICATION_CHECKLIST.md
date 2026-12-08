# Engineering Verification Checklist

This checklist records only genuinely implemented, executed, and verified results from this build.

| Subsystem | Verification Method | Status | Observed Evidence |
|---|---|---|---|
| **Python Environment & Linting** | `.venv/bin/ruff check backend tests scripts` | **PASS** | 0 lint errors across backend, tests, and scripts |
| **SQLite Persistence & Backup** | `.venv/bin/pytest -q` | **PASS** | Idempotent migrations v1-v5 (no chat history storage, simulated data purged, Fish Audio default TTS), online backup, restore, 30d pruning |
| **Agentic Streaming & `speech_summary` TTS** | `pytest tests/test_fish_audio_and_tts_router.py tests/test_agentic_streaming_and_voice.py` | **PASS** | In-memory active session SSE streaming, `speech_summary` isolation, Fish Audio default + isolated Groq Orpheus TTS switch, strict binary validation |
| **Frontend Unit & DOM Contract** | `node frontend/test_frontend.js` | **PASS** | 13/13 Node tests passing (branding, Light/Dark modes, toggle switches, Fish Audio default, `SmoothTokenPacer`, safe Markdown, zero em dashes) |
| **Headless Chrome Visual & Interactive Audit** | Chrome DevTools Browser Check (`1440x900` Light/Dark + `390x844` Mobile) | **PASS** | Verified 6 routes, clean empty states, streaming assistant, Fish Audio / Groq TTS switch, notifications popover, portal tooltips, manual entry dialog |
| **XiaoZhi Protocol & MCP** | `pytest tests/test_xiaozhi_protocol_and_mcp.py` | **PASS** | `hello` handshake, `tools/list`, `tools/call`, token masking, `speech_summary` routing verified; physical ESP32-S3 board not attached locally |
| **Physical Hardware Integration** | Physical MCU Check | **NOT ATTACHED** | Physical ESP32 sensors (`MAX30102`, `MLX90614`, `DHT11`) and XiaoZhi device are not attached to this host; UI displays clean Disconnected / Waiting states and accepts explicit `USER_ENTERED` manual entries |
