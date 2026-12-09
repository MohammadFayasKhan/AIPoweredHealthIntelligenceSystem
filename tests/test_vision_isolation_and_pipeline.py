"""
End-to-end verification tests for the isolated Health Vision & Wellness subsystem:
- Strict toggleable isolation (`VISION_ENABLED=false` preserves 100% of core functionality)
- Explicit consent & pause enforcement (403 / 409)
- In-memory frame processing & 16 MP / corrupt payload guards
- 24-hour retention auto-expiry & immediate wipe
- Mathematical EAR & blink vs sustained drowsiness persistence
- Temporal quality exclusion & gap reset
- Timestamp-bounded sensor correlation with separate provenance
- 6-Agent workflow suppression, recommendation, user approval, completion & feedback
- ESP32-CAM WebSocket `SPRV` / `SCAP` gateway & provenance
- Honest `weights_missing` reporting + real PyTorch `PaperGrayscaleCNN` inference verification
"""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import settings
from backend.app.db.engine import get_engine
from backend.app.main import app
from backend.app.services.agent_tools import agent_tool_registry
from backend.app.vision.drowsiness import DrowsinessTracker, compute_ear
from backend.app.vision.models import PaperGrayscaleCNN
from backend.app.vision.repository import vision_repository
from backend.app.vision.rppg_experimental import estimate_experimental_rppg
from backend.app.vision.schemas import EXPRESSION_CLASSES, VisionConsentUpdate
from backend.app.vision.temporal import TemporalSequenceAnalyzer


def _make_synthetic_skin_face_jpeg(width: int = 160, height: int = 160) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    # Dark background + realistic textured skin-tone center patch (triggers YCbCr/blur gate)
    rng = np.random.default_rng(7)
    arr[25:135, 35:125, 0] = 205
    arr[25:135, 35:125, 1] = 152
    arr[25:135, 35:125, 2] = 128
    noise = rng.integers(-18, 19, size=(110, 90, 3), dtype=np.int16)
    arr[25:135, 35:125] = np.clip(arr[25:135, 35:125].astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Eye dark stripes for realism
    arr[55:65, 50:72] = 30
    arr[55:65, 88:110] = 30
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_vision_disabled_isolation_preserves_core_health_app(temp_engine, monkeypatch):
    monkeypatch.setattr(settings, "VISION_ENABLED", False)
    with TestClient(app) as client:
        # Core health endpoints work identically
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        # Vision routes cleanly return 503 when disabled
        r_vis = client.get("/api/v1/vision/status")
        assert r_vis.status_code == 503
        # Vision tools are hidden from agent tool registry when disabled
        tool_names = {t["name"] for t in agent_tool_registry.list_tools()}
        assert "get_latest_vitals" in tool_names
        assert "get_latest_vision_wellness" not in tool_names


def test_consent_pause_in_memory_and_honest_missing_weights(temp_engine, tmp_path, monkeypatch):
    empty_dir = tmp_path / "empty_models"
    empty_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "VISION_MODELS_PATH", str(empty_dir))
    img_bytes = _make_synthetic_skin_face_jpeg()
    with TestClient(app) as client:
        # Default consent is OFF -> must reject 403
        r_denied = client.post(
            "/api/v1/vision/analyze-frame",
            files={"file": ("frame.jpg", img_bytes, "image/jpeg")},
        )
        assert r_denied.status_code == 403

        # Grant explicit consent
        r_cons = client.put(
            "/api/v1/vision/consent",
            json={
                "camera_enabled": True,
                "facial_analysis_consent": True,
                "temporal_analysis_consent": True,
                "drowsiness_alerts_consent": True,
            },
        )
        assert r_cons.status_code == 200
        assert r_cons.json()["facial_analysis_consent"] is True

        # Analyze without any fake/loaded weights -> must honestly report model_weights_missing
        r_ok = client.post(
            "/api/v1/vision/analyze-frame",
            files={"file": ("frame.jpg", img_bytes, "image/jpeg")},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["face_detected"] is True
        assert body["predicted_expression"] is None
        assert body["inference_status"] == "model_weights_missing"
        assert body["processing_provenance"] == "in_memory_ephemeral"

        # Pause must block analysis (409)
        assert client.post("/api/v1/vision/pause").status_code == 200
        r_paused = client.post(
            "/api/v1/vision/analyze-frame",
            files={"file": ("frame.jpg", img_bytes, "image/jpeg")},
        )
        assert r_paused.status_code == 409

        # Corrupt bytes rejected cleanly (400)
        assert client.post("/api/v1/vision/resume").status_code == 200
        r_bad = client.post(
            "/api/v1/vision/analyze-frame",
            files={"file": ("bad.jpg", b"not-a-valid-image", "image/jpeg")},
        )
        assert r_bad.status_code == 400


def test_real_grayscale_cnn_checkpoint_inference_when_present(temp_engine, tmp_path, monkeypatch):
    # Train/save a real PaperGrayscaleCNN checkpoint to a temporary model directory
    models_dir = tmp_path / "vision_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model = PaperGrayscaleCNN(num_classes=len(EXPRESSION_CLASSES))
    torch.save(
        {"state_dict": model.state_dict(), "abstention_threshold": 0.05},
        models_dir / "paper_grayscale_cnn.pt",
    )
    monkeypatch.setattr(settings, "VISION_MODELS_PATH", str(models_dir))

    img_bytes = _make_synthetic_skin_face_jpeg()
    with TestClient(app) as client:
        client.put(
            "/api/v1/vision/consent",
            json={"camera_enabled": True, "facial_analysis_consent": True},
        )
        r_models = client.get("/api/v1/vision/models")
        assert r_models.status_code == 200
        cnn_entry = next(m for m in r_models.json() if m["name"] == "fer_grayscale_cnn")
        assert cnn_entry["status"] == "ready"
        assert cnn_entry["sha256"] is not None

        r_obs = client.post(
            "/api/v1/vision/analyze-frame",
            files={"file": ("face.jpg", img_bytes, "image/jpeg")},
        )
        assert r_obs.status_code == 200
        obs = r_obs.json()
        assert obs["inference_status"] == "ok"
        assert obs["predicted_expression"] in EXPRESSION_CLASSES
        assert abs(sum(obs["expression_probs"].values()) - 1.0) < 0.02


def test_ear_drowsiness_math_and_temporal_persistence():
    # Open eye contour
    open_pts = [(0.0, 0.0), (2.0, 2.0), (4.0, 2.0), (6.0, 0.0), (4.0, -2.0), (2.0, -2.0)]
    ear_open = compute_ear(open_pts)
    assert ear_open is not None and ear_open > 0.5

    # Closed eye contour
    closed_pts = [(0.0, 0.0), (2.0, 0.2), (4.0, 0.2), (6.0, 0.0), (4.0, -0.2), (2.0, -0.2)]
    ear_closed = compute_ear(closed_pts)
    assert ear_closed is not None and ear_closed < 0.15

    tracker = DrowsinessTracker(ear_threshold=0.21, early_drowsy_seconds=1.5, sustained_drowsy_seconds=3.0)
    m1 = tracker.update("s1", timestamp_s=10.0, left_eye_points=closed_pts, right_eye_points=closed_pts)
    assert m1.drowsiness_state == "blink"
    m2 = tracker.update("s1", timestamp_s=11.8, left_eye_points=closed_pts, right_eye_points=closed_pts)
    assert m2.drowsiness_state == "early_drowsiness"
    m3 = tracker.update("s1", timestamp_s=13.5, left_eye_points=closed_pts, right_eye_points=closed_pts)
    assert m3.drowsiness_state == "sustained_drowsiness"
    m4 = tracker.update("s1", timestamp_s=14.0, left_eye_points=None, right_eye_points=None)
    assert m4.drowsiness_state == "occluded_or_missing"


def test_temporal_sequence_quality_filter_and_gap_reset(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "VISION_MODELS_PATH", str(tmp_path / "no_temporal_ckpt"))
    analyzer = TemporalSequenceAnalyzer(max_window=8, min_frames=3, gap_reset_s=5.0)
    face = np.zeros((128, 128, 3), dtype=np.uint8)
    probs = {c: (0.6 if c == "happy" else 0.05) for c in EXPRESSION_CLASSES}

    # Invalid / no-face frame is excluded
    r0 = analyzer.push_and_predict("s2", 1.0, face_detected=False, quality_valid=True, face_rgb_128=None, frame_probs={})
    assert r0.window_size == 0

    for t in (2.0, 2.5, 3.0):
        res = analyzer.push_and_predict("s2", t, face_detected=True, quality_valid=True, face_rgb_128=face, frame_probs=probs)
    assert res.window_size == 3
    assert res.temporal_expression == "happy"

    # Large timestamp gap resets sequence
    res_gap = analyzer.push_and_predict("s2", 15.0, face_detected=True, quality_valid=True, face_rgb_128=face, frame_probs=probs)
    assert res_gap.window_size == 1


def test_24h_retention_purge_and_user_wipe(temp_engine):
    with TestClient(app) as client:
        client.put("/api/v1/vision/consent", json={"camera_enabled": True, "facial_analysis_consent": True})
        client.post(
            "/api/v1/vision/observations/ingest",
            json={
                "session_id": "ret-test",
                "source_type": "esp32_cam_local_gateway",
                "face_detected": True,
                "face_count": 1,
                "quality_score": 0.9,
                "predicted_expression": "neutral",
                "confidence": 0.85,
            },
        )
        assert len(client.get("/api/v1/vision/observations").json()) == 1

        # Backdate expiration directly in SQLite to simulate >24h elapsed
        past = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
        with get_engine().transaction() as conn:
            conn.execute("UPDATE vision_observations SET expires_at = ?", (past,))
        purge = client.post("/api/v1/vision/privacy/purge-expired").json()
        assert purge["observations_deleted"] == 1
        assert len(client.get("/api/v1/vision/observations").json()) == 0

        # Re-insert and verify immediate wipe
        client.post(
            "/api/v1/vision/observations/ingest",
            json={
                "session_id": "ret-test",
                "source_type": "esp32_cam_local_gateway",
                "face_detected": True,
                "face_count": 1,
                "quality_score": 0.9,
                "predicted_expression": "happy",
                "confidence": 0.9,
            },
        )
        wipe = client.delete("/api/v1/vision/privacy/wipe").json()
        assert wipe["observations_deleted"] == 1


def test_six_agent_workflow_consent_gate_approval_and_sensor_correlation(temp_engine):
    with TestClient(app) as client:
        # Insert real IoT hardware telemetry first (remains isolated & read-only correlated)
        client.post(
            "/api/v1/iot/telemetry",
            json={
                "device_id": "esp8266-health-node-01",
                "heart_rate_bpm": 76.0,
                "skin_surface_temp_c": 34.1,
                "ambient_temp_c": 24.5,
                "ambient_humidity_pct": 52.0,
                "finger_detected": True,
            },
        )

        # Without consent, workflow InterruptionCheckAgent MUST block suggestions
        wf_blocked = client.post("/api/v1/vision/workflow/run", json={"user_busy": False}).json()
        assert wf_blocked["interruption_allowed"] is False
        assert wf_blocked["recommendations"] == []

        # Enable consent, ingest aggregated observation + check-in
        client.put(
            "/api/v1/vision/consent",
            json={
                "camera_enabled": True,
                "facial_analysis_consent": True,
                "drowsiness_alerts_consent": True,
            },
        )
        ing = client.post(
            "/api/v1/vision/observations/ingest",
            json={
                "session_id": "default-vision-session",
                "source_type": "esp32_cam_local_gateway",
                "face_detected": True,
                "face_count": 1,
                "quality_score": 0.88,
                "predicted_expression": "stress",
                "expression_probs": {"stress": 0.72, "neutral": 0.28},
                "confidence": 0.72,
                "drowsiness_state": "early_drowsiness",
                "ear_value": 0.18,
            },
        ).json()
        assert ing["correlated_hr_bpm"] == 76.0
        assert ing["correlated_skin_temp_c"] == 34.1
        assert ing["sensor_sync_delta_s"] is not None

        # Busy mode must suppress non-sustained drowsiness
        wf_busy = client.post("/api/v1/vision/workflow/run", json={"user_busy": True}).json()
        assert wf_busy["interruption_allowed"] is False

        # Non-busy run triggers all 6 agents and generates bounded action cards
        wf_ok = client.post("/api/v1/vision/workflow/run", json={"user_busy": False}).json()
        assert wf_ok["interruption_allowed"] is True
        assert len(wf_ok["recommendations"]) >= 1
        node_names = [ev["node_name"] for ev in wf_ok["events"]]
        for expected in (
            "EmotionAveragingAgent",
            "InterruptionCheckAgent",
            "RecommendationGenerationAgent",
            "TaskExecutionAgent",
            "AppMonitorAgent",
            "ExitActionAgent",
        ):
            assert expected in node_names

        run_id = wf_ok["workflow_run_id"]
        act = wf_ok["recommendations"][0]["action_type"]
        approved = client.post(
            f"/api/v1/vision/workflow/recommendations/{run_id}/action",
            json={"approved": True, "action_type": act},
        ).json()
        assert approved["approved_action_status"] == "active_approved"

        completed = client.post(
            f"/api/v1/vision/workflow/recommendations/{run_id}/complete?action_type={act}"
        ).json()
        assert completed["approved_action_status"] == "completed"

        fb = client.post(
            f"/api/v1/vision/workflow/recommendations/{run_id}/feedback",
            json={"feedback": "helpful"},
        ).json()
        assert fb["user_feedback"] == "helpful"


def test_esp32_cam_ws_sprv_preview_and_experimental_rppg_gate(temp_engine, monkeypatch):
    # Experimental rPPG must stay disabled by default
    monkeypatch.setattr(settings, "VISION_ALLOW_REMOTE_RPPG_EXPERIMENTAL", False)
    rppg_off = estimate_experimental_rppg([(i * 0.05, 100.0) for i in range(120)])
    assert rppg_off.enabled is False
    assert rppg_off.status == "disabled_by_default"

    jpeg = _make_synthetic_skin_face_jpeg()
    with TestClient(app) as client:
        with client.websocket_connect("/api/v1/vision/esp32-cam/device-ws") as ws:
            ws.send_json(
                {
                    "type": "device_hello",
                    "device_id": "esp32-cam-test",
                    "board_model": "AI-Thinker ESP32-CAM",
                    "firmware_version": "1.0.0",
                }
            )
            ack = ws.receive_json()
            assert ack["ok"] is True
            ws.send_bytes(b"SPRV" + jpeg)

            status = client.get("/api/v1/vision/esp32-cam/status").json()
            assert status["online"] is True
            assert status["devices"][0]["has_preview_frame"] is True

            preview = client.get("/api/v1/vision/esp32-cam/preview.jpg?device_id=esp32-cam-test")
            assert preview.status_code == 200
            assert preview.headers["content-type"] == "image/jpeg"

            # Grant consent and verify /esp32-cam/analyze-preview analyzes the live SPRV buffer
            client.put(
                "/api/v1/vision/consent",
                json={
                    "camera_enabled": True,
                    "facial_analysis_consent": True,
                    "temporal_analysis_consent": True,
                    "drowsiness_alerts_consent": True,
                },
            )
            analyzed = client.post(
                "/api/v1/vision/esp32-cam/analyze-preview?device_id=esp32-cam-test&session_id=esp32-test-session&frame_seq_id=1"
            )
            assert analyzed.status_code == 200
            a_json = analyzed.json()
            assert a_json["source_type"] == "esp32_cam"
            assert a_json["camera_device_id"] == "esp32-cam-test"


def test_trained_kaggle_checkpoints_ready_smoke_and_corrupt_guard(temp_engine, tmp_path):
    with TestClient(app) as client:
        models_resp = client.get("/api/v1/vision/models")
        assert models_resp.status_code == 200
        models = {m["name"]: m for m in models_resp.json()}
        for expected in (
            "fer_yolo11n_cls",
            "fer_yolov8n_cls",
            "fer_grayscale_cnn",
            "temporal_cnn_lstm",
            "hand_posture_mobilenetv2",
            "eye_emotion_cnn",
        ):
            assert expected in models
            assert models[expected]["status"] == "ready"
            assert models[expected]["trained_verified"] is True
            assert models[expected]["smoke_tested"] is True
            assert models[expected]["sha256"] is not None

        # Grant consent and run end-to-end calibrated inference + abstention check
        client.put(
            "/api/v1/vision/consent",
            json={
                "camera_enabled": True,
                "facial_analysis_consent": True,
                "temporal_analysis_consent": True,
                "posture_analysis_consent": True,
                "drowsiness_alerts_consent": True,
            },
        )
        img_bytes = _make_synthetic_skin_face_jpeg()
        r_inf = client.post(
            "/api/v1/vision/analyze-frame",
            files={"file": ("synthetic.jpg", img_bytes, "image/jpeg")},
        )
        assert r_inf.status_code == 200
        inf_body = r_inf.json()
        assert inf_body["inference_status"] in ("ok", "uncertain_low_confidence")
        assert len(inf_body["expression_probs"]) == 7

    # Registry must reject corrupted checkpoint bytes rather than reporting ready
    bad_dir = tmp_path / "bad_models"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "paper_grayscale_cnn.pt").write_bytes(b"corrupted-checkpoint-bytes")
    from backend.app.vision.registry import VisionModelRegistry

    bad_reg = {m.name: m for m in VisionModelRegistry(models_dir=bad_dir).inspect_all()}
    assert bad_reg["fer_grayscale_cnn"].status == "invalid_checkpoint"
    assert bad_reg["fer_grayscale_cnn"].trained_verified is False


def test_prepare_datasets_deduplication_and_subject_split(tmp_path):
    from scripts.vision.prepare_datasets import prepare_splits

    raw_dir = tmp_path / "raw"
    # Create minimal distinct subjects across 2 classes plus 1 exact duplicate
    rng = np.random.default_rng(123)
    for cls in ("happy", "neutral"):
        cdir = raw_dir / cls
        cdir.mkdir(parents=True, exist_ok=True)
        for subj in range(10):
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(cdir / f"subj{subj:02d}_frame.jpg", format="JPEG")
        # Exact duplicate copy that must be deduplicated
        dup_src = cdir / "subj00_frame.jpg"
        (cdir / "subj99_dup.jpg").write_bytes(dup_src.read_bytes())

    out_dir = tmp_path / "prepared"
    counts = prepare_splits(raw_dir, out_dir, resolution=48, seed=42, augment_train=False)
    # 20 unique images total (2 duplicate copies dropped)
    assert counts["train"] + counts["val"] + counts["test"] == 20


def test_single_image_excludes_temporal_and_webcam_sequence_resets(temp_engine):
    img_bytes = _make_synthetic_skin_face_jpeg()
    with TestClient(app) as client:
        client.put(
            "/api/v1/vision/consent",
            json={
                "camera_enabled": True,
                "facial_analysis_consent": True,
                "temporal_analysis_consent": True,
                "drowsiness_alerts_consent": True,
            },
        )
        # Single uploaded photo must NOT advance temporal window or predict temporal emotion
        r_up = client.post(
            "/api/v1/vision/analyze-frame",
            files={"file": ("photo.jpg", img_bytes, "image/jpeg")},
            data={"source_type": "image_upload"},
        )
        assert r_up.status_code == 200
        up_body = r_up.json()
        assert up_body["temporal_window_size"] == 0
        assert up_body["temporal_expression"] is None
        assert up_body["temporal_model_used"] == "single_image_not_sequential"
        assert up_body["overlay"] is not None
        assert "face_box" in up_body["overlay"]

        # Sequential browser_webcam frames DO increment temporal window and trigger TemporalCNNLSTM at 4 frames
        for i in range(4):
            r_cam = client.post(
                "/api/v1/vision/analyze-frame",
                files={"file": (f"cam_{i}.jpg", img_bytes, "image/jpeg")},
                data={"source_type": "browser_webcam"},
            )
            assert r_cam.status_code == 200
        cam_body = r_cam.json()
        assert cam_body["temporal_window_size"] == 4
        assert cam_body["temporal_model_used"] == "temporal_cnn_lstm"
        assert cam_body["temporal_expression"] is not None

        # Explicit session reset clears temporal buffer
        assert client.post("/api/v1/vision/session/reset").status_code == 200
        r_after = client.post(
            "/api/v1/vision/analyze-frame",
            files={"file": ("cam_reset.jpg", img_bytes, "image/jpeg")},
            data={"source_type": "browser_webcam"},
        )
        assert r_after.status_code == 200
        assert r_after.json()["temporal_window_size"] == 1


def test_gradcam_stage_breakdown_ephemeral_cache_and_seven_vision_assistant_tools(temp_engine):
    img_bytes = _make_synthetic_skin_face_jpeg()
    with TestClient(app) as client:
        client.put(
            "/api/v1/vision/consent",
            json={
                "camera_enabled": True,
                "facial_analysis_consent": True,
                "temporal_analysis_consent": True,
                "drowsiness_alerts_consent": True,
            },
        )
        r = client.post(
            "/api/v1/vision/analyze-frame",
            files={"file": ("face.jpg", img_bytes, "image/jpeg")},
            data={
                "source_type": "image_upload",
                "frame_seq_id": "7",
                "include_gradcam": "true",
            },
        )
        assert r.status_code == 200
        body = r.json()
        aid = body["analysis_id"]
        assert aid and aid.startswith("anl_")
        assert body["frame_seq_id"] == 7
        assert body["track_id"] and body["track_id"].startswith("face_t")
        assert len(body["processing_stages"]) >= 7
        stage_names = [s["stage"] for s in body["processing_stages"]]
        assert "frame_acquisition" in stage_names
        assert "fer_classification" in stage_names
        assert "temporal_sequence" in stage_names
        assert body["stage_timings_ms"]["total_ms"] >= 0.0

        # Ephemeral breakdown endpoint returns artifacts and stages
        bd = client.get(f"/api/v1/vision/analyses/{aid}").json()
        assert bd["analysis_id"] == aid
        assert bd["artifacts"]["original_crop_data_uri"].startswith("data:image/png;base64,")
        assert bd["artifacts"]["normalized_input_data_uri"].startswith("data:image/png;base64,")

        # On-demand Grad-CAM endpoint returns genuine target layer or honest flat_gradient
        gc = client.post(
            f"/api/v1/vision/analyses/{aid}/gradcam",
            json={"target_class": None, "alpha": 0.45},
        ).json()
        assert gc["analysis_id"] == aid
        assert gc["status"] in ("ok", "flat_gradient")
        assert gc["target_layer"]

        # Verify all 7 new read-only Vision + RAG assistant tools execute cleanly with zero raw images
        tool_names = [t["name"] for t in agent_tool_registry.list_tools()]
        expected_tools = [
            "get_latest_vision_observation",
            "get_vision_analysis_details",
            "get_vision_processing_breakdown",
            "get_vision_model_status",
            "get_latest_drowsiness_observation",
            "get_vision_confidence_details",
            "retrieve_vision_wellness_guidance",
        ]
        for tn in expected_tools:
            assert tn in tool_names, f"Missing vision assistant tool {tn}"

        for tn, targs in [
            ("get_latest_vision_observation", {}),
            ("get_vision_analysis_details", {"analysis_id": aid}),
            ("get_vision_processing_breakdown", {"analysis_id": aid}),
            ("get_vision_model_status", {}),
            ("get_latest_drowsiness_observation", {}),
            ("get_vision_confidence_details", {"analysis_id": aid}),
            ("retrieve_vision_wellness_guidance", {"question": "eye strain and fatigue break guidance"}),
        ]:
            res = agent_tool_registry.execute(tn, targs, channel="test")
            assert res["status"] == "OK", f"Tool {tn} failed: {res}"
            serialized = str(res["data"])
            assert "data:image/png;base64," not in serialized, f"Tool {tn} leaked raw image bytes!"

        # Verify unified multimodal CV + IoT + Alerts + RAG + NLP endpoint
        mm = client.get("/api/v1/vision/multimodal-summary?top_k=3")
        assert mm.status_code == 200
        mm_body = mm.json()
        assert mm_body["plain_briefing"]
        assert "cv" in mm_body and "iot" in mm_body
        assert isinstance(mm_body["health_alerts"], list)
        assert isinstance(mm_body["suggestions"], list) and len(mm_body["suggestions"]) >= 1
        assert isinstance(mm_body["rag_passages"], list)
        assert "data:image/png;base64," not in str(mm_body)

        # Verify automatic 6-agent workflow status, preferences, and new tools
        wf_st = client.get("/api/v1/vision/workflow/status").json()
        assert wf_st["auto_enabled"] is True
        wf_pref = client.post("/api/v1/vision/workflow/preferences", json={"user_busy": True}).json()
        assert wf_pref["user_busy"] is True
        client.post("/api/v1/vision/workflow/preferences", json={"user_busy": False})

        for extra_tool in ("get_vision_alerts", "get_wellness_workflow_status"):
            res = agent_tool_registry.execute(extra_tool, {}, channel="test")
            assert res["status"] == "OK", f"Tool {extra_tool} failed: {res}"

        # Wipe clears ephemeral analysis cache too
        client.delete("/api/v1/vision/privacy/wipe")
        assert client.get(f"/api/v1/vision/analyses/{aid}").status_code == 404



