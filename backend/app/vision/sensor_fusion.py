"""
Read-only physiological vital-sign correlation for the Health Vision subsystem.

Correlates recent HW-227 pulse, GY-906 skin surface IR temperature, and DHT11
ambient context strictly within a bounded timestamp tolerance (default 120s).
Preserves separate provenance and NEVER fuses vitals + FER into an arbitrary
unified stress score or diagnostic claim.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.app.db.repositories import AlertRepository, TelemetryRepository
from backend.app.vision.schemas import FER_DISCLAIMER, SensorCorrelationSnapshot

_telemetry_repo = TelemetryRepository()
_alert_repo = AlertRepository()


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def correlate_with_latest_vitals(
    observed_at_iso: str, max_sync_delta_s: float = 120.0
) -> SensorCorrelationSnapshot:
    latest = _telemetry_repo.get_latest_observation()
    if not latest:
        return SensorCorrelationSnapshot(sync_status="no_hardware_telemetry")

    obs_dt = _parse_iso(observed_at_iso) or datetime.now(timezone.utc)
    vit_dt = _parse_iso(latest.get("observed_at"))
    if vit_dt is None:
        return SensorCorrelationSnapshot(sync_status="invalid_telemetry_timestamp")

    delta = round(abs((obs_dt - vit_dt).total_seconds()), 2)
    if delta > max_sync_delta_s:
        return SensorCorrelationSnapshot(
            sensor_sync_delta_s=delta,
            sensor_observed_at=latest.get("observed_at"),
            sync_status=f"stale_beyond_{int(max_sync_delta_s)}s",
        )

    hr = latest.get("filtered_hr_bpm") if latest.get("filtered_hr_bpm") is not None else latest.get("heart_rate_bpm")
    skin = (
        latest.get("filtered_skin_temp_c")
        if latest.get("filtered_skin_temp_c") is not None
        else latest.get("skin_surface_temp_c")
    )
    return SensorCorrelationSnapshot(
        correlated_hr_bpm=hr,
        correlated_skin_temp_c=skin,
        correlated_ambient_temp_c=latest.get("ambient_temp_c"),
        correlated_ambient_humidity_pct=latest.get("ambient_humidity_pct"),
        sensor_sync_delta_s=delta,
        sensor_observed_at=latest.get("observed_at"),
        sync_status="synchronized",
    )


def build_multimodal_summary(
    session_id: str = "default-vision-session",
    top_k: int = 3,
) -> Dict[str, Any]:
    """
    Produces a unified, plain-English, strictly read-only multimodal summary
    connecting Computer Vision (FER + EAR + Temporal + Grad-CAM metadata),
    IoT Vitals (HW-227 + GY-906 + DHT11), Active Health Alerts, Clinical NER,
    and Hybrid BM25+FAISS RAG citations. Never fuses incompatible ontologies
    into a fabricated stress/wellness score and never touches raw image bytes.
    """
    from backend.app.nlp.clinical_ner import extract_clinical_entities
    from backend.app.rag.retriever import hybrid_retriever
    from backend.app.services.iot_ingestion import compute_freshness
    from backend.app.vision.explainability import vision_analysis_cache
    from backend.app.vision.repository import vision_repository

    consent = vision_repository.get_consent()
    ephemeral = vision_analysis_cache.get_latest(session_id=session_id)
    latest_obs = vision_repository.get_latest_observation()
    latest_iot = _telemetry_repo.get_latest_observation()
    active_alerts_raw = _alert_repo.list_alerts(unacknowledged_only=True, limit=8)

    health_alerts = [
        {
            "id": a["id"],
            "severity": a["severity"],
            "category": a.get("alert_category", "HEALTH"),
            "metric_name": a.get("metric_name"),
            "title": a["title"],
            "message": a.get("message", ""),
            "created_at": a.get("created_at"),
        }
        for a in active_alerts_raw
        if str(a.get("alert_category", "")).upper() != "DEVICE_WARNING"
    ]

    # 1. Computer Vision Modality Summary
    obs_dict: Optional[Dict[str, Any]] = None
    if ephemeral is not None:
        obs_dict = dict(ephemeral.observation_summary)
    elif latest_obs is not None:
        obs_dict = latest_obs.model_dump()

    cv_state: Dict[str, Any] = {
        "consent_active": bool(consent.camera_enabled and consent.facial_analysis_consent and not consent.paused),
        "available": obs_dict is not None,
        "analysis_id": ephemeral.analysis_id if ephemeral is not None else None,
        "predicted_expression": obs_dict.get("predicted_expression") if obs_dict else None,
        "confidence": obs_dict.get("confidence") if obs_dict else None,
        "abstention_threshold": (
            ephemeral.fer_abstention_threshold
            if ephemeral is not None
            else (obs_dict.get("abstention_threshold") if obs_dict else 0.40)
        ),
        "ear_value": obs_dict.get("ear_value") if obs_dict else None,
        "drowsiness_state": obs_dict.get("drowsiness_state", "unavailable") if obs_dict else "unavailable",
        "temporal_window_size": obs_dict.get("temporal_window_size", 0) if obs_dict else 0,
        "temporal_expression": obs_dict.get("temporal_expression") if obs_dict else None,
        "track_id": obs_dict.get("track_id") if obs_dict else None,
        "observed_at": obs_dict.get("observed_at") if obs_dict else None,
    }

    # 2. IoT Physiological Modality Summary
    iot_state: Dict[str, Any] = {"available": False, "freshness": "EMPTY", "age_seconds": None}
    if latest_iot:
        freshness, age_s = compute_freshness(
            latest_iot.get("observed_at"),
            source_mode=latest_iot.get("source_mode", "LIVE_DEVICE"),
        )
        hr = latest_iot.get("filtered_hr_bpm") if latest_iot.get("filtered_hr_bpm") is not None else latest_iot.get("heart_rate_bpm")
        skin = latest_iot.get("filtered_skin_temp_c") if latest_iot.get("filtered_skin_temp_c") is not None else latest_iot.get("skin_surface_temp_c")
        iot_state = {
            "available": True,
            "freshness": freshness,
            "age_seconds": age_s,
            "source_mode": latest_iot.get("source_mode", "LIVE_DEVICE"),
            "observed_at": latest_iot.get("observed_at"),
            "heart_rate_bpm": hr,
            "skin_surface_temp_c": skin,
            "ambient_temp_c": latest_iot.get("ambient_temp_c"),
            "ambient_humidity_pct": latest_iot.get("ambient_humidity_pct"),
        }

    # 3. Vision Cautions + Plain-English Briefing + Actionable Suggestions
    vision_cautions: List[Dict[str, str]] = []
    suggestions: List[Dict[str, str]] = []
    briefing_parts: List[str] = []

    if not cv_state["consent_active"]:
        briefing_parts.append("Camera analysis is currently idle or paused; enable consent and start the webcam to inspect live visual cues.")
    elif not cv_state["available"]:
        briefing_parts.append("Camera consent is active, waiting for the first analyzed face frame.")
    else:
        expr = cv_state["predicted_expression"]
        conf = cv_state["confidence"]
        thr = float(cv_state["abstention_threshold"] or 0.40)
        ear = cv_state["ear_value"]
        drowsy = cv_state["drowsiness_state"]

        if expr == "uncertain":
            pct = f"{conf * 100:.0f}%" if conf is not None else "low"
            briefing_parts.append(
                f"The face classifier is intentionally reporting UNCERTAIN ({pct} calibrated confidence, below the {thr * 100:.0f}% abstention threshold) rather than guessing an expression."
            )
            vision_cautions.append(
                {
                    "severity": "INFO",
                    "title": "Classifier Abstained (Low Confidence)",
                    "why": f"Top calibrated probability ({pct}) is below the {thr * 100:.0f}% safety threshold. Even front lighting and facing the camera straight-on improve clarity.",
                }
            )
            suggestions.append(
                {
                    "category": "Camera Quality",
                    "title": "Improve Front Lighting or Framing",
                    "detail": "Position a light source in front of your face and avoid backlighting so facial landmarks and expression crops have higher contrast.",
                }
            )
        elif expr:
            pct = f"{conf * 100:.0f}%" if conf is not None else "N/A"
            briefing_parts.append(
                f"Estimated visible facial cue is '{expr}' ({pct} calibrated model probability; visual cue only, not a clinical or emotional diagnosis)."
            )

        if ear is not None:
            if drowsy in ("early_drowsiness", "sustained_drowsiness"):
                briefing_parts.append(
                    f"Eye openness is reduced (EAR {ear:.2f} < 0.21), indicating possible prolonged eye closure ({drowsy.replace('_', ' ')})."
                )
                vision_cautions.append(
                    {
                        "severity": "WARNING" if drowsy == "early_drowsiness" else "CRITICAL",
                        "title": "Possible Eye Fatigue / Prolonged Eye Closure",
                        "why": f"Measured Eye Aspect Ratio dropped to {ear:.2f} (threshold 0.21). Sustained low EAR often signals visual fatigue or drowsiness.",
                    }
                )
                suggestions.append(
                    {
                        "category": "Eye & Focus Recovery",
                        "title": "Take a 20-20-20 Eye Break",
                        "detail": "Look 20 feet away for 20 seconds, blink slowly, or step away from the screen for a 3-minute stretch.",
                    }
                )
            else:
                briefing_parts.append(
                    f"Eyes are tracked clearly and open (EAR {ear:.2f} >= 0.21, state: {drowsy})."
                )

    if iot_state["available"]:
        hr = iot_state.get("heart_rate_bpm")
        skin = iot_state.get("skin_surface_temp_c")
        amb_t = iot_state.get("ambient_temp_c")
        amb_h = iot_state.get("ambient_humidity_pct")
        fresh = iot_state.get("freshness")
        briefing_parts.append(
            f"Latest IoT reading ({fresh}): HR {hr if hr is not None else '--'} BPM, "
            f"Skin IR {skin if skin is not None else '--'} C, Room {amb_t if amb_t is not None else '--'} C / {amb_h if amb_h is not None else '--'}% RH."
        )
        if fresh == "STALE":
            vision_cautions.append(
                {
                    "severity": "INFO",
                    "title": "IoT Sensor Sync Stale (>120s)",
                    "why": "Your latest physiological reading is older than the 120-second real-time sync window, so CV and vitals are displayed separately.",
                }
            )
            suggestions.append(
                {
                    "category": "Sensor Sync",
                    "title": "Refresh Hardware or Manual Vitals",
                    "detail": "Place your finger on the HW-227 sensor or log a fresh reading in the Dashboard tab to enable live physiological alignment.",
                }
            )
        if hr is not None and float(hr) >= 100.0:
            suggestions.append(
                {
                    "category": "Physiological Wellness",
                    "title": "Paced Breathing & Seated Rest",
                    "detail": f"Recorded heart rate is {hr} BPM. Sit comfortably, hydrate, and re-measure after 5 minutes of calm breathing; consult a clinician if elevated HR persists at rest.",
                }
            )
        if amb_t is not None and float(amb_t) >= 30.0:
            suggestions.append(
                {
                    "category": "Environment",
                    "title": "Cool & Ventilate Workspace",
                    "detail": f"Ambient room temperature is {amb_t} C. Improve ventilation and drink water to reduce thermal fatigue.",
                }
            )
    else:
        briefing_parts.append("No IoT physiological readings recorded yet.")

    if health_alerts:
        briefing_parts.append(
            f"There {'is' if len(health_alerts) == 1 else 'are'} {len(health_alerts)} active unacknowledged health alert(s): "
            + ", ".join(a["title"] for a in health_alerts[:2])
            + "."
        )

    if not suggestions:
        suggestions.append(
            {
                "category": "Preventive Ergonomics",
                "title": "Regular Micro-Breaks & Hydration",
                "detail": "Follow the 20-20-20 visual rest rule during prolonged screen sessions and verify any health concern with a calibrated clinical device.",
            }
        )

    plain_briefing = " ".join(briefing_parts)

    # 4. Connected Clinical NLP + Hybrid BM25+FAISS RAG Retrieval (zero raw image bytes)
    query_terms: List[str] = []
    if health_alerts:
        query_terms.append(health_alerts[0]["title"])
    if cv_state["drowsiness_state"] in ("early_drowsiness", "sustained_drowsiness"):
        query_terms.append("eye fatigue drowsiness screen break sleep wellness")
    elif cv_state["predicted_expression"] in ("sad", "fear", "angry", "stress"):
        query_terms.append("stress management breathing relaxation heart rate monitoring")
    else:
        query_terms.append("resting heart rate skin surface temperature wellness monitoring guidelines")

    if iot_state.get("heart_rate_bpm") is not None:
        query_terms.append(f"heart rate {iot_state['heart_rate_bpm']} BPM")
    if iot_state.get("skin_surface_temp_c") is not None:
        query_terms.append(f"skin surface temperature {iot_state['skin_surface_temp_c']} C")

    rag_query = " ".join(query_terms)
    nlp_entities = extract_clinical_entities(plain_briefing)
    try:
        rag_raw = hybrid_retriever.retrieve(rag_query, top_k=top_k)
        passages = rag_raw.get("passages", []) if isinstance(rag_raw, dict) else list(rag_raw or [])
    except Exception:
        passages = []
    rag_items: List[Dict[str, Any]] = []
    for idx, p in enumerate(passages, start=1):
        pub = str(p.get("publisher") or "Local Corpus")
        is_clin = any(k in pub.lower() for k in ("who", "mohfw", "aha", "cdc", "nih", "nice"))
        rag_items.append(
            {
                "marker": f"C{idx}",
                "doc_id": p.get("doc_id"),
                "title": p.get("title") or p.get("doc_id") or "Reference Passage",
                "publisher": pub,
                "evidence_category": "Clinical Guideline" if is_clin else "Educational / Research Reference",
                "score": round(float(p.get("rerank_score") or p.get("rrf_score") or 0.0), 3),
                "excerpt": str(p.get("text") or "")[:280].strip(),
            }
        )

    ear_str = f"{cv_state['ear_value']:.2f}" if cv_state["ear_value"] is not None else "N/A"
    suggested_chat_prompt = (
        f"Give me a clear multimodal summary of my current state: camera cue '{cv_state['predicted_expression'] or 'none'}' "
        f"(EAR {ear_str}), "
        f"latest IoT vitals (HR {iot_state.get('heart_rate_bpm') or '--'} BPM, Skin {iot_state.get('skin_surface_temp_c') or '--'} C), "
        f"and any active alerts, grounded in our medical RAG guidelines."
    )

    return {
        "session_id": session_id,
        "plain_briefing": plain_briefing,
        "cv": cv_state,
        "iot": iot_state,
        "health_alerts": health_alerts,
        "vision_cautions": vision_cautions,
        "suggestions": suggestions[:4],
        "nlp": {
            "entities": nlp_entities[:10],
            "entity_count": len(nlp_entities),
            "rag_query": rag_query,
        },
        "rag_passages": rag_items,
        "suggested_chat_prompt": suggested_chat_prompt,
        "disclaimer": FER_DISCLAIMER,
    }
