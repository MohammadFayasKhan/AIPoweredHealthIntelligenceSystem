"""
Isolated Computer Vision & Multi-Agent Wellness Monitoring subsystem.

Implements facial expression cues, Eye Aspect Ratio (EAR) drowsiness tracking,
temporal sequence modeling, ESP32-CAM gateway capture, consent/24h privacy
controls, and a 6-agent wellness recommendation workflow grounded in:
"Integrating Facial Emotion Recognition and Wellness Monitoring to Enhance
Human Computer Interaction in Workflows" (IEEE ICIIS, DOI: 10.1109/ICIIS69028.2026.11450734).
"""

from __future__ import annotations

FER_NON_DIAGNOSTIC_DISCLAIMER = (
    "Vision outputs estimate visible facial expression, eye-closure, and posture cues only. "
    "They cannot diagnose depression, clinical stress, fatigue disorders, or any medical condition."
)

__all__ = ["FER_NON_DIAGNOSTIC_DISCLAIMER"]
