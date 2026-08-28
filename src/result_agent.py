"""
Result Agent
============
Consumes the structured JSON report produced by the existing Audio Agent and
creates a second-stage, explainable exam-integrity assessment.

The Result Agent does NOT declare that a student cheated. It identifies audio
patterns that should be reviewed by an authorized human examiner.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple


# -----------------------------------------------------------------------------
# Event weights
# -----------------------------------------------------------------------------
# These are deliberately conservative. Environmental noise should not drive a
# suspicious result. Speech and multiple voices are treated as evidence that
# may require review, not as proof of misconduct.
EVENT_WEIGHTS = {
    "SILENCE": 0,
    "ENVIRONMENTAL_NOISE": 0,
    "VEHICLE_NOISE": 1,
    "KEYBOARD": 8,
    "HUMAN_SPEECH": 22,
    "MULTIPLE_VOICES": 45,
    "OTHER": 2,
}

FAIR_MAX = 24
REVIEW_MAX = 59


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def get_event(row: Dict[str, Any]) -> str:
    return str(
        row.get("assigned_label")
        or row.get("final_event")
        or row.get("detected_event")
        or "OTHER"
    ).upper().strip()


def get_confidence(row: Dict[str, Any]) -> float:
    return clamp(
        safe_float(row.get("confidence_score")),
        0.0,
        1.0,
    )


def get_duration(row: Dict[str, Any]) -> float:
    start = safe_float(row.get("start_timestamp"))
    end = safe_float(row.get("end_timestamp"))
    return max(0.0, end - start)


# -----------------------------------------------------------------------------
# Extract Audio Agent results
# -----------------------------------------------------------------------------
def extract_results(audio_report: Any) -> List[Dict[str, Any]]:
    if isinstance(audio_report, list):
        return [x for x in audio_report if isinstance(x, dict)]

    if not isinstance(audio_report, dict):
        raise TypeError(
            "Audio Agent output must be a dictionary or a list of result dictionaries."
        )

    results = audio_report.get("results")
    if results is None and isinstance(audio_report.get("report"), dict):
        results = audio_report["report"].get("results")

    if not isinstance(results, list):
        raise ValueError(
            "Audio Agent report does not contain a 'results' list."
        )

    return [x for x in results if isinstance(x, dict)]


# -----------------------------------------------------------------------------
# Evidence scoring
# -----------------------------------------------------------------------------
def score_result(row: Dict[str, Any]) -> float:
    event = get_event(row)
    confidence = get_confidence(row)
    weight = EVENT_WEIGHTS.get(event, EVENT_WEIGHTS["OTHER"])

    score = weight * confidence

    # Existing Audio Agent review flags are useful evidence, but do not turn a
    # normal event into a high-risk event by themselves.
    if row.get("review_required") or row.get("processing_status") == "REVIEW_REQUIRED":
        if event in {"HUMAN_SPEECH", "MULTIPLE_VOICES", "KEYBOARD"}:
            score += 3

    return clamp(score)


def build_evidence(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    evidence = []

    for row in results:
        event = get_event(row)
        confidence = get_confidence(row)
        contribution = score_result(row)

        if contribution <= 0:
            continue

        if event == "MULTIPLE_VOICES":
            reason = (
                "Multiple voices were detected. This is a strong signal for human review, "
                "but the audio alone cannot establish who was speaking or why."
            )
        elif event == "HUMAN_SPEECH":
            reason = (
                "Human speech was detected. Depending on the examination rules, this may "
                "be normal or may require review."
            )
        elif event == "KEYBOARD":
            reason = (
                "Keyboard or click-like activity was detected. This can be normal computer "
                "interaction, so it receives a low risk weight."
            )
        elif event == "VEHICLE_NOISE":
            reason = (
                "Vehicle-like environmental noise was detected. This is not direct evidence "
                "of suspicious exam activity."
            )
        else:
            reason = f"Audio event '{event}' was detected."

        evidence.append(
            {
                "chunk_id": row.get("chunk_id"),
                "chunk_index": row.get("chunk_index"),
                "start_timestamp": safe_float(row.get("start_timestamp")),
                "end_timestamp": safe_float(row.get("end_timestamp")),
                "event": event,
                "audio_confidence": round(confidence, 3),
                "contribution": round(contribution, 2),
                "reason": reason,
                "audio_agent_review_required": bool(row.get("review_required")),
            }
        )

    return evidence


# -----------------------------------------------------------------------------
# Merge overlapping chunks
# -----------------------------------------------------------------------------
def merge_ranges(evidence: List[Dict[str, Any]]) -> List[Tuple[float, float]]:
    ranges = sorted(
        (
            safe_float(item.get("start_timestamp")),
            safe_float(item.get("end_timestamp")),
        )
        for item in evidence
        if safe_float(item.get("end_timestamp"))
        > safe_float(item.get("start_timestamp"))
    )

    if not ranges:
        return []

    merged = [[ranges[0][0], ranges[0][1]]]

    for start, end in ranges[1:]:
        if start <= merged[-1][1] + 0.25:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    return [(start, end) for start, end in merged]


# -----------------------------------------------------------------------------
# Risk calculation
# -----------------------------------------------------------------------------
def calculate_risk(
    results: List[Dict[str, Any]],
    evidence: List[Dict[str, Any]],
    merged_ranges: List[Tuple[float, float]],
) -> float:
    if not results:
        return 0.0

    total_duration = sum(get_duration(row) for row in results)
    total_duration = max(total_duration, 1.0)

    weighted_evidence = sum(
        safe_float(item.get("contribution")) for item in evidence
    )

    # Aggregate chunk evidence conservatively. We do not divide by the
    # recording length because a single five-second speech segment in a
    # short recording should not automatically become a high-risk result.
    risk = weighted_evidence * 0.60

    multi_voice_count = sum(
        1 for item in evidence if item["event"] == "MULTIPLE_VOICES"
    )
    speech_count = sum(
        1 for item in evidence if item["event"] == "HUMAN_SPEECH"
    )
    keyboard_count = sum(
        1 for item in evidence if item["event"] == "KEYBOARD"
    )

    # Repeated multiple-voice detections are a stronger pattern than one
    # isolated detection.
    if multi_voice_count >= 3:
        risk += 25
    elif multi_voice_count == 2:
        risk += 14
    elif multi_voice_count == 1:
        risk += 6

    # Repeated speech can justify review, but is not treated as automatic proof.
    if speech_count >= 5:
        risk += 10
    elif speech_count >= 3:
        risk += 6
    elif speech_count >= 1:
        risk += 2

    # Keyboard alone should remain low risk.
    if keyboard_count >= 4 and not speech_count and not multi_voice_count:
        risk *= 0.65

    suspicious_seconds = sum(end - start for start, end in merged_ranges)
    if suspicious_seconds >= 30:
        risk += 10
    elif suspicious_seconds >= 15:
        risk += 5

    return round(clamp(risk), 1)


# -----------------------------------------------------------------------------
# Result confidence
# -----------------------------------------------------------------------------
def calculate_confidence(
    results: List[Dict[str, Any]],
    evidence: List[Dict[str, Any]],
    risk: float,
) -> float:
    if not results:
        return 0.0

    average_audio_confidence = sum(
        get_confidence(row) for row in results
    ) / len(results)

    meaningful = [
        item for item in evidence
        if item["event"] in {"HUMAN_SPEECH", "MULTIPLE_VOICES", "KEYBOARD"}
    ]

    if not meaningful:
        # Environmental/silence-only recordings are easy to classify as low
        # risk, but the confidence still cannot be treated as certainty.
        return round(clamp(0.65 + 0.25 * average_audio_confidence, 0, 1), 3)

    evidence_density = min(
        1.0,
        len(meaningful) / max(1.0, len(results) * 0.35),
    )

    confidence = (
        0.50 * average_audio_confidence
        + 0.25 * evidence_density
        + 0.25 * min(1.0, risk / 60.0)
    )

    return round(clamp(confidence, 0, 1), 3)


# -----------------------------------------------------------------------------
# Final status
# -----------------------------------------------------------------------------
def determine_status(
    risk: float,
    evidence: List[Dict[str, Any]],
) -> str:
    meaningful = [
        item for item in evidence
        if item["event"] in {"HUMAN_SPEECH", "MULTIPLE_VOICES", "KEYBOARD"}
    ]

    if not meaningful or risk <= FAIR_MAX:
        return "FAIR"

    if risk <= REVIEW_MAX:
        return "REVIEW"

    return "SUSPICIOUS_REVIEW"


# -----------------------------------------------------------------------------
# Human-readable summary
# -----------------------------------------------------------------------------
def build_summary(
    status: str,
    risk: float,
    evidence: List[Dict[str, Any]],
) -> str:
    counts = Counter(item["event"] for item in evidence)

    if status == "FAIR":
        return (
            "No strong suspicious audio pattern was detected in the Audio Agent output. "
            "The available audio evidence is consistent with a fair exam, subject to "
            "the limitations of audio-only monitoring."
        )

    if status == "REVIEW":
        return (
            f"Potentially relevant audio activity was detected ({dict(counts)}), producing "
            f"a risk score of {risk:.1f}/100. The case should be reviewed by an authorized "
            "examiner together with the original audio and exam rules."
        )

    return (
        f"Repeated or stronger potentially suspicious audio patterns were detected "
        f"({dict(counts)}), producing a risk score of {risk:.1f}/100. This case should "
        "receive priority human review. The result is a review flag, not proof of misconduct."
    )


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------
def run_result_agent(audio_report: Dict[str, Any]) -> Dict[str, Any]:
    results = extract_results(audio_report)

    if not results:
        return {
            "agent": "Result Agent",
            "version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "student_id": audio_report.get("student_id") if isinstance(audio_report, dict) else None,
            "audio_file_id": audio_report.get("audio_file_id") if isinstance(audio_report, dict) else None,
            "status": "INSUFFICIENT_DATA",
            "risk_score": 0.0,
            "confidence": 0.0,
            "summary": "The Audio Agent returned no usable chunk results.",
            "statistics": {},
            "evidence": [],
            "suspicious_time_ranges": [],
            "limitations": [
                "No usable Audio Agent chunk results were available.",
                "No exam-integrity conclusion can be drawn from missing audio evidence.",
            ],
        }

    evidence = build_evidence(results)
    merged_ranges = merge_ranges(evidence)
    risk = calculate_risk(results, evidence, merged_ranges)
    confidence = calculate_confidence(results, evidence, risk)
    status = determine_status(risk, evidence)

    event_counts = Counter(get_event(row) for row in results)
    evidence_counts = Counter(item["event"] for item in evidence)

    total_duration = sum(get_duration(row) for row in results)
    suspicious_duration = sum(end - start for start, end in merged_ranges)

    report = {
        "agent": "Result Agent",
        "version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "student_id": audio_report.get("student_id"),
        "audio_file_id": audio_report.get("audio_file_id"),
        "source_file": audio_report.get("source_file"),
        "status": status,
        "risk_score": risk,
        "confidence": confidence,
        "summary": build_summary(status, risk, evidence),
        "statistics": {
            "chunks_analyzed": len(results),
            "total_audio_seconds": round(total_duration, 2),
            "suspicious_audio_seconds": round(suspicious_duration, 2),
            "suspicious_chunk_count": len(evidence),
            "event_counts": dict(event_counts),
            "evidence_event_counts": dict(evidence_counts),
            "audio_agent_review_count": sum(
                bool(row.get("review_required")) for row in results
            ),
        },
        "evidence": evidence,
        "suspicious_time_ranges": [
            {"start": round(start, 2), "end": round(end, 2)}
            for start, end in merged_ranges
        ],
        "decision_policy": {
            "0-24": "FAIR",
            "25-59": "REVIEW",
            "60-100": "SUSPICIOUS_REVIEW",
        },
        "limitations": [
            "Audio-only evidence cannot prove that a student cheated.",
            "Human speech may be legitimate depending on the examination rules.",
            "Keyboard sounds may be normal computer interaction.",
            "Environmental noise should not be interpreted as direct misconduct evidence.",
            "The final academic-integrity decision should be made by an authorized human reviewer.",
        ],
    }

    return report


# -----------------------------------------------------------------------------
# Save Result Agent report
# -----------------------------------------------------------------------------
def save_result_report(
    report: Dict[str, Any],
    project_root: str | Path = ".",
    audio_file_id: str | None = None,
) -> Path:
    root = Path(project_root)
    output_dir = root / "data" / "result_reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    file_id = audio_file_id or report.get("audio_file_id") or "latest"
    path = output_dir / f"{file_id}_result_report.json"
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path
