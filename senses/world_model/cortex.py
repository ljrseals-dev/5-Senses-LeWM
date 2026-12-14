"""Serialize LeWM latent observations into the Project Cortex event v1 envelope.

This adapter is deliberately independent of the 5-Senses package: it emits a
JSON-compatible mapping that the core SensoryEvent.from_dict() validates.
It does not capture frames, open payload references, or infer semantic facts.
"""
from __future__ import annotations

from datetime import datetime
import math
import re
from typing import Iterable

SCHEMA_VERSION = "cortex.sensory-event/v1"
PRODUCER = "5-senses-lewm/0.1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite number")
    return result


def world_model_output_to_event(
    latent: Iterable[float],
    *,
    event_id: str,
    observed_at: str,
    source: str,
    content_sha256: str | None = None,
    payload_ref: str | None = None,
    prediction_error: float | None = None,
    surprise_z: float | None = None,
) -> dict[str, object]:
    """Create one UNKNOWN vision event from one already-computed latent vector.

    The timestamp and source are caller-supplied so this function does not read a
    clock, camera, file, or device. A caller may supply the digest of the original
    frame; the adapter never opens or hashes the frame itself.
    """
    for value, field in ((event_id, "event_id"), (source, "source")):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")

    if not isinstance(observed_at, str) or not observed_at.strip():
        raise ValueError("observed_at must be a timezone-aware ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("observed_at must be a timezone-aware ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("observed_at must be a timezone-aware ISO-8601 timestamp")

    if content_sha256 is not None and not _SHA256_RE.fullmatch(content_sha256):
        raise ValueError("content_sha256 must be a lowercase SHA-256 digest")
    if payload_ref is not None:
        if not isinstance(payload_ref, str) or not payload_ref.strip():
            raise ValueError("payload_ref must be a non-empty local relative reference")
        if payload_ref.startswith(("/", "\\\\")) or "://" in payload_ref:
            raise ValueError("payload_ref must be a local relative reference")

    values = [_finite_number(item, "latent values") for item in latent]
    if not values:
        raise ValueError("latent vector must not be empty")

    features: dict[str, object] = {
        "representation": "lewm_latent",
        "latent_dim": len(values),
        "latent": values,
    }
    if prediction_error is not None:
        error = _finite_number(prediction_error, "prediction_error")
        if error < 0:
            raise ValueError("prediction_error must be non-negative")
        features["prediction_error"] = error
    if surprise_z is not None:
        features["surprise_z"] = _finite_number(surprise_z, "surprise_z")

    return {
        "schema_version": SCHEMA_VERSION,
        "event_id": event_id,
        "modality": "vision",
        "observed_at": observed_at,
        "source": source,
        "producer": PRODUCER,
        "truth_status": "UNKNOWN",
        "confidence": None,
        "content_sha256": content_sha256,
        "payload_ref": payload_ref,
        "features": features,
    }
