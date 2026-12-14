"""Tests for the dependency-free Project Cortex Eyes event adapter."""
from __future__ import annotations

import math

import pytest

from senses.world_model.cortex import world_model_output_to_event


def make_event(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "event_id": "eyes-0001",
        "observed_at": "2026-12-14T12:00:00Z",
        "source": "dataset:ballworld/frame-12",
    }
    values.update(overrides)
    return world_model_output_to_event([0.1, -0.2, 0.3], **values)  # type: ignore[arg-type]


def test_emits_canonical_unknown_vision_event() -> None:
    event = make_event(content_sha256="a" * 64, prediction_error=0.02, surprise_z=1.5)

    assert event["schema_version"] == "cortex.sensory-event/v1"
    assert event["modality"] == "vision"
    assert event["producer"] == "5-senses-lewm/0.1"
    assert event["truth_status"] == "UNKNOWN"
    assert event["confidence"] is None
    assert event["content_sha256"] == "a" * 64
    features = event["features"]
    assert isinstance(features, dict)
    assert features["representation"] == "lewm_latent"
    assert features["latent_dim"] == 3
    assert features["latent"] == [0.1, -0.2, 0.3]
    assert features["prediction_error"] == 0.02
    assert features["surprise_z"] == 1.5


@pytest.mark.parametrize(
    "overrides",
    [
        {"event_id": ""},
        {"source": ""},
        {"observed_at": "2026-12-14T12:00:00"},
        {"observed_at": "not-a-time"},
        {"content_sha256": "bad"},
        {"payload_ref": "https://example.invalid/frame.png"},
        {"payload_ref": "/absolute/frame.png"},
    ],
)
def test_rejects_invalid_event_metadata(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        make_event(**overrides)


def test_rejects_empty_or_non_finite_latent_vector() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        world_model_output_to_event(
            [], event_id="e", observed_at="2026-12-14T12:00:00Z", source="test"
        )
    with pytest.raises(ValueError, match="finite"):
        world_model_output_to_event(
            [math.nan], event_id="e", observed_at="2026-12-14T12:00:00Z", source="test"
        )


def test_rejects_negative_prediction_error() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        make_event(prediction_error=-0.1)


def test_adapter_does_not_claim_semantic_confidence() -> None:
    event = make_event()

    assert event["truth_status"] == "UNKNOWN"
    assert event["confidence"] is None
