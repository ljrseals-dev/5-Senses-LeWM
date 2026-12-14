# Project Cortex Eyes adapter

The optional LeWM Eyes repository now provides
`senses.world_model.cortex.world_model_output_to_event()`. It serializes one
already-computed latent vector into the `cortex.sensory-event/v1` envelope.

## Example

```python
from senses.world_model.cortex import world_model_output_to_event

latent = eye.encode(frame)[0].detach().cpu().tolist()
event = world_model_output_to_event(
    latent,
    event_id="frame-00042",
    observed_at="2026-12-14T12:00:00Z",
    source="local-camera:front",
    content_sha256=frame_sha256,  # only if the caller already computed it
)
```

Pass the resulting mapping to
`body_of_secrets.sensory.events.SensoryEvent.from_dict(event)` in the
5-Senses core repository. The core performs canonical schema validation.

## Boundaries

- The adapter accepts a latent vector; it does not capture or decode images.
- Timestamp, source, event ID, and optional digest are supplied by the caller.
- It does not read or hash a payload reference.
- LeWM embeddings, prediction error, and surprise are model-derived observations,
  therefore truth status is fixed to `UNKNOWN` and confidence is unset.
- This is not an official LeWorldModel backend integration and does not claim
  real-world scene understanding or camera support.
