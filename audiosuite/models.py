"""Registry of commercial-safe models and explicitly excluded non-commercial models."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    pipeline: str
    source: str
    license: str
    weights_license: str
    hardware_note: str


COMMERCIAL_SAFE_MODELS = {
    "kokoro": ModelSpec(
        name="hexgrad/Kokoro-82M (v1.0 int8 ONNX)",
        pipeline="tts",
        source="https://huggingface.co/hexgrad/Kokoro-82M",
        license="Apache-2.0",
        weights_license="Apache-2.0",
        hardware_note="CPU-friendly (~88 MB int8 ONNX + ~27 MB voices; 0 VRAM required).",
    ),
    "modal-music": ModelSpec(
        name="audiosuite-modal-music-v1",
        pipeline="music",
        source="https://github.com/fesrproai/local-audio-suite",
        license="MIT",
        weights_license="MIT (procedural DSP, zero external weights)",
        hardware_note="CPU-only, 0 VRAM, deterministic equal-power bar-aligned loops.",
    ),
    "foley-sfx": ModelSpec(
        name="audiosuite-foley-sfx-v1",
        pipeline="sfx",
        source="https://github.com/fesrproai/local-audio-suite",
        license="MIT",
        weights_license="MIT (procedural physical/modal/FM DSP, zero external weights)",
        hardware_note="CPU-only, 0 VRAM, deterministic short foley synthesis.",
    ),
    "acestep": ModelSpec(
        name="ACE-Step/ACE-Step-v1-3.5B (optional local adapter)",
        pipeline="music",
        source="https://huggingface.co/ACE-Step/ACE-Step-v1-3.5B",
        license="Apache-2.0",
        weights_license="Apache-2.0",
        hardware_note="Optional heavy neural music model; requires user-supplied local weights.",
    ),
    "bark-small": ModelSpec(
        name="suno/bark-small (optional local adapter)",
        pipeline="sfx",
        source="https://huggingface.co/suno/bark-small",
        license="MIT",
        weights_license="MIT",
        hardware_note="Optional local audio/SFX model (~2 GB VRAM or CPU with slow runtime).",
    ),
    "mock": ModelSpec(
        name="audiosuite-mock-offline-v1",
        pipeline="all",
        source="https://github.com/fesrproai/local-audio-suite",
        license="MIT",
        weights_license="MIT (deterministic synthetic CI test signal)",
        hardware_note="CPU-only, zero downloads, for offline CI verification.",
    ),
}

EXCLUDED_NON_COMMERCIAL_MODELS = [
    ("facebook/musicgen-* & audiogen-*", "CC-BY-NC-4.0 weights", "Non-commercial weights prohibited."),
    ("stabilityai/stable-audio-open-1.0", "Stability AI Community License", "Restricted commercial terms / gated."),
    ("declare-lab/tango", "CC-BY-NC-SA-4.0 weights", "Non-commercial weights prohibited."),
    ("coqui/XTTS-v2", "Coqui Public Model License (CPML)", "Non-commercial restriction."),
    ("riffusion/riffusion-model-v1", "CreativeML Open RAIL-M", "Not permissive Apache-2.0/MIT."),
]

ALLOWED_PRESET_VOICES = ("af_heart", "af_bella", "am_adam", "am_michael", "bf_emma", "bm_george")
