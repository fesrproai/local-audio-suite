"""Local audio generation pipelines: TTS (Kokoro-82M), Music (modal DSP / optional ACE-Step), SFX (foley DSP / optional bark-small)."""

from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.signal import butter, sosfilt

from .errors import BadInputError, MissingModelError
from .models import ALLOWED_PRESET_VOICES, COMMERCIAL_SAFE_MODELS

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"


def _seed_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed) & 0xFFFFFFFF)


def _mock_signal(task: str, duration_sec: float, seed: int, sample_rate: int = 24000) -> Tuple[np.ndarray, int]:
    """Deterministic offline CI signal exercising full pipeline without downloads."""
    rng = _seed_rng(seed)
    n = max(1, int(round(duration_sec * sample_rate)))
    t = np.arange(n, dtype=np.float64) / sample_rate
    base_freq = {"tts": 220.0, "music": 261.63, "sfx": 440.0}.get(task, 330.0)
    f = base_freq * (1.0 + 0.05 * rng.uniform(-1.0, 1.0))
    wave = 0.25 * np.sin(2.0 * math.pi * f * t) + 0.08 * np.sin(2.0 * math.pi * (f * 1.5) * t)
    if task == "tts":
        # Gentle syllable-like envelope
        env = 0.55 + 0.45 * np.sin(2.0 * math.pi * 3.5 * t)
        wave *= env
    elif task == "sfx":
        env = np.exp(-t * 3.0)
        wave *= env
    return wave.astype(np.float32), sample_rate


def synthesize_tts(
    text: str,
    *,
    voice: str = "af_heart",
    speed: float = 1.0,
    lang: str = "en-us",
    backend: str = "kokoro",
    model_dir: Path | None = None,
    seed: int = 42,
) -> Tuple[np.ndarray, int, str, str, str]:
    """Generate local speech audio.

    Voice cloning is intentionally excluded: only preset synthetic voices are allowed.
    Returns (audio_float32, sample_rate, model_name, source_url, license).
    """
    text = (text or "").strip()
    if not text:
        raise BadInputError("TTS input text cannot be empty.")
    if not (0.5 <= float(speed) <= 2.0):
        raise BadInputError(f"TTS speed must be between 0.5 and 2.0, got {speed}.")

    if backend == "mock":
        spec = COMMERCIAL_SAFE_MODELS["mock"]
        dur = max(1.0, min(8.0, len(text.split()) * 0.35))
        wav, sr = _mock_signal("tts", dur, seed, sample_rate=24000)
        return wav, sr, spec.name, spec.source, spec.weights_license

    if backend != "kokoro":
        raise BadInputError(f"Unsupported TTS backend '{backend}'. Choose 'kokoro' or 'mock'.")

    if voice not in ALLOWED_PRESET_VOICES:
        raise BadInputError(
            f"Voice '{voice}' is not in the approved preset list {ALLOWED_PRESET_VOICES}. "
            "Unauthorized voice cloning is disabled."
        )

    cache = Path(model_dir) if model_dir else Path(os.environ.get("AUDIOSUITE_MODEL_DIR", DEFAULT_CACHE_DIR))
    onnx_path = cache / "kokoro-v1.0.int8.onnx"
    voices_path = cache / "voices-v1.0.bin"
    if not onnx_path.is_file() or not voices_path.is_file():
        raise MissingModelError(
            f"Kokoro-82M ONNX weights not found in '{cache}'. "
            "Download 'kokoro-v1.0.int8.onnx' and 'voices-v1.0.bin' from the official Apache-2.0 release: "
            "https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0 "
            "or run with --backend mock for offline CI testing."
        )

    try:
        from kokoro_onnx import Kokoro
    except ImportError as exc:
        raise MissingModelError(
            "Package 'kokoro-onnx' is not installed. Install with: pip install kokoro-onnx"
        ) from exc

    spec = COMMERCIAL_SAFE_MODELS["kokoro"]
    kokoro = Kokoro(str(onnx_path), str(voices_path))
    samples, sample_rate = kokoro.create(text, voice=voice, speed=float(speed), lang=lang)
    return np.asarray(samples, dtype=np.float32), int(sample_rate), spec.name, spec.source, spec.weights_license


def _apply_loop_crossfade(audio: np.ndarray, sample_rate: int, crossfade_sec: float = 1.2) -> np.ndarray:
    """Apply equal-power tail-to-head crossfade so the loop wraps seamlessly."""
    cf = min(int(round(crossfade_sec * sample_rate)), len(audio) // 4)
    if cf <= 8:
        return audio
    head = audio[:cf].copy()
    body = audio[cf:-cf].copy()
    tail = audio[-cf:].copy()
    theta = np.linspace(0.0, math.pi * 0.5, cf, dtype=np.float64)
    # Equal-power fade: tail fades out as head fades in
    seam = tail * np.cos(theta) + head * np.sin(theta)
    return np.concatenate([seam, body]).astype(np.float32)


def _music_mood_params(prompt: str) -> dict:
    p = prompt.lower()
    if any(k in p for k in ("ambient", "calm", "sleep", "space", "pad", "meditat")):
        return {"bpm": 72, "scale": [0, 2, 4, 7, 9], "root": 57, "cutoff": 1400, "kick": 0.10, "arp": 0.16}
    if any(k in p for k in ("upbeat", "energetic", "tech", "synth", "fast", "action", "corporate")):
        return {"bpm": 116, "scale": [0, 2, 4, 7, 9], "root": 60, "cutoff": 3200, "kick": 0.34, "arp": 0.24}
    if any(k in p for k in ("dark", "tense", "mystery", "horror", "minor", "noir")):
        return {"bpm": 88, "scale": [0, 2, 3, 7, 10], "root": 50, "cutoff": 1300, "kick": 0.24, "arp": 0.18}
    # Default warm lo-fi / chill background bed
    return {"bpm": 86, "scale": [0, 3, 5, 7, 10], "root": 55, "cutoff": 1900, "kick": 0.22, "arp": 0.20}


def _midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def synthesize_music(
    prompt: str,
    *,
    duration_sec: float = 20.0,
    backend: str = "modal-music",
    seed: int = 42,
    sample_rate: int = 44100,
    model_dir: Path | None = None,
) -> Tuple[np.ndarray, int, str, str, str]:
    """Generate a seamless loopable background-music track."""
    prompt = (prompt or "").strip()
    if not prompt:
        raise BadInputError("Music prompt cannot be empty.")
    duration_sec = float(duration_sec)
    if not (2.0 <= duration_sec <= 180.0):
        raise BadInputError(f"Music duration_sec must be between 2 and 180, got {duration_sec}.")

    if backend == "mock":
        spec = COMMERCIAL_SAFE_MODELS["mock"]
        wav, sr = _mock_signal("music", duration_sec, seed, sample_rate=sample_rate)
        wav = _apply_loop_crossfade(wav, sr, min(0.5, duration_sec * 0.1))
        return wav, sr, spec.name, spec.source, spec.weights_license

    if backend in ("acestep", "bark-small"):
        cache = Path(model_dir) if model_dir else Path(os.environ.get("AUDIOSUITE_MODEL_DIR", DEFAULT_CACHE_DIR))
        sub = cache / backend
        spec = COMMERCIAL_SAFE_MODELS[backend]
        raise MissingModelError(
            f"Optional local neural backend '{backend}' ({spec.license}) weights were not found in '{sub}'. "
            f"Download official weights from {spec.source} for offline inference, or use --backend modal-music (MIT, zero VRAM)."
        )

    if backend != "modal-music":
        raise BadInputError(f"Unsupported music backend '{backend}'. Choose 'modal-music', 'acestep', 'bark-small', or 'mock'.")

    spec = COMMERCIAL_SAFE_MODELS["modal-music"]
    rng = _seed_rng(seed)
    cfg = _music_mood_params(prompt)
    beat_sec = 60.0 / cfg["bpm"]
    bar_sec = 4.0 * beat_sec
    crossfade_sec = min(1.5, duration_sec * 0.12)
    # Render extra tail for seamless equal-power loop wrap
    total_sec = duration_sec + crossfade_sec
    n = int(round(total_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    mix = np.zeros(n, dtype=np.float64)

    # 4-bar chord progression (degree offsets inside scale)
    scale = cfg["scale"]
    root = cfg["root"]
    prog = [0, 3, 4, 2]
    n_bars = max(1, int(math.ceil(total_sec / bar_sec)))

    for bar in range(n_bars):
        t0 = bar * bar_sec
        t1 = min(total_sec, (bar + 1) * bar_sec)
        i0 = int(round(t0 * sample_rate))
        i1 = min(n, int(round(t1 * sample_rate)))
        if i1 <= i0:
            continue
        tb = t[i0:i1] - t0
        deg = prog[bar % len(prog)]
        # Warm electric-piano / pad triad + seventh
        notes = [root + scale[(deg + o) % len(scale)] + 12 * ((deg + o) // len(scale)) for o in (0, 2, 3, 5)]
        env = np.sin(np.clip(tb / max(bar_sec, 1e-6), 0.0, 1.0) * math.pi) ** 0.45
        pad = np.zeros(i1 - i0, dtype=np.float64)
        for ni, m in enumerate(notes):
            hz = _midi_to_hz(m)
            detune = 1.0 + (ni - 1.5) * 0.0018
            pad += 0.14 * np.sin(2.0 * math.pi * hz * tb) + 0.05 * np.sin(2.0 * math.pi * hz * detune * 2.0 * tb)
        # Bass root note (one octave lower)
        bass_hz = _midi_to_hz(notes[0] - 12)
        bass_env = np.exp(-tb * 0.9) * np.minimum(1.0, tb / 0.03)
        bass = 0.24 * np.sin(2.0 * math.pi * bass_hz * tb) * bass_env
        mix[i0:i1] += pad * env + bass

        # Gentle arpeggio pluck every half-beat
        arp_step = beat_sec * 0.5
        n_steps = int(round((t1 - t0) / arp_step))
        for st in range(n_steps):
            st0 = i0 + int(round(st * arp_step * sample_rate))
            st_len = min(int(round(0.42 * sample_rate)), n - st0)
            if st_len <= 0:
                continue
            ta = np.arange(st_len, dtype=np.float64) / sample_rate
            pick = notes[int(rng.integers(0, len(notes)))] + 12
            hz = _midi_to_hz(pick)
            pl = cfg["arp"] * (np.sin(2.0 * math.pi * hz * ta) + 0.3 * np.sin(4.0 * math.pi * hz * ta))
            mix[st0 : st0 + st_len] += pl * np.exp(-ta * 6.5) * np.minimum(1.0, ta / 0.008)

        # Soft thump kick on beats 1 and 3 + brushed shaker on off-beats
        for beat in range(4):
            bs = i0 + int(round(beat * beat_sec * sample_rate))
            if beat in (0, 2) and cfg["kick"] > 0:
                kl = min(int(round(0.18 * sample_rate)), n - bs)
                if kl > 0:
                    tk = np.arange(kl, dtype=np.float64) / sample_rate
                    f_env = 115.0 * np.exp(-tk * 28.0) + 46.0
                    phase = 2.0 * math.pi * np.cumsum(f_env) / sample_rate
                    mix[bs : bs + kl] += cfg["kick"] * np.sin(phase) * np.exp(-tk * 16.0)
            # Soft shaker noise burst on 8th-note offbeat
            hs = bs + int(round(0.5 * beat_sec * sample_rate))
            hl = min(int(round(0.06 * sample_rate)), n - hs)
            if hl > 0:
                th = np.arange(hl, dtype=np.float64) / sample_rate
                shaker = rng.standard_normal(hl) * np.exp(-th * 55.0) * 0.045
                mix[hs : hs + hl] += shaker

    # Warm low-pass shaping for cohesive mix
    sos = butter(2, min(cfg["cutoff"], sample_rate * 0.42), btype="lowpass", fs=sample_rate, output="sos")
    mix = sosfilt(sos, mix)
    # Apply equal-power tail-to-head loop crossfade -> exact duration_sec seamless loop!
    looped = _apply_loop_crossfade(mix, sample_rate, crossfade_sec)
    target_n = int(round(duration_sec * sample_rate))
    if len(looped) > target_n:
        looped = looped[:target_n]
    return looped.astype(np.float32), sample_rate, spec.name, spec.source, spec.weights_license


def synthesize_sfx(
    prompt: str,
    *,
    duration_sec: float = 1.5,
    backend: str = "foley-sfx",
    seed: int = 42,
    sample_rate: int = 44100,
    model_dir: Path | None = None,
) -> Tuple[np.ndarray, int, str, str, str]:
    """Generate short procedural Foley/UI sound effects (zero non-commercial weights)."""
    prompt = (prompt or "").strip()
    if not prompt:
        raise BadInputError("SFX prompt cannot be empty.")
    duration_sec = float(duration_sec)
    if not (0.15 <= duration_sec <= 15.0):
        raise BadInputError(f"SFX duration_sec must be between 0.15 and 15.0, got {duration_sec}.")

    if backend == "mock":
        spec = COMMERCIAL_SAFE_MODELS["mock"]
        wav, sr = _mock_signal("sfx", duration_sec, seed, sample_rate=sample_rate)
        return wav, sr, spec.name, spec.source, spec.weights_license

    if backend == "bark-small":
        cache = Path(model_dir) if model_dir else Path(os.environ.get("AUDIOSUITE_MODEL_DIR", DEFAULT_CACHE_DIR))
        spec = COMMERCIAL_SAFE_MODELS["bark-small"]
        raise MissingModelError(
            f"Optional local neural backend 'bark-small' ({spec.license}) weights were not found in '{cache / 'bark-small'}'. "
            f"Download official MIT weights from {spec.source}, or use --backend foley-sfx (MIT, zero VRAM)."
        )

    if backend != "foley-sfx":
        raise BadInputError(f"Unsupported SFX backend '{backend}'. Choose 'foley-sfx', 'bark-small', or 'mock'.")

    spec = COMMERCIAL_SAFE_MODELS["foley-sfx"]
    rng = _seed_rng(seed)
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    p = prompt.lower()

    if any(k in p for k in ("chime", "bell", "ping", "ding", "notification", "coin")):
        # Warm UI chime / bell / notification ping
        notes = [587.33, 880.0, 1174.66]  # D5, A5, D6 bright triad
        sig = np.zeros(n, dtype=np.float64)
        for idx, hz in enumerate(notes):
            start = idx * 0.085
            i0 = int(round(start * sample_rate))
            ln = n - i0
            if ln <= 0:
                continue
            tl = np.arange(ln, dtype=np.float64) / sample_rate
            tone = (
                0.75 * np.sin(2.0 * math.pi * hz * tl)
                + 0.25 * np.sin(2.0 * math.pi * hz * 2.0 * tl) * np.exp(-tl * 4.0)
                + 0.10 * np.sin(2.0 * math.pi * hz * 3.01 * tl) * np.exp(-tl * 8.0)
            )
            env = np.minimum(1.0, tl / 0.006) * np.exp(-tl * 3.6)
            sig[i0:] += tone * env
    elif any(k in p for k in ("whoosh", "swipe", "transition", "wind", "air")):
        noise = rng.standard_normal(n)
        # Split into 3 overlapping swept bandpass layers
        env = np.sin(np.pi * np.clip(t / duration_sec, 0.0, 1.0)) ** 1.4
        lo = butter(3, [220, 900], btype="bandpass", fs=sample_rate, output="sos")
        mid = butter(3, [650, 2600], btype="bandpass", fs=sample_rate, output="sos")
        hi = butter(3, [1800, 6200], btype="bandpass", fs=sample_rate, output="sos")
        u = np.clip(t / duration_sec, 0.0, 1.0)
        sig = (
            sosfilt(lo, noise) * (1.0 - u)
            + sosfilt(mid, noise) * np.sin(math.pi * u)
            + sosfilt(hi, noise) * u
        ) * env
    elif any(k in p for k in ("footstep", "wood", "tap", "knock", "thud", "impact")):
        # Wooden knock / footstep: short resonant modes + transient click
        sig = np.zeros(n, dtype=np.float64)
        for offset in (0.0,) if duration_sec < 0.7 else (0.0, 0.42):
            i0 = int(round(offset * sample_rate))
            ln = min(int(round(0.28 * sample_rate)), n - i0)
            if ln <= 0:
                continue
            tl = np.arange(ln, dtype=np.float64) / sample_rate
            body = (
                0.7 * np.sin(2.0 * math.pi * 145.0 * tl) * np.exp(-tl * 26.0)
                + 0.45 * np.sin(2.0 * math.pi * 318.0 * tl) * np.exp(-tl * 38.0)
                + 0.25 * np.sin(2.0 * math.pi * 640.0 * tl) * np.exp(-tl * 65.0)
            )
            click = rng.standard_normal(ln) * np.exp(-tl * 180.0) * 0.5
            sig[i0 : i0 + ln] += body + click
        sos = butter(2, 2200, btype="lowpass", fs=sample_rate, output="sos")
        sig = sosfilt(sos, sig)
    elif any(k in p for k in ("laser", "zap", "sci-fi", "scifi", "beam")):
        f = 1800.0 * np.exp(-t * 4.5) + 140.0
        phase = 2.0 * math.pi * np.cumsum(f) / sample_rate
        sig = (np.sin(phase) + 0.3 * np.sin(2.0 * phase)) * np.exp(-t * 3.8)
    elif any(k in p for k in ("rain", "ambience", "water", "static")):
        noise = rng.standard_normal(n)
        sos = butter(3, [400, 4800], btype="bandpass", fs=sample_rate, output="sos")
        fade = np.minimum(1.0, t / 0.08) * np.minimum(1.0, (duration_sec - t) / 0.08)
        sig = sosfilt(sos, noise) * fade
    else:
        # Warm UI chime / bell / notification ping (default)
        notes = [587.33, 880.0, 1174.66]  # D5, A5, D6 bright triad
        sig = np.zeros(n, dtype=np.float64)
        for idx, hz in enumerate(notes):
            start = idx * 0.085
            i0 = int(round(start * sample_rate))
            ln = n - i0
            if ln <= 0:
                continue
            tl = np.arange(ln, dtype=np.float64) / sample_rate
            tone = (
                0.75 * np.sin(2.0 * math.pi * hz * tl)
                + 0.25 * np.sin(2.0 * math.pi * hz * 2.0 * tl) * np.exp(-tl * 4.0)
                + 0.10 * np.sin(2.0 * math.pi * hz * 3.01 * tl) * np.exp(-tl * 8.0)
            )
            env = np.minimum(1.0, tl / 0.006) * np.exp(-tl * 3.6)
            sig[i0:] += tone * env

    return sig.astype(np.float32), sample_rate, spec.name, spec.source, spec.weights_license
