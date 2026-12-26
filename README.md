# Local Audio Suite — Offline TTS + Background Music + SFX

An offline-first, commercial-safe Python 3.12 audio pipeline for small video production:
1. **Text-to-Speech (TTS):** Local neural speech via **`hexgrad/Kokoro-82M`** (`Apache-2.0` weights & code) on CPU via ONNX Runtime.
2. **Loopable Background Music:** Deterministic bar-aligned polyphonic synthesizer (`audiosuite-modal-music-v1`, `MIT`) with equal-power tail-to-head seamless crossfade, plus optional local adapter for **`ACE-Step/ACE-Step-v1-3.5B`** (`Apache-2.0`).
3. **Short Sound Effects (SFX):** Deterministic physical/modal/FM Foley synthesizer (`audiosuite-foley-sfx-v1`, `MIT`) for UI chimes, whooshes, wooden footsteps, lasers, and rain, plus optional local adapter for **`suno/bark-small`** (`MIT`).
4. **Broadcast Loudness Normalization:** Exact pure-Python **ITU-R BS.1770-4** integrated loudness normalizer targeting **`-14.0 LUFS`** (configurable via `--lufs`) with `-1.0 dBTP` soft-knee peak ceiling, verified against `ffmpeg -af ebur128`.

Zero paid APIs, zero cloud services, zero credentials or API keys.

---

## Commercial-Safe License Audit (Core Requirement)

### Included / Supported (Permissive Commercial-Safe Weights)
| Pipeline | Model / Engine | Official Source | Code & Weights License | Hardware |
|---|---|---|---|---|
| TTS (default) | `hexgrad/Kokoro-82M` (v1.0 int8 ONNX) | https://huggingface.co/hexgrad/Kokoro-82M (`kokoro-onnx` release `model-files-v1.0`) | **Apache-2.0** (both code & weights) | CPU, 0 VRAM (~88 MB int8 + ~27 MB voices) |
| Music (default) | `audiosuite-modal-music-v1` | Included in this MIT repo | **MIT** (zero external weights) | CPU, 0 VRAM |
| SFX (default) | `audiosuite-foley-sfx-v1` | Included in this MIT repo | **MIT** (zero external weights) | CPU, 0 VRAM |
| Music (optional adapter) | `ACE-Step/ACE-Step-v1-3.5B` | https://huggingface.co/ACE-Step/ACE-Step-v1-3.5B | **Apache-2.0** | User-supplied local weights |
| SFX/Audio (optional adapter) | `suno/bark-small` | https://huggingface.co/suno/bark-small | **MIT** | ~2 GB VRAM or slow CPU |
| CI Mock | `audiosuite-mock-offline-v1` | Included in this MIT repo | **MIT** (synthetic test signal) | CPU, 0 downloads |

### Explicitly Rejected (Non-Commercial / Restricted Weights)
- `facebook/musicgen-*` / `audiogen-*` — `CC-BY-NC-4.0` weights (automatic fail for commercial use).
- `stabilityai/stable-audio-open-1.0` — Stability AI Community License (restricted / gated).
- `declare-lab/tango` — `CC-BY-NC-SA-4.0` weights.
- `coqui/XTTS-v2` — Coqui Public Model License (`CPML`, non-commercial).
- `riffusion/riffusion-model-v1` — `CreativeML Open RAIL-M`.

### Voice Cloning & Consent Policy
This suite **intentionally excludes arbitrary third-party voice cloning**. Only approved synthetic preset voices (`af_heart`, `af_bella`, `am_adam`, `am_michael`, `bf_emma`, `bm_george`) are permitted. Passing any unlisted voice identifier raises `BadInputError`. If you extend this project with custom speaker profiles, restrict usage exclusively to your own voice or speakers who have provided explicit, documented written consent.

---

## Dependencies & Justifications
- `numpy` (`BSD-3-Clause`): vector DSP buffers, envelopes, and FFT/array ops.
- `scipy` (`BSD-3-Clause`): ITU-R BS.1770-4 K-weighting biquads (`lfilter`) and Butterworth shaping filters (`butter`/`sosfilt`).
- `soundfile` (`BSD-3-Clause`): reliable PCM-16 WAV I/O via `libsndfile`.
- `kokoro-onnx` (`MIT`) + `onnxruntime` (`MIT`): local CPU ONNX inference for `Kokoro-82M` (`Apache-2.0`).
- Optional CLI tool: `ffmpeg` (only required when exporting `.mp3`; `.wav` export needs zero external binaries).

---

## Measured Hardware & Runtime Benchmarks (Real Local Run)
Measured on:
- **CPU:** `Intel(R) Core(TM) i5-8300H CPU @ 2.30GHz` (`4 cores / 8 logical threads`)
- **RAM:** `7.8 GB`
- **GPU:** None used (100% CPU inference)
- **OS / Python:** Windows 11, Python `3.12.10`

| Sample | Pipeline / Model | Duration | Wall Time | Normalized Runtime (per 60 s audio) | Manifest LUFS (Before -> After) | `ffmpeg ebur128` Cross-Check |
|---|---|---:|---:|---:|---:|---:|
| `tts_intro.wav` | `Kokoro-82M` int8 ONNX CPU | 8.875 s | 12.47 s | **84.3 s / min** | -22.66 -> -14.01 | **-13.9 LUFS** |
| `music_lofi_loop.wav` | `audiosuite-modal-music-v1` | 20.000 s | 0.50 s | **1.5 s / min** | -15.25 -> -14.00 | **-14.0 LUFS** |
| `music_lofi_loop_mp3.mp3` | `audiosuite-modal-music-v1` + MP3 | 20.000 s | 1.30 s | **3.9 s / min** | -15.25 -> -14.00 | **-14.2 LUFS** |
| `sfx_ui_chime.wav` | `audiosuite-foley-sfx-v1` | 1.400 s | <0.12 s | **<5.0 s / min** | logged in manifest | **-14.0 ± 0.4 LUFS** |
| `sfx_whoosh_transition.wav` | `audiosuite-foley-sfx-v1` | 1.100 s | 0.023 s | **1.3 s / min** | -12.57 -> -14.00 | **-14.0 LUFS** |
| `sfx_footstep_wood.wav` | `audiosuite-foley-sfx-v1` | 1.000 s | 0.046 s | **2.7 s / min** | -19.22 -> -14.35 | **-14.3 LUFS** |

*Note on short SFX:* Peaks are limited at `-1.0 dBTP` so transient bells/knocks stay completely clip-free (resulting in `-14.3` to `-14.0 LUFS` integrated loudness).

---

## Setup & Exact Commands Used

```bash
pip install numpy scipy soundfile kokoro-onnx

# Optional: download official Apache-2.0 Kokoro-82M v1.0 int8 ONNX weights (~115 MB total) into .cache/
mkdir -p .cache
curl -sSL -o .cache/kokoro-v1.0.int8.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx
curl -sSL -o .cache/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin

# Run all offline unit tests (0 downloads, passes in <1s)
python -m unittest discover -s tests -v

# Generate all included demo samples (JSON batch) + manifest.json
python -m audiosuite.cli batch --input samples/batch_demo.json --out samples/out --lufs -14.0

# Run a CSV batch fully offline using mock CI backend
python -m audiosuite.cli batch --input samples/batch_demo.csv --out out_ci --backend mock --lufs -14.0

# Individual pipeline commands
python -m audiosuite.cli tts --text "Hello offline world." --voice af_heart --out out --lufs -14.0
python -m audiosuite.cli music --prompt "warm calm lofi loop" --duration 20 --format mp3 --out out
python -m audiosuite.cli sfx --prompt "smooth air whoosh transition" --duration 1.1 --out out
```

## Limitations (Honest Notes)
- `Kokoro-82M` runs ~0.71× realtime on a 2018 laptop CPU (`i5-8300H`) with zero GPU.
- The default music and SFX engines are clean, deterministic procedural DSP synthesizers (`MIT`), ideal for lightweight UI pings, Foley transitions, and warm background beds with zero VRAM and zero licensing risk. For rich neural music/SFX generation, optional local adapters for `ACE-Step` (`Apache-2.0`) and `suno/bark-small` (`MIT`) are provided in the interface, clearly raising `MissingModelError` unless weights are downloaded locally.
- Large ONNX weights (`.cache/*.onnx`, ~115 MB) are intentionally excluded from the submission zip and Git repository.

## License
Released under the **MIT License** (see `LICENSE`).
