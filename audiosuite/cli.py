"""Unified CLI for Local Audio Suite (tts, music, sfx, batch JSON/CSV -> WAV/MP3 + manifest.json)."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import soundfile as sf

from .errors import AudioSuiteError, BadInputError, EncoderError
from .loudness import normalize_lufs
from .pipelines import synthesize_music, synthesize_sfx, synthesize_tts


def load_batch_items(path: Path) -> list[dict[str, Any]]:
    """Load batch jobs from a JSON list/object or CSV file."""
    if not path.is_file():
        raise BadInputError(f"Batch file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise BadInputError(f"Invalid JSON in '{path}': {exc}") from exc
        if isinstance(data, dict) and isinstance(data.get("items"), list):
            items = data["items"]
        elif isinstance(data, list):
            items = data
        else:
            raise BadInputError("Batch JSON must be a list of job objects or {'items': [...]}.")
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            items = [dict(row) for row in csv.DictReader(fh)]
    else:
        raise BadInputError(f"Unsupported batch format '{suffix}'. Use .json or .csv.")

    if not items:
        raise BadInputError(f"Batch file '{path}' contains zero jobs.")
    return items


def _write_audio(audio, sample_rate: int, out_path: Path, fmt: str) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = fmt.lower().lstrip(".")
    if fmt == "wav":
        wav_path = out_path.with_suffix(".wav")
        sf.write(str(wav_path), audio, sample_rate, subtype="PCM_16")
        return wav_path
    if fmt == "mp3":
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise EncoderError("MP3 export requires 'ffmpeg' on PATH, which was not found. Use --format wav instead.")
        tmp_wav = out_path.with_suffix(".tmp.wav")
        mp3_path = out_path.with_suffix(".mp3")
        sf.write(str(tmp_wav), audio, sample_rate, subtype="PCM_16")
        try:
            subprocess.run(
                [ffmpeg, "-y", "-loglevel", "error", "-i", str(tmp_wav), "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3_path)],
                check=True,
            )
        finally:
            if tmp_wav.exists():
                tmp_wav.unlink()
        return mp3_path
    raise BadInputError(f"Unsupported output format '{fmt}'. Use 'wav' or 'mp3'.")


def run_job(
    item: dict[str, Any],
    out_dir: Path,
    *,
    default_lufs: float = -14.0,
    backend_override: str | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    task = str(item.get("task", "")).strip().lower()
    if task not in ("tts", "music", "sfx"):
        raise BadInputError(f"Job '{item.get('id', '?')}' has invalid task '{task}'. Expected tts, music, or sfx.")

    job_id = str(item.get("id") or f"{task}_job").strip()
    if not job_id or "/" in job_id or "\\" in job_id:
        raise BadInputError(f"Invalid job id '{job_id}'.")

    raw_input = str(item.get("input") or item.get("text") or item.get("prompt") or "").strip()
    if not raw_input:
        raise BadInputError(f"Job '{job_id}' is missing required 'input' (or 'text'/'prompt') field.")

    seed = int(item.get("seed", 42) or 42)
    target_lufs = float(item.get("target_lufs", default_lufs) if item.get("target_lufs") not in (None, "") else default_lufs)
    fmt = str(item.get("format", "wav") or "wav").strip().lower()
    backend = backend_override or (str(item.get("backend", "")).strip() or None)

    t0 = time.perf_counter()
    if task == "tts":
        voice = str(item.get("voice", "af_heart") or "af_heart").strip()
        speed = float(item.get("speed", 1.0) or 1.0)
        lang = str(item.get("lang", "en-us") or "en-us").strip()
        audio, sr, model_name, source_url, lic = synthesize_tts(
            raw_input, voice=voice, speed=speed, lang=lang, backend=backend or "kokoro", model_dir=model_dir, seed=seed
        )
    elif task == "music":
        dur = float(item.get("duration_sec", 20.0) or 20.0)
        audio, sr, model_name, source_url, lic = synthesize_music(
            raw_input, duration_sec=dur, backend=backend or "modal-music", seed=seed, model_dir=model_dir
        )
    else:
        dur = float(item.get("duration_sec", 1.5) or 1.5)
        audio, sr, model_name, source_url, lic = synthesize_sfx(
            raw_input, duration_sec=dur, backend=backend or "foley-sfx", seed=seed, model_dir=model_dir
        )

    norm_audio, lufs_before, lufs_after = normalize_lufs(audio, sr, target_lufs=target_lufs)
    saved_path = _write_audio(norm_audio, sr, out_dir / job_id, fmt)
    runtime_sec = round(time.perf_counter() - t0, 4)
    duration_sec = round(len(norm_audio) / float(sr), 3)

    return {
        "id": job_id,
        "task": task,
        "input": raw_input,
        "output_file": saved_path.name,
        "model": model_name,
        "model_source": source_url,
        "license": lic,
        "seed": seed,
        "sample_rate": sr,
        "duration_sec": duration_sec,
        "target_lufs": target_lufs,
        "lufs_before": lufs_before,
        "lufs_after": lufs_after,
        "runtime_sec": runtime_sec,
    }


def write_manifest(entries: list[dict[str, Any]], out_dir: Path) -> Path:
    manifest_path = out_dir / "manifest.json"
    payload = {
        "schema_version": 1,
        "generated_by": "local-audio-suite v1.0.0",
        "items": entries,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path


def _common_args(p: argparse.ArgumentParser):
    p.add_argument("--out", default="out", help="Output directory")
    p.add_argument("--lufs", type=float, default=-14.0, help="Target loudness in LUFS (default: -14.0)")
    p.add_argument("--format", default="wav", choices=["wav", "mp3"], help="Output audio format")
    p.add_argument("--backend", default=None, help="Override backend (e.g. kokoro, modal-music, foley-sfx, mock)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed")
    p.add_argument("--model-dir", default=None, help="Directory holding local ONNX weights")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="audiosuite", description="Offline commercial-safe TTS + Music + SFX pipeline.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tts = sub.add_parser("tts", help="Synthesize speech WAV/MP3 from text or batch file")
    p_tts.add_argument("--text", help="Text to speak")
    p_tts.add_argument("--voice", default="af_heart", help="Approved preset voice id")
    p_tts.add_argument("--speed", type=float, default=1.0, help="Speech speed (0.5 - 2.0)")
    p_tts.add_argument("--id", default="tts_out", help="Output file stem")
    _common_args(p_tts)

    p_mus = sub.add_parser("music", help="Synthesize loopable background music WAV/MP3")
    p_mus.add_argument("--prompt", required=True, help="Mood/style prompt")
    p_mus.add_argument("--duration", type=float, default=20.0, help="Loop duration in seconds")
    p_mus.add_argument("--id", default="music_loop", help="Output file stem")
    _common_args(p_mus)

    p_sfx = sub.add_parser("sfx", help="Synthesize short sound effect WAV/MP3")
    p_sfx.add_argument("--prompt", required=True, help="SFX description prompt")
    p_sfx.add_argument("--duration", type=float, default=1.5, help="Duration in seconds")
    p_sfx.add_argument("--id", default="sfx_out", help="Output file stem")
    _common_args(p_sfx)

    p_bat = sub.add_parser("batch", help="Process a JSON or CSV batch of tts/music/sfx jobs")
    p_bat.add_argument("--input", required=True, help="Path to .json or .csv batch file")
    _common_args(p_bat)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out)
    model_dir = Path(args.model_dir) if args.model_dir else None

    try:
        if args.command == "batch":
            items = load_batch_items(Path(args.input))
        elif args.command == "tts":
            if not args.text:
                raise BadInputError("--text is required for 'tts' command.")
            items = [{"id": args.id, "task": "tts", "input": args.text, "voice": args.voice, "speed": args.speed, "seed": args.seed, "format": args.format}]
        elif args.command == "music":
            items = [{"id": args.id, "task": "music", "input": args.prompt, "duration_sec": args.duration, "seed": args.seed, "format": args.format}]
        else:
            items = [{"id": args.id, "task": "sfx", "input": args.prompt, "duration_sec": args.duration, "seed": args.seed, "format": args.format}]

        entries = [
            run_job(item, out_dir, default_lufs=args.lufs, backend_override=args.backend, model_dir=model_dir)
            for item in items
        ]
        manifest = write_manifest(entries, out_dir)
        print(f"Wrote {len(entries)} item(s) and manifest: {manifest}")
        return 0
    except AudioSuiteError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
