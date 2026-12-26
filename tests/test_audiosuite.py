"""Offline unit tests for Local Audio Suite (no downloads, no network)."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from audiosuite.cli import load_batch_items, main, run_job
from audiosuite.errors import BadInputError, MissingModelError
from audiosuite.loudness import measure_lufs, normalize_lufs
from audiosuite.pipelines import synthesize_music, synthesize_tts

REQUIRED_MANIFEST_FIELDS = {
    "id",
    "task",
    "input",
    "output_file",
    "model",
    "model_source",
    "license",
    "seed",
    "sample_rate",
    "duration_sec",
    "target_lufs",
    "lufs_before",
    "lufs_after",
    "runtime_sec",
}


class TestAudioSuiteOffline(unittest.TestCase):
    def test_lufs_normalization_target_tolerance(self):
        sr = 48000
        t = np.arange(sr * 3, dtype=np.float64) / sr
        quiet_tone = 0.02 * np.sin(2.0 * math.pi * 1000.0 * t)
        norm, before, after = normalize_lufs(quiet_tone, sr, target_lufs=-14.0)
        self.assertLess(before, -30.0)
        self.assertAlmostEqual(after, -14.0, delta=0.25)
        self.assertAlmostEqual(measure_lufs(norm, sr), -14.0, delta=0.25)
        self.assertLessEqual(float(np.max(np.abs(norm))), 10.0 ** (-1.0 / 20.0) + 1e-4)

    def test_json_and_csv_batch_parsing(self):
        root = Path(__file__).resolve().parent.parent
        j_items = load_batch_items(root / "samples" / "batch_demo.json")
        c_items = load_batch_items(root / "samples" / "batch_demo.csv")
        self.assertEqual(len(j_items), 6)
        self.assertEqual(len(c_items), 3)
        self.assertEqual(c_items[0]["task"], "tts")

    def test_mock_batch_runs_fully_offline_and_writes_manifest(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            rc = main(
                [
                    "batch",
                    "--input",
                    str(root / "samples" / "batch_demo.csv"),
                    "--out",
                    tmp,
                    "--backend",
                    "mock",
                    "--lufs",
                    "-14.0",
                ]
            )
            self.assertEqual(rc, 0)
            manifest_path = Path(tmp) / "manifest.json"
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["items"]), 3)
            for entry in manifest["items"]:
                self.assertTrue(REQUIRED_MANIFEST_FIELDS.issubset(entry.keys()))
                self.assertAlmostEqual(entry["lufs_after"], -14.0, delta=0.35)
                out_f = Path(tmp) / entry["output_file"]
                self.assertTrue(out_f.is_file())
                data, _ = sf.read(str(out_f))
                self.assertGreater(len(data), 100)

    def test_music_loop_seam_continuity(self):
        wav, sr, _, _, lic = synthesize_music("calm ambient pad", duration_sec=6.0, backend="modal-music", seed=5)
        self.assertIn("MIT", lic)
        self.assertEqual(len(wav), int(6.0 * sr))
        seam_step = abs(float(wav[-1]) - float(wav[0]))
        max_step = float(np.max(np.abs(np.diff(wav))))
        self.assertLessEqual(seam_step, max(0.05, max_step * 0.6))

    def test_missing_model_error_is_clear(self):
        with tempfile.TemporaryDirectory() as empty_dir:
            with self.assertRaises(MissingModelError) as ctx:
                synthesize_tts("Hello world", backend="kokoro", model_dir=Path(empty_dir))
            self.assertIn("Apache-2.0", str(ctx.exception))

    def test_bad_input_and_unauthorized_voice_rejected(self):
        with self.assertRaises(BadInputError):
            synthesize_tts("   ", backend="mock")
        with self.assertRaises(BadInputError):
            synthesize_tts("Hello", voice="celebrity_clone_unauthorized", backend="kokoro")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(BadInputError):
                run_job({"id": "bad", "task": "invalid", "input": "x"}, Path(tmp))


if __name__ == "__main__":
    unittest.main()
