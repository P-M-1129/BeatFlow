"""Unit tests for the BeatFlow package (stdlib unittest, no pytest needed).

Run: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beatflow import (  # noqa: E402
    analyze_beats,
    analyze_two_band,
    beat_metrics,
    load_audio,
    map_to_fixed_bpm,
    match_beats,
    normalize_bpm,
    onset_envelope,
    recommend_level,
    render_fixed_bpm,
    rhythm_levels,
    to_mono,
    validate_mapping,
)
from beatflow.dataset import synth_track  # noqa: E402
from beatflow.onset import band_weights  # noqa: E402
from beatflow.transform import wsola  # noqa: E402

SR = 22050


def _f0(x: np.ndarray, sr: int = SR) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    ac = np.correlate(x, x, mode="full")[len(x) - 1 :]
    lo, hi = int(sr / 2000), int(sr / 60)
    return sr / (lo + int(np.argmax(ac[lo:hi])))


class TestStereo(unittest.TestCase):
    def test_antiphase_not_cancelled(self):
        x = np.sin(2 * np.pi * 220 * np.arange(SR) / SR).astype(np.float32)
        st = np.stack([x, -x], axis=1)
        mono = to_mono(st)
        # plain averaging would give silence
        self.assertLess(float(np.abs(st.mean(axis=1)).max()), 1e-6)
        self.assertGreater(float(np.abs(mono).max()), 0.9)

    def test_in_phase_mix_not_flipped(self):
        # pad anti-phase but drums in phase: must not be polarity flipped
        t = np.arange(SR * 2) / SR
        drums = np.sin(2 * np.pi * 3 * t).astype(np.float32)
        pad = 0.2 * np.sin(2 * np.pi * 330 * t)
        st = np.stack([drums + pad, drums - pad], axis=1)
        mono = to_mono(st)
        corr = float(np.dot(mono, drums) / (np.linalg.norm(mono) * np.linalg.norm(drums)))
        self.assertGreater(corr, 0.5)

    def test_mono_passthrough(self):
        x = np.arange(10, dtype=np.float32)
        np.testing.assert_array_equal(to_mono(x), x)


class TestTempo(unittest.TestCase):
    def test_normalize_range(self):
        self.assertAlmostEqual(normalize_bpm(65), 65.0)  # already in range
        self.assertAlmostEqual(normalize_bpm(35), 70.0)  # doubled up
        self.assertAlmostEqual(normalize_bpm(280), 140.0)  # halved down
        self.assertAlmostEqual(normalize_bpm(30), 60.0)

    def test_normalize_rejects_nonpositive(self):
        with self.assertRaises(ValueError):
            normalize_bpm(0)

    def test_levels_ascending_and_in_range(self):
        levels = rhythm_levels(120.0)
        self.assertEqual(levels, sorted(levels))
        self.assertTrue(all(40 <= b <= 240 for b in levels))
        self.assertTrue(any(abs(b - 120) < 1e-6 for b in levels))


class TestMapping(unittest.TestCase):
    def setUp(self):
        self.beats = np.array([0.5, 0.9, 1.35, 1.7, 2.2])

    def test_constant_spacing_and_lead_in(self):
        tgt = map_to_fixed_bpm(self.beats, 120.0)
        self.assertAlmostEqual(tgt[0], self.beats[0])
        np.testing.assert_allclose(np.diff(tgt), 0.5, atol=1e-12)

    def test_validate_ok(self):
        self.assertTrue(validate_mapping(self.beats, 120.0)["ok"])

    def test_validate_detects_unordered(self):
        bad = np.array([0.5, 0.4, 1.0])
        res = validate_mapping(bad, 120.0)
        self.assertFalse(res["ok"])

    def test_empty(self):
        self.assertEqual(len(map_to_fixed_bpm(np.array([]), 120.0)), 0)


class TestEvaluate(unittest.TestCase):
    def test_perfect_match(self):
        ref = np.array([0.5, 1.0, 1.5, 2.0])
        m = beat_metrics(ref.copy(), ref)
        self.assertAlmostEqual(m["f_measure"], 1.0)
        self.assertAlmostEqual(m["mae"], 0.0)

    def test_tolerance_window(self):
        ref = np.array([1.0, 2.0, 3.0])
        est = ref + 0.05  # inside 70 ms
        self.assertEqual(len(match_beats(est, ref)), 3)
        est2 = ref + 0.09  # outside
        self.assertEqual(len(match_beats(est2, ref)), 0)

    def test_one_to_one_matching(self):
        # two estimates near one reference must not both match
        pairs = match_beats(np.array([1.0, 1.01]), np.array([1.0]))
        self.assertEqual(len(pairs), 1)

    def test_empty_inputs(self):
        m = beat_metrics(np.array([]), np.array([1.0]))
        self.assertEqual(m["f_measure"], 0.0)


class TestTransform(unittest.TestCase):
    def test_wsola_preserves_length_pitch_amplitude(self):
        t = np.arange(SR * 2) / SR
        y = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        for rate in (0.8, 1.25):
            out = wsola(y, rate)
            self.assertAlmostEqual(len(out) / SR, 2 * rate, places=2)
            # no edge blow-up and no clipping
            self.assertLess(float(np.abs(out).max()), 0.6)
            self.assertAlmostEqual(_f0(out[SR // 2 : SR]), 440.0, delta=5.0)

    def test_wsola_identity(self):
        y = np.random.default_rng(0).standard_normal(SR).astype(np.float32)
        np.testing.assert_array_equal(wsola(y, 1.0), y)

    def test_render_duration_follows_mapping(self):
        y, beats = synth_track(bpm=120.0, duration=12.0, seed=0)
        res = render_fixed_bpm(y, SR, beats, 150.0)
        expected = beats[0] + (len(beats) - 1) * 0.4
        self.assertLess(abs(res["duration"] - expected) / expected, 0.15)

    def test_render_target_grid_is_constant(self):
        y, beats = synth_track(bpm=100.0, duration=12.0, seed=1)
        res = render_fixed_bpm(y, SR, beats, 120.0)
        np.testing.assert_allclose(np.diff(res["target_beats"]), 0.5, atol=1e-9)


class TestOnset(unittest.TestCase):
    def test_band_weights(self):
        self.assertIsNone(band_weights(64, SR, None))
        w = band_weights(64, SR, 60.0, 2.0)
        self.assertEqual(w.shape, (64,))
        self.assertTrue(np.all(w > 0) and np.all(w <= 1))

    def test_envelope_one_frame_per_hop(self):
        y, _ = synth_track(bpm=120.0, duration=8.0, seed=0)
        env, fps = onset_envelope(y, SR)
        self.assertEqual(len(env), 1 + len(y) // 512)
        self.assertAlmostEqual(fps, SR / 512)
        self.assertGreater(len(np.flatnonzero(env > 3)), 5)


class TestPipeline(unittest.TestCase):
    def test_steady_track_is_accurate(self):
        y, ref = synth_track(bpm=120.0, duration=16.0, seed=0)
        env, fps = onset_envelope(y, SR)
        res = analyze_beats(env, fps)
        self.assertAlmostEqual(res["bpm"], 120.0, delta=3.0)
        self.assertGreater(beat_metrics(res["beats"], ref)["f_measure"], 0.9)
        self.assertTrue(0.0 <= res["confidence"] <= 1.0)

    def test_no_octave_choice_for_steady_120(self):
        y, _ = synth_track(bpm=120.0, duration=16.0, seed=0)
        env, fps = onset_envelope(y, SR)
        rec = recommend_level(env, fps)
        self.assertAlmostEqual(rec["bpm"], 120.0, delta=5.0)
        self.assertGreaterEqual(len(rec["levels"]), 2)

    def test_two_band_returns_level_and_beats(self):
        y, ref = synth_track(bpm=110.0, duration=12.0, seed=2)
        res = analyze_two_band(y, SR)
        self.assertIn("level_bpm", res)
        self.assertIn("low_band_bpm", res)
        self.assertGreater(len(res["beats"]), 10)
        self.assertTrue(np.all(np.diff(res["beats"]) > 0))

    def test_audio_roundtrip(self):
        y, _ = synth_track(bpm=90.0, duration=4.0, seed=0)
        path = Path("/tmp/beatflow_test.wav")
        from beatflow import save_audio

        save_audio(str(path), y, SR)
        back, sr = load_audio(str(path), sr=SR)
        self.assertEqual(sr, SR)
        self.assertEqual(len(back), len(y))


if __name__ == "__main__":
    unittest.main()
