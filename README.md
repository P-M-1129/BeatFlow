# BeatFlow

BeatFlow explores how music can be analyzed, mapped, and synchronized
beat-by-beat to a fixed tempo.

Three research questions:

1. **Beat interpretation** — how do we infer musically usable beats from audio,
   rather than just detecting transients or computing a BPM number?
2. **Temporal mapping** — how do we map every original beat onto a fixed-BPM
   timeline, one by one?
3. **Audio transformation** — how do we retime the song according to that
   mapping while preserving pitch and audio quality?

See [SPEC.md](SPEC.md) for the one-page specification (definitions, I/O,
BPM range, acceptance criteria, non-goals).

## Pipeline

```
audio ──► onset envelope ──► tempo choice ──► DP beat tracking ──► interpretation
                                                                       │
                     rendered audio ◄── WSOLA time warp ◄── mapping table
```

| Stage | Module | Method |
| --- | --- | --- |
| Onset strength | `beatflow/onset.py` | log-mel spectral flux, 2-frame lag, local-mean normalization, optional band weighting |
| Tempo | `beatflow/tempo.py` | comb support at 1×–4× the period + log-tempo prior (80–160 BPM tapping range) |
| Beat tracking | `beatflow/tracker.py` | dynamic programming over the onset envelope (Ellis-style) |
| Interpretation | `beatflow/interpret.py` | merge doubles, fill gaps, snap to onsets, regularity confidence |
| Mapping | `beatflow/mapping.py` | beat *i* → `t0 + i · 60/target_bpm`, with validation |
| Rhythm levels | `beatflow/levels.py` | enumerate ×¼…×4 levels, score evidence, recommend or override |
| Transformation | `beatflow/transform.py` | piecewise-linear time warp + WSOLA synthesis |
| Evaluation | `beatflow/evaluate.py` | F-measure, P-score, Cemgil, Goto, MAE/RMSE/bias |
| Eligibility | `beatflow/eligibility.py` | pulse diagnostics → eligible / conditional / excluded |
| Test set | `beatflow/dataset.py` | synthetic drum+bass tracks with exact reference beats |

A beat is *not* an onset: several onsets can fall inside one beat and a beat
may have no onset at all. Onsets are only an intermediate feature.

## Install

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy scipy soundfile
# optional, for MP3/M4A decoding:
#   ffmpeg must be on PATH
```

## Usage

Interpret beats from an audio file and render it at a fixed target tempo:

```python
from beatflow import (analyze_beats, load_audio, onset_envelope,
                      render_fixed_bpm, save_audio)

y, sr = load_audio("song.mp3", sr=22050)
env, fps = onset_envelope(y, sr)
res = analyze_beats(env, fps)

print(f"{res['bpm']:.1f} BPM -> {len(res['beats'])} beats, conf {res['confidence']:.2f}")

out = render_fixed_bpm(y, sr, res["beats"], target_bpm=120.0)
save_audio("song_120.wav", out["audio"], sr)
print("duration:", out["duration"], "target beat grid:", out["target_beats"][:5])
```

Just the mapping table (original → target time per beat):

```python
from beatflow import mapping_table, validate_mapping

table = mapping_table(res["beats"], 120.0)   # columns: beat_index, original_time, target_time
print(validate_mapping(res["beats"], 120.0)) # {"ok": True, "issues": [], "period": 0.5}
```

Rhythm levels (automatic recommendation, manual override):

```python
from beatflow import recommend_level, track_at_level, render_fixed_bpm

rec = recommend_level(env, fps)
print(f"recommended {rec['bpm']:.1f} BPM")
for lvl in rec["levels"]:          # same structure, different granularity
    e = lvl["evidence"]
    print(f"  {lvl['bpm']:7.1f} score {lvl['score']:+.2f} "
          f"fill {e['fill']:.2f} alternation {e['alternation']:.2f}")

# a listener overrides the level; the beat grid and the mapping follow it
chosen = rec["levels"][0]["bpm"]
res2 = track_at_level(env, fps, chosen)
out2 = render_fixed_bpm(y, sr, res2["beats"], target_bpm=120.0)
```

A track that is periodic at 70 BPM is also periodic at 140 and 280 BPM; the
levels are the same musical structure read at different granularities. The
recommendation scores each level from onset evidence (salience, energy
between beats, alternation, empty beats, regularity) plus a tapping-range
prior, and the full evidence is returned so the choice can be overridden.

Rebuild the test set and run every experiment:

```bash
python experiments/01_baseline.py     # tracking baseline vs interpretation
python experiments/02_tune_octave.py   # tempo-prior sweep (octave selection)
python experiments/03_mapping.py      # mapping validation at 90/120/150 BPM
python experiments/04_end_to_end.py    # end-to-end acceptance (writes WAVs)
python experiments/05_rhythm_levels.py # level enumeration, recommendation, override
python experiments/06_eligibility_stereo.py  # eligibility classification + stereo
python experiments/07_candombe.py [audio_dir] [ann_dir]  # real music (Candombe)
python experiments/08_two_band.py [audio_dir] [ann_dir]   # two-band level/phase strategy
python experiments/09_edm_sample.py [n] [wav_tar] [json_dir]  # EDM sampled eval
python experiments/10_real_end_to_end.py [audio_dir] [ann_dir]  # Candombe -> fixed BPM
python experiments/11_rwc.py [wav_root] [ann_root] [max/genre]  # RWC 5 genres
```

Results land in `experiments/results/*.json`, rendered audio in
`experiments/output/`.

## Results

Test set: 7 synthetic tracks (60–140 BPM, with drift, swing, and an intro),
reference beats exact by construction. Matching window ±70 ms.

Beat tracking / interpretation (`01_baseline.py`):

| track | F | P-score | Cemgil | MAE (ms) |
| --- | --- | --- | --- | --- |
| steady_120 | 1.000 | 1.000 | 0.918 | 6.2 |
| steady_90 | 1.000 | 1.000 | 0.920 | 6.1 |
| steady_140 | 0.658 | 0.658 | 0.456 | 6.2 |
| slow_70 | 0.966 | 0.966 | 0.922 | 5.9 |
| intro_100 | 1.000 | 1.000 | 0.905 | 6.6 |
| drift_110 | 1.000 | 1.000 | 0.914 | 6.4 |
| swing_125 | 1.000 | 1.000 | 0.911 | 6.6 |
| **mean** | **0.946** | **0.946** | **0.849** | **6.3** |

End-to-end acceptance at 100 and 150 BPM (`04_end_to_end.py`):

| criterion | SPEC target | result |
| --- | --- | --- |
| Beat F-measure | ≥ 0.8 | 0.946 |
| Median abs error | ≤ 70 ms | 6.3 ms |
| Mapping valid (all tracks) | yes | yes |
| Duration error | ≤ 2 % | 0.00 % |
| Newly clipped samples | 0 | 0 |
| Re-tracked grid F | — | 0.994–0.996 |
| Pitch drift | ≤ 1 % | 0.23 % |

## Tests

```bash
python -m unittest discover -s tests -v
```

24 tests covering stereo downmix (including anti-phase preservation), tempo
normalization, mapping invariants, beat matching, WSOLA length/pitch/amplitude,
onset envelope shape, band weighting, and the full interpretation pipeline.

## Scope: which music is eligible

The pipeline assumes a **trackable pulse**. `beatflow.eligibility.assess(env, fps)`
reports `eligible` / `conditional` / `excluded` from periodicity strength, tempo
stability over 8 s windows (robust MAD), and tempo coverage:

| status | genres | why |
| --- | --- | --- |
| eligible | EDM, pop, rock, hip-hop, funk, disco | strong steady pulse |
| conditional | swing jazz, latin, folk, piano solo, slow ballads | pulse exists but weak/drifting; check results |
| excluded | free jazz, ambient, rubato classical, accelerando | no single pulse, or it changes continuously |

Multi-track and multi-channel input: analysis is mono and only the *beat*
signal is downmixed (see `to_mono`); rendering stays at the file's native
sample rate. Channels are summed with per-channel polarity only when a channel
is strongly anti-correlated (< -0.7) with the first, so a stereo mix is never
flipped as a whole.

### Real music: Candombe drumming

35 performances with expert annotations (`07_candombe.py`), ±70 ms window:

| onset envelope | F | median F | F @150 ms | Cemgil | tempo octave | tracks F>0.8 |
| --- | --- | --- | --- | --- | --- | --- |
| full band (baseline) | 0.571 | 0.631 | 0.952 | 0.456 | 0.97 | 8/35 |
| low band (60 Hz, 2 oct) | 0.781 | 0.852 | 0.915 | 0.520 | 0.83 | 23/35 |
| full band picks level, low band tracks | **0.813** | — | — | — | **0.97** | **26/35** |

The two bands are complementary because they see different things: the full
band hears all the drums and so judges the *level* best, while the low band is
dominated by the piano drum that marks the tactus and so places beats best.
Choosing the level on the full band and tracking on the low band beats either
band alone on both F-measure and octave accuracy (`08_two_band.py`).

Real music is much harder than the synthetic set (0.57 vs 0.95). The main cause
is *which instrument carries the pulse*: in Candombe the tactus is marked by
the big piano drum, while chico/repique play denser, brighter patterns that
dominate a full-band onset envelope. The residual error is mostly a half-beat
phase slip between neighbouring drums rather than random jitter: at ±150 ms the
baseline already scores 0.95.

### Real music end-to-end (Candombe → 100 / 120 BPM)

`10_real_end_to_end.py` runs the full pipeline on all 35 Candombe tracks and
checks the SPEC criteria on the *rendered* audio:

| criterion | result | SPEC target |
| --- | --- | --- |
| mapping valid | all tracks | yes |
| duration error | max 1.47 % | ≤ 2 % |
| newly clipped samples | 0 | 0 |
| spectral similarity | 0.998–1.000 | — |
| re-tracked grid F | median 0.87, 21–22/35 above 0.8 | — |

The low tail of the grid F is a phase ambiguity in the *re-tracker* (a few
rendered tracks are re-tracked half a beat off the grid), not a rendering
offset: measuring the rendered beat positions against the target grid gives a
median offset of −4 ms.

### RWC Music Database (cross-genre, 328 tracks)

`11_rwc.py` validates the eligibility tiers on five genres (Popular,
Classical, Jazz, Rock, World):

| genre | n | F (full band) | F (two-band) | eligible / cond. / excluded |
| --- | --- | --- | --- | --- |
| Popular | 100 | 0.822 | 0.780 | 86 / 7 / 7 |
| Rock | 15 | 0.809 | **0.906** | 15 / 0 / 0 |
| World | 102 | 0.622 | 0.654 | 61 / 15 / 26 |
| Jazz | 50 | 0.606 | 0.605 | 21 / 18 / 11 |
| Classical | 61 | 0.557 | 0.573 | 14 / 18 / 29 |

The eligibility classifier is strongly predictive of actual beat-tracking
quality, confirming the scope boundary:

| status | n | mean F | median F | F>0.8 | octave acc |
| --- | --- | --- | --- | --- | --- |
| eligible | 197 | 0.765 | 0.884 | 58 % | 0.74 |
| conditional | 58 | 0.632 | 0.578 | 28 % | 0.53 |
| excluded | 73 | 0.475 | 0.459 | 11 % | 0.25 |

The two-band strategy helps most on drum-driven music (Rock 0.809 → 0.906,
Candombe 0.571 → 0.813, EDM 0.526 → 0.699) and is roughly neutral elsewhere.
The remaining octave accuracy gap on Classical (0.23) shows that the
tapping-range prior does not transfer to rubato repertoire.

### EDM drum set

60 tracks sampled from the EDM drum set (`09_edm_sample.py`), scored against
the annotated tempo grid:

| strategy | tempo octave accuracy | mean F |
| --- | --- | --- |
| full band | 0.63 | 0.526 |
| two-band | 0.63 | **0.699** |
| level recommendation | **0.82** | — |

The octave errors were not phase drift but a scoring bias: mean onset
strength at the beats always favors the slower level (half as many beats,
each at least as strong), so a `log(salience)` term systematically prefers
half tempo. Removing it raised octave accuracy from 0.17 to 0.40 on EDM and
from 0.17 to 0.92 on Candombe; strengthening the tapping-range prior (0.3 →
1.0, cross-validated on both sets) brought EDM to 0.82. Synthetic level
recommendation went from 6/7 to 7/7.

## Limitations

- **Octave errors are a level ambiguity, not a bug to be fixed.** `steady_140`
  is tracked at half tempo by the default pipeline (F 0.658, every other
  reference beat missed). A track periodic at 70 BPM is genuinely also periodic
  at 140 and 280 BPM: the same structure at different granularity. Chopping the
  signal cannot decide which level is "the beat"; that is a musical choice.
  `beatflow.levels` now makes it explicit: it enumerates the levels, scores the
  evidence and recommends one (6/7 correct on the test set; `swing_125` is
  recommended at half tempo), and a listener can override it, after which the
  beat grid and the mapping are re-derived at the chosen level.
- **Synthetic test set only.** Real annotated music is not redistributable, so
  the set is generated: drum patterns, bass, chords. Real recordings (vocals,
  rubato, tempo changes within a track) are not covered.
- **Constant tempo assumption for mapping.** The target grid is rigid; a track
  with strong drift has its per-beat stretch factors spread out
  (e.g. 0.897–0.979 at 120 BPM for `drift_110`), which is exactly the intended
  correction but also means strong local rate changes.
- **Quality is measured by proxies** (pitch stability, duration, clipping,
  grid alignment), not by listening tests.
- No downbeat/meter detection, no real-time processing, no source separation.
