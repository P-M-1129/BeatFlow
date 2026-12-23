# BeatFlow — One-Page Specification

## Core research questions

1. **Beat interpretation** — How do we infer musically usable beats from audio,
   rather than just detecting transients or computing a number for BPM?
2. **Temporal mapping** — How do we map every original beat onto a fixed-BPM
   timeline, one by one?
3. **Audio transformation** — How do we retime the song according to that
   mapping while preserving pitch and audio quality?

## Definitions

**Beat** = a discrete time (seconds) at which a human would tap their foot,
i.e. an element of the *musical pulse* of a track. A beat sequence has:

- an order (strictly increasing times),
- a period (the local inter-beat interval, from which BPM = 60 / period),
- a phase (where the first beat lands),
- a downbeat structure (which beats start a bar) — optional for mapping.

A beat is *not* an onset. Onsets are energy increases (kick, snare, note
attacks, consonants in vocals); several onsets can fall inside one beat and a
beat may have no onset at all (sustained notes, quiet bars). BeatFlow treats
onset detection only as an intermediate feature, never as the output.

**Fixed BPM** = a target tempo chosen by the user. Every beat of the original
track is placed on a grid whose spacing is `60 / target_bpm` seconds.

## Input

- Audio: any format decodable by `soundfile` (WAV/FLAC/OGG, PCM 16/24/32-bit,
  float) or by `ffmpeg` (MP3, M4A, …). Mono conversion is done internally;
  sample rate is standardized to 22 050 Hz for analysis and kept at the file's
  native rate for rendering.
- Optional reference annotations: a JSON list of beat times (seconds), used
  only for evaluation.

## Output

- Beat times (seconds) + tempo estimate + confidence.
- Mapping table: `(original_time, target_time, beat_index)`.
- Rendered audio at the target tempo, same pitch, plus the target beat grid.

## Fixed BPM range

Target BPM is clamped to **40–240 BPM** (the range in which a beat grid is
musically meaningful for a foot-tap pulse). Detected tempo is normalized into
the same range, with an octave-correction step so that e.g. 65 / 130 / 260 BPM
estimates are reconciled to one choice.

## Acceptance criteria (end-to-end)

- Beat alignment: median absolute error of matched beats ≤ 70 ms against
  reference annotations on the test set; beat F-measure ≥ 0.8 (±70 ms window).
- Mapping: target beat times strictly increasing, spacing constant within
  1e-6 s, monotonic correspondence with original beats.
- Audio: duration within 2 % of `n_beats × 60 / target_bpm` (plus tail),
  measured pitch drift ≤ 1 % on a sustained test tone, and no clipped samples
  introduced by the transformation.

## Non-goals

Real-time processing, downbeat/meter inference, multi-instrument source
separation, and subjective listening-quality scoring (we measure objective
proxies: spectral similarity, pitch stability, artifact energy).
