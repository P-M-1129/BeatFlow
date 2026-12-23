"""BeatFlow: beat interpretation, fixed-BPM temporal mapping, audio transformation."""

__version__ = "0.1.0"

from .io_audio import load_audio, save_audio, to_mono
from .onset import onset_envelope
from .tempo import estimate_tempo, normalize_bpm
from .tracker import track_beats
from .interpret import analyze_beats, refine_beats, clean_beats
from .mapping import map_to_fixed_bpm, mapping_table, validate_mapping
from .levels import (
    rhythm_levels,
    level_evidence,
    recommend_level,
    track_at_level,
    analyze_two_band,
)
from .eligibility import assess, classify, pulse_diagnostics
from .transform import stretch_to_fixed_bpm, wsola, wsola_warp, render_fixed_bpm
from .evaluate import match_beats, beat_metrics, evaluate_dataset

__all__ = [
    "load_audio",
    "save_audio",
    "to_mono",
    "onset_envelope",
    "estimate_tempo",
    "normalize_bpm",
    "track_beats",
    "analyze_beats",
    "refine_beats",
    "clean_beats",
    "map_to_fixed_bpm",
    "mapping_table",
    "validate_mapping",
    "rhythm_levels",
    "level_evidence",
    "recommend_level",
    "track_at_level",
    "analyze_two_band",
    "assess",
    "classify",
    "pulse_diagnostics",
    "stretch_to_fixed_bpm",
    "wsola",
    "wsola_warp",
    "render_fixed_bpm",
    "match_beats",
    "beat_metrics",
    "evaluate_dataset",
]
