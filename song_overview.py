# -*- coding: utf-8 -*-
"""Read-only summaries of a complete precise F0 track; never call a model or rewrite a PCH."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, sqrt

import numpy as np

from config import DEFAULT_NOTE_MS, NOTE_NAMES, note_to_midi
from pitch_display import JUMP_ST, contour
from pitch_file import FRAME_SEC

# Match the visible pitch canvas (C0–C8). These are note bins, not pitch classes.
FIRST_NOTE, LAST_NOTE = 12, 108
RATING_VERSION = 10
RATING_LEVELS = "DCBAS"
RATING_LEGEND = "  ·  ".join(
    f"{level} {name} {5+i:.1f}–{(10.0 if level == 'S' else 5.9+i):.1f}"
    for i, (level, name) in enumerate(zip(RATING_LEVELS, ("普通", "较难", "困难", "极难", "挑战")))
)
MIN_RATING_SEC = .50
LOW_TAIL_SEMITONES = 2
LOW_HOLD_FRAMES = 40
LOW_REPEAT_FRAMES = 16
LOW_REPEAT_SPACING = 100
NOTE_SUPPORT_SEC = .11  # Trend smoothing that can retain a 60 ms plateau.
LEAD_SILENCE_DBFS = -70.0  # Absolute near-silence, not the relative harmony gate.
_AUTO = object()


def _profile(low, high, anchors):
    lo, hi = note_to_midi(low), note_to_midi(high)
    notes, scores = zip(*((note_to_midi(n), s) for n, s in anchors))
    return lo, hi, np.interp(np.arange(FIRST_NOTE, LAST_NOTE + 1), notes, scores)


# Intrinsic costs at full exposure, not physiological limits or automatic grade floors.
PROFILES = (
    _profile("E3", "G4", (("A1", 10.), ("C2", 9.20), ("D2", 8.55), ("E2", 7.50), ("F2", 6.70),
                           ("G2", 5.95), ("A2", 5.50), ("B2", 5.25), ("E3", 5.05), ("F3", 5.),
                           ("E4", 5.), ("F#4", 5.60), ("G4", 6.40), ("A4", 8.00), ("B4", 8.65),
                           ("C5", 9.28), ("D5", 9.55), ("E5", 10.))),
    _profile("A3", "C5", (("F2", 10.), ("A2", 9.65), ("B2", 9.30), ("C3", 8.90), ("D3", 7.60),
                           ("E3", 6.35), ("F3", 6.00), ("G3", 5.55), ("A3", 5.25), ("A#3", 5.),
                           ("B4", 5.), ("C5", 5.65), ("D5", 6.25), ("E5", 6.90), ("F5", 7.45),
                           ("G5", 8.25), ("A5", 8.90), ("B5", 9.45), ("C6", 9.65), ("E6", 10.))),
)


@dataclass(frozen=True)
class _UpperBand:
    start: int
    targets: tuple[float, ...]  # Reference at full exposure, per semitone from start.
    blend_from: int
    blend_to: int


# Engineering references, not physiological register boundaries. Keep the v8 male calibration.
_MALE_UPPER = _UpperBand(note_to_midi("F4"),
                         (5.75, 6.45, 7.10, 7.75, 8.45, 8.85, 9.20, 9.65, 9.78, 9.89, 9.95, 10.),
                         75, 80)
_FEMALE_UPPER_BASE = _UpperBand(note_to_midi("C5"),
                                (6.20, 6.55, 6.90, 7.30, 7.75, 8.20, 8.65, 9.10, 9.40, 9.70, 9.82, 9.90, 9.95, 9.98, 10.),
                                60, 70)
_FEMALE_HIGH_START = note_to_midi("B4")
_FEMALE_HIGH_TARGETS = (5.75, 6.20, 6.38, 6.55, 6.90, 7.30, 7.75, 8.20,
                        8.72, 9.15, 9.70, 9.82, 9.90, 9.95, 9.98, 10.00)


def note_name(note: int) -> str:
    return f"{NOTE_NAMES[note % 12].replace('#', '♯')}{note // 12 - 1}"


@dataclass(frozen=True)
class NoteTimes:
    counts: tuple[int, ...]
    voiced: int
    lowest: int
    highest: int
    core_span: int

    @property
    def range_text(self) -> str:
        low, high = note_name(self.lowest), note_name(self.highest)
        return low if low == high else f"{low}–{high}"

    def fraction(self, note: int) -> float:
        return self.counts[note - FIRST_NOTE] / self.voiced if FIRST_NOTE <= note <= LAST_NOTE else 0.


@dataclass(frozen=True)
class Difficulty:
    tenths: int
    low_share: float
    high_share: float

    @property
    def value(self) -> float:
        return self.tenths / 10

    @property
    def level(self) -> str:
        # Apply boundaries to the value actually printed in the UI.
        return RATING_LEVELS[min(len(RATING_LEVELS) - 1, (self.tenths - 50) // 10)]

    @property
    def text(self) -> str:
        return f"{self.value:.1f}分（{self.level}）"


@dataclass(frozen=True)
class SongGrade:
    male: Difficulty
    female: Difficulty
    low: int
    high: int

    @property
    def letters(self) -> str:
        return self.male.level + self.female.level

    @property
    def supported_range(self) -> str:
        return note_name(self.low) if self.low == self.high else f"{note_name(self.low)}–{note_name(self.high)}"


@dataclass(frozen=True)
class SongOverview:
    lead: NoteTimes | None
    harmony: NoteTimes | None
    grade: SongGrade | None

    @property
    def male(self) -> Difficulty | None:
        return self.grade.male if self.grade else None

    @property
    def female(self) -> Difficulty | None:
        return self.grade.female if self.grade else None


def _notes(track):
    midi = np.asarray(track, dtype=np.float64)
    valid = (midi >= FIRST_NOTE) & (midi <= LAST_NOTE)
    notes = np.full(midi.shape, -1, dtype=np.int16)   # gaps keep their position
    notes[valid] = np.floor(midi[valid] + .5).astype(np.int16)
    return notes


def _low_rejections(notes):
    """Reject weak note plateaus only in the sparse low tail, not a fixed octave."""
    voiced = notes[notes >= FIRST_NOTE]
    if not voiced.size:
        return np.zeros(notes.shape, dtype=bool)
    q5_index = (voiced.size * 5 + 99) // 100 - 1
    limit = int(np.partition(voiced, q5_index)[q5_index]) - LOW_TAIL_SEMITONES
    if voiced.min() > limit:
        return np.zeros(notes.shape, dtype=bool)
    cuts = np.r_[0, np.flatnonzero(np.diff(notes)) + 1, notes.size]
    starts, lengths = cuts[:-1], np.diff(cuts)
    pitches = notes[starts]
    reject = []
    for pitch in np.unique(pitches[(pitches >= FIRST_NOTE) & (pitches <= limit)]):
        runs = pitches == pitch
        size = lengths[runs]
        if size.max() >= LOW_HOLD_FRAMES:
            continue
        times = starts[runs][size >= LOW_REPEAT_FRAMES]
        size = size[size >= LOW_REPEAT_FRAMES]
        # Keep isolated low notes if there are independent, sustained occurrences.
        # Do not count adjacent fragments of the same slide as several repetitions.
        if times.size >= 2:
            earlier = np.searchsorted(times, times - LOW_REPEAT_SPACING, side="right") - 1
            eligible = earlier >= 0
            if np.any(size[eligible] + np.maximum.accumulate(size)[earlier[eligible]] >= LOW_HOLD_FRAMES):
                continue
        reject.append(pitch)
    return np.isin(notes, reject)


def _spans(labels):
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, labels.size]
    return edges[:-1], edges[1:]


def lead_for_rating(record, lead=None, *, authored=None):
    """Use aligned lead RMS if present. A PCH without meters has no level evidence."""
    lead = record.lead if lead is None else lead
    if record.levels is None:
        return lead
    quiet = record.levels[0] < LEAD_SILENCE_DBFS
    if authored is not None:
        quiet &= ~authored
    return np.where(quiet, np.nan, lead) if quiet.any() else lead


@dataclass(frozen=True)
class PreparedTrack:
    trend: np.ndarray
    notes: np.ndarray
    minimum_ms: int
    authored: np.ndarray | None = None

    def view(self, raw, style, frame_sec=FRAME_SEC):
        if style == "趋势":
            return self.trend
        if style == "原始" and not self.minimum_ms:
            return raw  # An explicit way to inspect the unmodified F0.
        masked = np.where(self.notes >= FIRST_NOTE, raw, np.nan)
        display = contour(masked, style, frame_sec, max_support_sec=NOTE_SUPPORT_SEC)
        return display if self.authored is None else np.where(self.authored, masked, display)


def prepare_track(track, minimum_ms=DEFAULT_NOTE_MS, *, guard_low=True, frame_sec=FRAME_SEC, authored=None):
    """Make one time-aligned note mask shared by precise plots, distribution and scores."""
    raw = np.asarray(track, dtype=float)
    bins = _notes(raw)
    valid = bins >= FIRST_NOTE
    if guard_low:
        reject = _low_rejections(bins)
        valid &= ~(reject if authored is None else reject & ~authored)
    source = np.where(valid, raw, np.nan)
    trend = contour(source, "趋势", frame_sec, max_support_sec=NOTE_SUPPORT_SEC)
    if authored is not None:
        trend[authored] = source[authored]
    if minimum_ms:
        # If the smoother swallowed a brief pitch jump, don't show that jump
        # in Raw or use its frames to lengthen the surrounding note.
        trend = np.where(np.abs(trend-source) >= JUMP_ST, np.nan, trend)
    notes = _notes(trend)
    if notes.size:
        starts, stops = _spans(notes)
        for left, right in zip(starts[1:-1], stops[1:-1]):
            pitch, previous = notes[left], notes[left-1]
            # A shallow crossing of the rounding boundary that returns to the same
            # pitch is often vibrato. A real jump, silence or full semitone is not bridged.
            if (pitch >= FIRST_NOTE and previous >= FIRST_NOTE and abs(pitch-previous) == 1
                    and (authored is None or not authored[left:right].any())
                    and notes[right] == previous and (right-left)*frame_sec <= .15 + 1e-9
                    and np.max(np.abs(trend[left:right] - previous)) <= .68):
                notes[left:right] = previous
        if minimum_ms:
            frames = ceil(minimum_ms / (1000. * frame_sec) - 1e-8)
            starts, stops = _spans(notes)
            keep = (notes[starts] >= FIRST_NOTE) & (stops-starts >= frames)
            keep_frames = np.repeat(keep, stops-starts)
            if authored is not None:
                # Measure a freehand slide as one continuous phrase; never bridge an erasure.
                edges = np.flatnonzero(np.diff(np.r_[False, authored & (notes >= FIRST_NOTE), False]))
                for left, right in zip(edges[::2], edges[1::2]):
                    if right - left >= frames:
                        keep_frames[left:right] = True
            notes = np.where(keep_frames, notes, -1).astype(np.int16, copy=False)
    return PreparedTrack(np.where(notes >= FIRST_NOTE, trend, np.nan), notes, minimum_ms, authored)


def _note_times(notes) -> NoteTimes | None:
    good = notes[notes >= FIRST_NOTE]
    n = good.size
    if not n:
        return None
    counts = np.bincount(good - FIRST_NOTE, minlength=LAST_NOTE - FIRST_NOTE + 1)
    cdf = np.cumsum(counts)
    q5, q95 = np.searchsorted(cdf, ((n * 5 + 99) // 100, (n * 95 + 99) // 100))
    return NoteTimes(tuple(map(int, counts)), n, int(good.min()), int(good.max()), int(q95 - q5))


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges[1::2] - edges[::2]


def _difficulty(notes, stats, profile) -> Difficulty:
    lo, hi, guide = profile
    voiced = notes >= FIRST_NOTE
    counts = np.asarray(stats.counts)
    costs = guide - 5.
    load = float(counts @ costs) / (5. * stats.voiced)
    peak = 0.
    for i in np.flatnonzero((counts > 0) & (costs > 0)):
        pitch = i + FIRST_NOTE
        mask = voiced & (notes <= pitch) if pitch <= lo else notes >= pitch
        runs = _runs(mask)
        total = int(runs.sum())
        held = int(runs.max(initial=0)) * FRAME_SEC
        seconds = total * FRAME_SEC
        coverage = min(1., total / (.08 * stats.voiced))
        exposure = min(1., max(held / 1.10, seconds / 4., min(1., seconds / 2.) * coverage))
        # A marginal low/high note gets less influence if it rarely occurs.
        # Genuinely extreme notes still matter even at low coverage. Both voice
        # profiles use this same continuous weighting, with no per-grade gates.
        severity = min(1., costs[i] / 4.40) ** 2
        weight = .15 + .85 * max(coverage, severity)
        support = min(1., seconds / .10)
        peak = max(peak, costs[i] * weight * support * (.42 + .58 * sqrt(exposure)))
    spread = max(0., min(1., (stats.core_span - 12) / 12))
    reference = 5. + peak
    value = reference + (10. - reference) * (.25 * sqrt(load) + .05 * spread)
    return Difficulty(max(50, min(100, floor(10. * value + .5))),
                      np.count_nonzero(voiced & (notes <= lo)) / stats.voiced,
                      np.count_nonzero(notes >= hi) / stats.voiced)


def _male_tenths(tenths):
    """Small monotone calibration of existing displayed scores (max +0.2)."""
    if not 60 < tenths < 75:
        return tenths
    # 6.0 -> 6.0, 6.9 -> 7.1, 7.5 -> 7.5. Round only the uplift.
    uplift = 2 * (tenths - 60) / 9 if tenths <= 69 else 2 * (75 - tenths) / 6
    return tenths + floor(uplift + .5)


def _upper_peak(notes, stats, start, targets, share, total, *, soften_short=False):
    """Score supported high pitches; silence and notes below each threshold break a hold."""
    def saturation(ratio):
        return sqrt(min(1., ratio))

    high_hold = _runs(notes >= start).max(initial=0) * FRAME_SEC
    tessitura = (.60 * saturation(share / .35) + .25 * saturation(total / 30.)
                 + .15 * saturation(high_hold / 2.))
    peak = 5.
    for note in range(start, stats.highest + 1):
        if not stats.counts[note - FIRST_NOTE]:
            continue
        runs = _runs(notes >= note)
        held, seconds = runs.max(initial=0) * FRAME_SEC, runs.sum() * FRAME_SEC
        supported = .60 * saturation(held / .90) + .40 * saturation(seconds / 2.50)
        confidence = saturation(max(held / .25, seconds / .60)) if soften_short else 1.
        target = targets[min(note - start, len(targets) - 1)]
        peak = max(peak, 5. + (target - 5.) * confidence * (.22 + .64 * supported + .14 * tessitura))
    return peak


def _upper_rating(notes, stats, base, profile):
    total_high = sum(stats.counts[profile.start - FIRST_NOTE:])
    share = total_high / stats.voiced
    if not total_high or base.tenths <= profile.blend_from:
        return Difficulty(base.tenths, base.low_share, share)

    # Blend into the base score rather than adding a fixed high-note bonus.
    peak = _upper_peak(notes, stats, profile.start, profile.targets, share, total_high * FRAME_SEC)
    blend = min(1., (base.tenths - profile.blend_from) / (profile.blend_to - profile.blend_from))
    tenths = floor(base.tenths + blend * max(0., 10. * peak - base.tenths) + .5)
    return Difficulty(min(100, tenths), base.low_share, share)


def _female_upper_rating(notes, stats, base):
    previous = _upper_rating(notes, stats, base, _FEMALE_UPPER_BASE)
    total = sum(stats.counts[_FEMALE_HIGH_START - FIRST_NOTE:]) * FRAME_SEC
    if not total:
        return previous
    share = total / (stats.voiced * FRAME_SEC)
    peak = _upper_peak(notes, stats, _FEMALE_HIGH_START, _FEMALE_HIGH_TARGETS, share, total, soften_short=True)
    tenths = max(previous.tenths, min(100, floor(10. * peak + .5)))
    return Difficulty(tenths, previous.low_share, share)


def _ratings(notes, stats) -> SongGrade | None:
    if stats is None or stats.voiced * FRAME_SEC < MIN_RATING_SEC:
        return None
    male, female = (_difficulty(notes, stats, profile) for profile in PROFILES)
    male = Difficulty(_male_tenths(male.tenths), male.low_share, male.high_share)
    male = _upper_rating(notes, stats, male, _MALE_UPPER)
    female = _female_upper_rating(notes, stats, female)
    return SongGrade(male, female, stats.lowest, stats.highest)


def rate_melody(lead, *, minimum_ms=DEFAULT_NOTE_MS) -> SongGrade | None:
    notes = (lead if isinstance(lead, PreparedTrack) else prepare_track(lead, minimum_ms)).notes
    return _ratings(notes, _note_times(notes))


def summarize(lead, harmony=None, *, grade=_AUTO, minimum_ms=DEFAULT_NOTE_MS) -> SongOverview:
    notes = (lead if isinstance(lead, PreparedTrack) else prepare_track(lead, minimum_ms)).notes
    primary = _note_times(notes)
    secondary = None
    if harmony is not None:
        other = harmony if isinstance(harmony, PreparedTrack) else prepare_track(harmony, minimum_ms, guard_low=False)
        secondary = _note_times(other.notes)
    return SongOverview(primary, secondary, _ratings(notes, primary) if grade is _AUTO else grade)
