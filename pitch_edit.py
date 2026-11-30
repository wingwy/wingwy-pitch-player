# -*- coding: utf-8 -*-
"""Non-destructive edits on the PCH frame grid, and deliberate export of the result."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, floor

import numpy as np

from harmony_gate import filter_harmony
from song_overview import FIRST_NOTE, LAST_NOTE

HISTORY_LIMIT = 20


def _equal(a, b):
    return (a == b) | (np.isnan(a) & np.isnan(b))


def _box(corner_a, corner_b, length):
    (x0, y0), (x1, y1) = corner_a, corner_b
    low, high = sorted((y0, y1))
    start = max(0, ceil(min(x0, x1) - 1e-8))
    stop = min(length, floor(max(x0, x1) + 1e-8) + 1)
    return np.arange(start, stop), low, high


@dataclass(frozen=True, slots=True)
class _Snapshot:
    tracks: tuple
    authored: tuple
    revision: int


@dataclass(frozen=True, slots=True)
class _Delta:
    track: int
    index: np.ndarray
    before: np.ndarray
    authored: np.ndarray
    after: np.ndarray


@dataclass(frozen=True, slots=True)
class _Action:
    before: int
    after: int
    deltas: tuple[_Delta, ...]


class PitchEdits:
    """Each operation is atomic; later operations may revisit the same frame."""

    def __init__(self, record):
        self.tracks = tuple(np.array(a, dtype=float, copy=True) if a is not None else None
                            for a in (record.lead, record.harmony))
        self.authored = tuple(np.zeros(a.size, dtype=bool) if a is not None else None for a in self.tracks)
        self.undo_stack: list[_Action] = []
        self.redo_stack: list[_Action] = []
        self.revision = self.saved_revision = self._serial = 0

    @property
    def dirty(self):
        return self.revision != self.saved_revision

    def snapshot(self):
        def copy(tracks):
            return tuple(a.copy() if a is not None else None for a in tracks)
        return _Snapshot(copy(self.tracks), copy(self.authored), self.revision)

    def _apply(self, action, forward):
        for d in action.deltas:
            self.tracks[d.track][d.index] = d.after if forward else d.before
            self.authored[d.track][d.index] = True if forward else d.authored
        self.revision = action.after if forward else action.before

    def _commit(self, *updates):
        deltas = []
        for k, index, values in updates:
            track, authored = self.tracks[k], self.authored[k]
            old, was = track[index], authored[index]
            # An intentional pencil stroke at the original pitch is still a correction:
            # the old audio-derived leakage/level evidence doesn't overrule it.
            change = ~_equal(old, values) | (~was & np.isfinite(values))
            if change.any():
                deltas.append(_Delta(k, index[change], old[change], was[change], values[change]))
        if not deltas:
            return False
        self._serial += 1
        action = _Action(self.revision, self._serial, tuple(deltas))
        self._apply(action, True)
        self.undo_stack.append(action)
        if len(self.undo_stack) > HISTORY_LIMIT:
            del self.undo_stack[0]
        self.redo_stack.clear()
        return True

    def undo(self):
        if not self.undo_stack:
            return False
        action = self.undo_stack.pop()
        self._apply(action, False)
        self.redo_stack.append(action)
        return True

    def redo(self):
        if not self.redo_stack:
            return False
        action = self.redo_stack.pop()
        self._apply(action, True)
        self.undo_stack.append(action)
        return True

    def pencil(self, track, points):
        """Points are (fractional frame, MIDI). Last stroke wins at each frame."""
        data = self.tracks[track]
        if data is None or not data.size or not points:
            return False
        f, pitch = np.asarray(points, dtype=float).T
        f = np.clip(f, 0, data.size - 1)
        idx = np.floor(f + .5).astype(int)
        first, last = int(idx.min()), int(idx.max())
        draft = np.full(last - first + 1, np.nan)
        draft[idx[0] - first] = pitch[0]
        for a, b, fa, fb, ya, yb in zip(idx[:-1], idx[1:], f[:-1], f[1:], pitch[:-1], pitch[1:]):
            if a == b:
                draft[b - first] = yb
                continue
            lo, hi = sorted((a, b))
            x = (np.arange(lo, hi + 1) - fa) / (fb - fa)
            draft[lo - first:hi - first + 1] = ya + np.clip(x, 0., 1.) * (yb - ya)
            draft[a - first], draft[b - first] = ya, yb
        # Time is sampled on the fixed frame grid; pitch itself is not quantized.
        np.clip(draft, FIRST_NOTE, LAST_NOTE, out=draft)
        use = np.flatnonzero(np.isfinite(draft))
        return self._commit((track, first + use, draft[use]))

    def erase(self, track, corner_a, corner_b):
        """Erase the chosen track's points inside the time/pitch rectangle."""
        data = self.tracks[track]
        if data is None:
            return False
        idx, low, high = _box(corner_a, corner_b, data.size)
        midi = data[idx]
        idx = idx[(midi >= low) & (midi <= high)]
        return self._commit((track, idx, np.full(idx.size, np.nan)))

    def swap(self, corner_a, corner_b):
        """Exchange selected points. Never displace a different pitch outside the box."""
        lead, harmony = self.tracks
        if harmony is None:
            return False, 0
        idx, low, high = _box(corner_a, corner_b, lead.size)
        a, b = lead[idx], harmony[idx]
        in_a = (a >= low) & (a <= high)
        in_b = (b >= low) & (b <= high)
        safe = (in_a & (in_b | np.isnan(b))) | (in_b & np.isnan(a))
        blocked = int(np.count_nonzero((in_a | in_b) & ~safe))
        safe &= ~_equal(a, b)
        return self._commit((0, idx[safe], b[safe]), (1, idx[safe], a[safe])), blocked


def working_tracks(record, edits):
    return edits.tracks if edits is not None else (record.lead, record.harmony)


def manual_mask(edits, track):
    return None if edits is None or not edits.revision else edits.authored[track]


def harmony_at_level(record, edits, setting):
    harmony = working_tracks(record, edits)[1]
    if harmony is None or record.levels is None or setting == "不过滤":
        return harmony
    filtered = filter_harmony(harmony, *record.levels, setting)
    authored = manual_mask(edits, 1)
    if authored is not None:
        filtered[authored] = harmony[authored]
    return filtered


def applicable_suspects(mask, edits):
    authored = manual_mask(edits, 1)
    return mask if mask is None or authored is None else mask & ~authored


def harmony_without_suspects(harmony, suspect, edits):
    if harmony is None or suspect is None:
        return harmony
    reject = applicable_suspects(suspect, edits)
    return np.where(reject, np.nan, harmony) if reject.any() else harmony


def export_record(record, edits, *, suspect=None):
    """Export measured F0 and manual edits, without display or note-duration processing.

    Explicitly requested suspect removal is independent of the display filters.
    Source-stem meters are not exported: they don't describe hand-corrected pitches.
    """
    lead, harmony = working_tracks(record, edits)
    harmony = harmony_without_suspects(harmony, suspect, edits)
    return replace(record, lead=lead, harmony=harmony, levels=None,
                   suspects_filtered=record.suspects_filtered or (harmony is not None and suspect is not None))
