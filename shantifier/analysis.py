"""Stage 3: analyse the stems - beat grid, key, and the vocal melody as notes."""

from __future__ import annotations

import os
from pathlib import Path

import librosa
import numpy as np
import scipy.ndimage

from .types import Analysis, Note
from .util import log, read_audio

SR = 22050
HOP = 256

# Krumhansl-Kessler key profiles.
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def analyse(vocals_wav: Path, accomp_wav: Path) -> Analysis:
    voc, _ = read_audio(vocals_wav, sr=SR, mono=True)
    acc, _ = read_audio(accomp_wav, sr=SR, mono=True)
    voc, acc = voc[:, 0], acc[:, 0]
    n = max(len(voc), len(acc))
    voc = np.pad(voc, (0, n - len(voc)))
    acc = np.pad(acc, (0, n - len(acc)))
    mix = voc + acc
    duration = n / SR

    log("Tracking the beat")
    tempo, beat_times = track_beats(mix, acc)

    log("Finding the key")
    chroma = librosa.feature.chroma_cqt(y=acc if np.abs(acc).max() > 1e-4 else mix, sr=SR, hop_length=HOP)
    tonic, is_major, conf = estimate_key(chroma.sum(axis=1))
    beat_chroma = chroma_per_beat(chroma, beat_times, duration)
    meter, phase = bar_structure(acc if np.abs(acc).max() > 1e-4 else mix, beat_times, beat_chroma)

    log("Extracting the vocal melody")
    notes, tuning = extract_melody(voc)
    # Weigh the melody into the key decision: it is what listeners latch onto.
    if notes:
        hist = np.zeros(12)
        for nt in notes:
            hist[nt.pitch % 12] += nt.duration
        acc_hist = chroma.sum(axis=1)
        combined = acc_hist / (acc_hist.sum() + 1e-9) + hist / (hist.sum() + 1e-9)
        tonic, is_major, conf = estimate_key(combined)

    log(
        f"Tempo {tempo:.1f} BPM in {meter}/4, key {_PC[tonic]} {'major' if is_major else 'minor'} "
        f"(confidence {conf:.2f}), {len(notes)} melody notes"
    )
    return Analysis(
        sample_rate=SR,
        duration=duration,
        tempo=float(tempo),
        beat_times=[float(t) for t in beat_times],
        downbeat_phase=int(phase),
        beats_per_bar=int(meter),
        tonic=int(tonic),
        is_major=bool(is_major),
        key_confidence=float(conf),
        tuning=float(tuning),
        notes=notes,
        beat_chroma=beat_chroma,
    )


_PC = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def pc_name(pc: int) -> str:
    return _PC[pc % 12]


def track_beats(mix: np.ndarray, acc: np.ndarray) -> tuple[float, np.ndarray]:
    """Beat times in seconds covering the whole clip (extrapolated at the ends)."""
    src = acc if np.abs(acc).max() > 1e-4 else mix
    env = librosa.onset.onset_strength(y=src, sr=SR, hop_length=HOP)
    tempo, frames = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=HOP, units="frames")
    tempo = float(np.atleast_1d(tempo)[0])
    times = librosa.frames_to_time(frames, sr=SR, hop_length=HOP)
    duration = len(mix) / SR
    if len(times) < 4 or tempo <= 0:
        tempo = tempo if tempo > 0 else 100.0
        period = 60.0 / tempo
        times = np.arange(0.0, duration, period)
    else:
        # Fold extreme tempi into a singable range; the grid stays the same
        # beats, we only adjust how many we keep.
        if tempo > 170:
            times = times[::2]
            tempo /= 2
        period = float(np.median(np.diff(times)))
        tempo = 60.0 / period
        # Extend the grid to cover pickups before the first beat and the tail.
        head = np.arange(times[0] - period, -period, -period)[::-1]
        tail = np.arange(times[-1] + period, duration + period, period)
        times = np.concatenate([head, times, tail])
    return tempo, np.asarray(times, dtype=float)


def bar_structure(
    acc: np.ndarray, beat_times: np.ndarray, beat_chroma: list[list[float]] | None = None
) -> tuple[int, int]:
    """Beats per bar (4, or 3 for waltz time) and which early beat is beat 1.

    Evidence: kick-drum/bass hits (low band), no snare (backbeats land on 2
    and 4), and chord changes (harmony usually moves on the bar line).
    """
    if len(beat_times) < 12:
        return 4, 0
    frames = np.clip(librosa.time_to_frames(beat_times, sr=SR, hop_length=HOP), 0, None)

    S = np.abs(librosa.stft(acc, n_fft=2048, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)

    def band_env(fmin: float, fmax: float) -> np.ndarray:
        sel = (freqs >= fmin) & (freqs < fmax)
        e = librosa.power_to_db(S[sel].sum(axis=0) + 1e-10)
        on = np.maximum(0.0, np.diff(e, prepend=e[0]))
        # Peak of the onset curve within ~45 ms of each beat.
        on = scipy.ndimage.maximum_filter1d(on, size=9)
        return on[np.clip(frames, 0, len(on) - 1)]

    def z(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        return (v - v.mean()) / (v.std() + 1e-9)

    low = z(band_env(30, 150))
    snare = z(band_env(1500, 5000))
    score = low - 0.5 * snare
    if beat_chroma:
        c = np.asarray(beat_chroma, dtype=float)
        c = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
        nov = np.r_[0.0, 1.0 - np.sum(c[1:] * c[:-1], axis=1)]
        n = min(len(nov), len(score))
        score = score[:n] + z(nov[:n])
    def contrast(m: int) -> tuple[float, int]:
        means = [score[p::m].mean() for p in range(m)]
        return float(max(means) - np.mean(means)), int(np.argmax(means))

    c4, p4 = contrast(4)
    c3, p3 = contrast(3)
    # Waltz time only when it clearly explains the accents better.
    if c3 > 1.3 * c4 and c3 > 0.25:
        return 3, p3
    return 4, p4


def estimate_key(chroma_sum: np.ndarray) -> tuple[int, bool, float]:
    c = np.asarray(chroma_sum, dtype=float)
    if c.sum() <= 0:
        return 0, True, 0.0
    scores = []
    for tonic in range(12):
        for major, prof in ((True, _MAJOR), (False, _MINOR)):
            r = np.corrcoef(c, np.roll(prof, tonic))[0, 1]
            scores.append((r, tonic, major))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    return best[1], best[2], float(best[0] - second[0])


# pYIN's own voicing decision, gated by loudness, finds the sung notes; its
# probability is low on rough, breathy or reverberant pop vocals (under 0.3
# for most frames of a typical rock vocal), so a high bar here drops most of
# the tune and leaves a line on one or two notes. A low bar only removes
# frames pYIN itself was unsure of.
VOICED_PROB = float(os.environ.get("SHANTIFIER_VOICED_PROB", "0.0"))


def extract_melody(voc: np.ndarray) -> tuple[list[Note], float]:
    """Monophonic pitch tracking (pYIN) on the vocal stem, segmented into notes."""
    if np.abs(voc).max() < 1e-4:
        return [], 0.0
    f0, voiced, prob = librosa.pyin(
        voc,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C6"),
        sr=SR,
        frame_length=2048,
        hop_length=HOP,
    )
    rms = librosa.feature.rms(y=voc, frame_length=2048, hop_length=HOP)[0]
    rms = np.pad(rms, (0, max(0, len(f0) - len(rms))))[: len(f0)]
    gate = rms > max(1e-4, 0.06 * np.percentile(rms, 95))
    voiced = voiced & gate & (prob > VOICED_PROB)
    midi = np.where(voiced, librosa.hz_to_midi(np.where(voiced, f0, 1.0)), np.nan)
    if np.count_nonzero(voiced) < 10:
        return [], 0.0

    # Global tuning: how far the singer sits from equal temperament.
    frac = midi[voiced] - np.round(midi[voiced])
    tuning = float(np.angle(np.mean(np.exp(2j * np.pi * frac))) / (2 * np.pi))
    midi = midi - tuning

    onset_frames = set(
        librosa.onset.onset_detect(y=voc, sr=SR, hop_length=HOP, backtrack=True, units="frames").tolist()
    )
    return segment_notes(midi, onset_frames, HOP / SR, rms), tuning


def segment_notes(
    midi: np.ndarray, onset_frames: set[int], frame_dur: float, rms: np.ndarray | None = None
) -> list[Note]:
    """Turn a frame-wise pitch curve (NaN = unvoiced) into discrete notes.

    A note ends where the pitch moves to a new semitone and stays there, or
    where the singer re-articulates the same pitch (an onset with a clear
    dip in loudness - vibrato and vowel changes don't count).
    """
    if rms is None:
        rms = np.ones(len(midi))

    def rearticulated(i: int, j: int) -> bool:
        a, b = max(i, j - 5), min(len(rms), j + 2)
        dip = rms[a:b].min()
        before = np.median(rms[i:j]) if j > i else dip
        after = np.median(rms[j : min(len(rms), j + 10)])
        return dip < 0.8 * min(before, after)

    voiced = ~np.isnan(midi)
    filled = np.where(voiced, midi, 0.0)
    # Median smoothing removes vibrato wobble and pitch-tracker blips.
    smooth = scipy.ndimage.median_filter(filled, size=7, mode="nearest")
    rounded = np.where(voiced, np.round(smooth), -1).astype(int)

    min_frames = max(2, int(round(0.07 / frame_dur)))
    notes: list[Note] = []
    i, n = 0, len(rounded)
    while i < n:
        if rounded[i] < 0:
            i += 1
            continue
        j = i + 1
        while j < n and rounded[j] >= 0:
            # Split on a pitch change that holds, or on a vocal onset.
            if j in onset_frames and j - i >= min_frames and rearticulated(i, j):
                break
            if rounded[j] != rounded[i]:
                k = j
                while k < n and rounded[k] == rounded[j]:
                    k += 1
                if k - j >= min_frames:
                    break
                # A short blip: absorb it.
                rounded[j:k] = rounded[i] if k < n and rounded[k] == rounded[i] else rounded[j]
                if rounded[j] != rounded[i]:
                    break
            j += 1
        if j - i >= min_frames:
            seg = smooth[i:j]
            pitch = int(np.round(np.median(seg)))
            notes.append(Note(start=i * frame_dur, end=j * frame_dur, pitch=pitch))
        i = j

    # Merge repeated pitches separated by tiny gaps (breath-less legato).
    merged: list[Note] = []
    for nt in notes:
        if merged and nt.pitch == merged[-1].pitch and nt.start - merged[-1].end < 0.04:
            prev_i = int(round(merged[-1].start / frame_dur))
            start_frame = int(round(nt.start / frame_dur))
            if not rearticulated(prev_i, start_frame):
                merged[-1].end = nt.end
                continue
        merged.append(nt)
    # Velocity from position in phrase is set later; keep a neutral default.
    return [nt for nt in merged if nt.duration >= 0.08]


def chroma_per_beat(chroma: np.ndarray, beat_times: list[float] | np.ndarray, duration: float) -> list[list[float]]:
    bt = np.asarray(beat_times)
    out = []
    frame_times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=SR, hop_length=HOP)
    for k in range(len(bt)):
        a = bt[k]
        b = bt[k + 1] if k + 1 < len(bt) else min(duration, a + (bt[1] - bt[0] if len(bt) > 1 else 0.5))
        mask = (frame_times >= a) & (frame_times < b)
        v = chroma[:, mask].mean(axis=1) if mask.any() else np.zeros(12)
        out.append([float(x) for x in v])
    return out
