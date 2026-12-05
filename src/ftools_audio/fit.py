"""Fit a per-speaker correction from solo recordings at several seats.

The result is a short list of peaking filters for the ``eq`` operation on a
FIR bank, which shapes the bank's existing filter and keeps its latency, so
the timing already tuned stays put.

Method (the same rules `seats` uses for the whole system):

1. Each recording of the speaker group alone (``solo``) gives a smoothed,
   mic-corrected response. Each one is aligned to the target over the group's
   band, so only tonal shape counts, not level.
2. A band is corrected only where every position errs the same way and the
   positions agree within ``agree_db``; nothing is boosted where any position
   has a deep dip (a cancellation); deviations narrower than ``min_width_oct``
   are left alone (they are reflections that differ from seat to seat).
3. The correction is smoothed, limited (cuts to ``max_cut_db``, boosts to
   ``max_boost_db``), faded out at the band edges, then approximated with up
   to ``max_filters`` peaking filters.
4. The filters are applied to every recording to predict the error after.
"""
from __future__ import annotations

import numpy as np

from .biquad import design
from .measure import (FS, impulse_response, load_audio, load_mic_cal, mic_correction_db,
                      smoothed_db, target_curve)

FREQS = np.geomspace(20, 20000, 400)


def solo_curves(files, mic_cal=None, freqs=FREQS) -> list[np.ndarray]:
    corr = mic_correction_db(load_mic_cal(mic_cal), freqs) if mic_cal else 0.0
    return [smoothed_db(impulse_response(load_audio(p)), freqs) - corr for p in files]


def _smooth_log(y, freqs, frac=3):
    lf = np.log2(freqs)
    out = np.empty_like(y)
    for i, x in enumerate(lf):
        m = np.abs(lf - x) <= 1 / (2 * frac)
        out[i] = y[m].mean()
    return out


def correction_curve(curves, target_db, band, weights=None, freqs=FREQS, agree_db=4.0,
                     max_cut_db=10.0, max_boost_db=3.0, min_width_oct=1 / 3, dip_db=-6.0):
    lo, hi = band
    inb = (freqs >= lo) & (freqs <= hi)
    w = np.ones(len(curves)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    dev = np.array([c - float(np.mean((c - target_db)[inb])) - target_db for c in curves])
    dev = np.array([_smooth_log(d, freqs) for d in dev])
    wdev = (w[:, None] * dev).sum(axis=0)
    spread = dev.max(0) - dev.min(0)
    same = np.all(dev > 0, axis=0) | np.all(dev < 0, axis=0)
    use = inb & same & (spread < agree_db) & (np.abs(wdev) >= 1.0)
    use &= ~((dev.min(0) <= dip_db) & (wdev < 0))            # never boost into a cancellation
    keep = np.zeros_like(use)                                 # only runs at least min_width_oct wide
    i = 0
    while i < len(use):
        if use[i]:
            j = i
            while j < len(use) and use[j] and np.sign(wdev[j]) == np.sign(wdev[i]):
                j += 1
            if np.log2(freqs[j - 1] / freqs[i]) >= min_width_oct:
                keep[i:j] = True
            i = j
        else:
            i += 1
    corr = np.where(keep, -wdev, 0.0)
    corr = _smooth_log(corr, freqs)
    fade = np.clip(np.minimum(np.log2(freqs / lo), np.log2(hi / freqs)) / 0.5 + 0.0, 0, 1)
    corr = np.clip(corr * fade, -max_cut_db, max_boost_db)
    return corr, {"deviation_db": wdev, "spread_db": spread, "corrected": keep}


def fit_peaks(corr, band, freqs=FREQS, max_filters=6, max_q=4.0, min_gain_db=0.75):
    lo, hi = band
    inb = (freqs >= lo * 1.2) & (freqs <= hi / 1.2)
    resid = corr.copy()
    peaks = []
    for _ in range(max_filters):
        r = np.where(inb, resid, 0.0)
        i = int(np.argmax(np.abs(r)))
        g = float(r[i])
        if abs(g) < min_gain_db:
            break
        half = g / 2
        a = i
        while a > 0 and np.sign(resid[a] - half) == np.sign(g) and inb[a]:
            a -= 1
        b = i
        while b < len(freqs) - 1 and np.sign(resid[b] - half) == np.sign(g) and inb[b]:
            b += 1
        bw = max(np.log2(freqs[b] / freqs[a]), 1 / 6)
        q = float(np.clip(np.sqrt(2 ** bw) / (2 ** bw - 1), 0.5, max_q))
        p = {"type": "peak", "freq": round(float(freqs[i]), 1), "q": round(q, 2), "gain_db": round(g, 1)}
        peaks.append(p)
        resid = resid - design("peak", p["freq"], p["q"], p["gain_db"]).response_db(freqs, FS)
    return peaks


def filters_db(peaks, freqs=FREQS):
    out = np.zeros_like(freqs)
    for p in peaks:
        out += design(p["type"], p["freq"], p["q"], p["gain_db"]).response_db(freqs, FS)
    return out


def fit_group(files, band, target="car", mic_cal=None, weights=None, max_filters=6, **kw) -> dict:
    """Correction filters for one speaker group, with the error before and after per position."""
    tgt = target_curve(FREQS, target)
    curves = solo_curves(files, mic_cal)
    corr, info = correction_curve(curves, tgt, band, weights, **kw)
    peaks = fit_peaks(corr, band, max_filters=max_filters)
    applied = filters_db(peaks)
    inb = (FREQS >= band[0]) & (FREQS <= band[1])

    def err(c):
        d = c - tgt
        d = d - np.mean(d[inb])
        return float(np.sqrt(np.mean(d[inb] ** 2)))

    per = [{"file": str(f), "before_db": round(err(c), 2), "after_db": round(err(c + applied), 2)}
           for f, c in zip(files, curves)]
    w = np.ones(len(files)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    combined = lambda key: round(float(np.sqrt(np.sum(w * np.array([p[key] ** 2 for p in per])))), 2)
    outside = (FREQS < band[0] / 1.5)
    return {"band_hz": list(band), "target": target, "filters": peaks,
            "positions": per, "combined_before_db": combined("before_db"),
            "combined_after_db": combined("after_db"),
            "max_effect_below_band_db": round(float(np.max(np.abs(applied[outside]))) if outside.any() else 0.0, 2),
            "correction_db": corr.round(2).tolist(), "applied_db": applied.round(2).tolist(),
            "freqs_hz": FREQS.round(1).tolist()}
