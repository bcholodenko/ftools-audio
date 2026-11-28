# SPDX-License-Identifier: GPL-3.0-only
"""FIR filter analysis and redesign for the DSP amplifier's FIR banks.

The banks hold plain Q8.24 taps at 44.1 kHz.  Two kinds appear in factory
tunes:

* **linear phase**: energy centred on the middle tap (latency = half the
  length, e.g. 256 samples = 5.8 ms for 512 taps);
* **minimum phase**: the first tap is the largest (low latency).

Any edit must keep the latency of the filter it replaces, otherwise the
speaker it feeds moves in time relative to the others.  :func:`apply_eq`
therefore modifies an existing bank in place instead of designing a new one,
and :func:`bypass_like` puts a flat impulse at the original latency.

Frequency resolution is limited by length: 512 taps resolve ~86 Hz, 256 taps
~172 Hz.  Bass EQ belongs in the biquad sections, not here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .biquad import Biquad

FS = 44100.0
NFFT = 1 << 15
ANALYSIS_FREQS = (31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)


@dataclass
class FirInfo:
    length: int
    state: str              # zero / impulse / linear-phase / minimum-phase / mixed
    latency_samples: float  # group delay, median over 300 Hz - 8 kHz
    dc_gain_db: float
    max_gain_db: float
    response_db: dict

    def as_dict(self) -> dict:
        return {"taps": self.length, "state": self.state,
                "latency_samples": round(self.latency_samples, 1),
                "latency_ms": round(self.latency_samples / FS * 1000, 3),
                "dc_gain_db": round(self.dc_gain_db, 2),
                "max_gain_db": round(self.max_gain_db, 2),
                "response_db": {str(k): round(v, 2) for k, v in self.response_db.items()}}


def spectrum(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    H = np.fft.rfft(h, NFFT)
    f = np.fft.rfftfreq(NFFT, 1 / FS)
    return f, H


def group_delay(h: np.ndarray, lo: float = 300, hi: float = 8000) -> float:
    f, H = spectrum(h)
    n = np.arange(len(h))
    Hn = np.fft.rfft(h * n, NFFT)
    m = (f >= lo) & (f <= hi) & (np.abs(H) > np.abs(H).max() * 1e-3)
    gd = np.real(Hn[m] / H[m])
    return float(np.median(gd)) if gd.size else 0.0


def classify(h: np.ndarray) -> str:
    if not h.any():
        return "zero"
    nz = np.nonzero(h)[0]
    if len(nz) == 1:
        return "impulse"
    e = h ** 2
    c = np.cumsum(e) / e.sum()
    first10 = c[max(1, len(h) // 10) - 1]
    mid = len(h) // 2
    win = h[mid - len(h) // 4: mid + len(h) // 4]
    sym = np.dot(win, win[::-1]) / np.dot(win, win) if win.any() else 0
    if first10 > 0.8:
        return "minimum-phase"
    if sym > 0.5 or abs(group_delay(h) - (len(h) - 1) / 2) < len(h) * 0.05:
        return "linear-phase"
    return "mixed"


def analyze(h: np.ndarray) -> FirInfo:
    state = classify(h)
    if state == "zero":
        return FirInfo(len(h), state, 0.0, -np.inf, -np.inf, {})
    f, H = spectrum(h)
    mag = 20 * np.log10(np.abs(H) + 1e-12)
    resp = {fc: float(np.interp(fc, f, mag)) for fc in ANALYSIS_FREQS}
    band = (f >= 20) & (f <= 20000)
    lat = float(np.argmax(np.abs(h))) if state == "impulse" else group_delay(h)
    return FirInfo(len(h), state, lat, float(mag[0]), float(mag[band].max()), resp)


# ------------------------------------------------------------------ design
def _minimum_phase_from_mag(mag: np.ndarray, n: int) -> np.ndarray:
    """Minimum-phase impulse response (length n) from a one-sided magnitude."""
    full = np.concatenate([mag, mag[-2:0:-1]])
    logm = np.log(np.maximum(full, 1e-8))
    cep = np.fft.ifft(logm).real
    N = len(cep)
    w = np.zeros(N)
    w[0] = 1
    w[1:N // 2] = 2
    w[N // 2] = 1
    h = np.fft.ifft(np.exp(np.fft.fft(cep * w))).real
    h = h[:n].copy()
    fade = max(8, n // 16)
    h[-fade:] *= np.hanning(2 * fade)[fade:]
    return h


def early_energy(h: np.ndarray) -> float:
    """Fraction of the filter's energy in its first 10 % of taps."""
    e = h ** 2
    return float(np.sum(e[: max(1, len(h) // 10)]) / e.sum()) if e.any() else 0.0


def apply_eq(h: np.ndarray, gain_db_curve: np.ndarray) -> tuple[np.ndarray, str]:
    """Apply a magnitude correction to an existing filter, keeping its timing.

    * Filters whose energy is centred (linear phase and similar): the
      correction is applied with zero phase, so the original phase and latency
      are preserved exactly.
    * Filters whose energy starts at tap 0 (minimum phase): the correction is
      applied as a causal minimum-phase filter (like an analogue/biquad EQ), so
      nothing is pushed before tap 0.

    ``gain_db_curve`` is sampled on ``np.fft.rfftfreq(NFFT, 1/FS)``.
    Returns ``(new_taps, method)``.
    """
    if not h.any():
        raise ValueError("cannot EQ an all-zero (unused) bank; import taps instead")
    f, H = spectrum(h)
    G = 10 ** (np.asarray(gain_db_curve) / 20)
    if early_energy(h) < 0.05:
        return np.fft.irfft(H * G, NFFT)[: len(h)].copy(), "zero-phase"
    g = _minimum_phase_from_mag(G, NFFT // 2)
    return np.fft.irfft(H * np.fft.rfft(g, NFFT), NFFT)[: len(h)].copy(), "minimum-phase"


def eq_curve(filters: list[Biquad]) -> np.ndarray:
    f = np.fft.rfftfreq(NFFT, 1 / FS)
    total = np.zeros_like(f)
    for bq in filters:
        total += bq.response_db(np.maximum(f, 1e-3), FS)
    return total


def bypass_like(h: np.ndarray) -> np.ndarray:
    """A unit impulse at the original filter's latency (flat, same timing)."""
    state = classify(h)
    n = len(h)
    if state == "zero":
        out = np.zeros(n)
        out[0] = 1.0
        return out
    lat = int(round(analyze(h).latency_samples))
    out = np.zeros(n)
    out[min(max(lat, 0), n - 1)] = 1.0
    return out


def design_error_db(achieved: np.ndarray, wanted_mag: np.ndarray, fmin: float) -> float:
    """Max magnitude error (dB) above ``fmin`` between achieved taps and a wanted magnitude."""
    f, H = spectrum(achieved)
    m = (f >= fmin) & (f <= 18000) & (wanted_mag > wanted_mag.max() * 1e-3)
    return float(np.max(np.abs(20 * np.log10(np.abs(H[m]) + 1e-12) - 20 * np.log10(wanted_mag[m]))))
