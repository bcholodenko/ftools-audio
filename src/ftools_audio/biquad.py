# SPDX-License-Identifier: GPL-3.0-only
"""Biquad filter design, Q8.24 fixed point and parameter fitting.

Filters follow the RBJ "Audio EQ Cookbook" formulas.  Coefficients are kept
normalised (a0 = 1) as ``(b0, b1, b2, a1, a2)`` with the transfer function

    H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2)

DSP memory stores the feedback terms negated; the order of the five words
depends on the table (see :data:`LAYOUTS`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Q24_ONE", "to_q24", "from_q24", "Biquad", "design", "FILTER_TYPES",
    "LAYOUTS", "pack_words", "unpack_words", "fit", "FitResult",
]

Q24_ONE = 1 << 24
Q24_MIN = -(1 << 31)
Q24_MAX = (1 << 31) - 1

FILTER_TYPES = ("peak", "lowshelf", "highshelf", "lowpass", "highpass", "flat")

#: word order in memory: names of the 5 stored values
LAYOUTS = {
    # stored: b0, b1, b2, -a1, -a2
    "b012_na12": ("b0", "b1", "b2", "na1", "na2"),
    # stored: b2, b1, b0, -a2, -a1   (reversed, as used in the DSP image area)
    "b210_na21": ("b2", "b1", "b0", "na2", "na1"),
}


def to_q24(x: float) -> int:
    v = int(round(x * Q24_ONE))
    if not Q24_MIN <= v <= Q24_MAX:
        raise ValueError(f"value {x} does not fit in Q8.24")
    return v


def from_q24(v: int) -> float:
    return v / Q24_ONE


@dataclass(frozen=True)
class Biquad:
    b0: float
    b1: float
    b2: float
    a1: float
    a2: float

    @classmethod
    def identity(cls) -> "Biquad":
        return cls(1.0, 0.0, 0.0, 0.0, 0.0)

    def is_identity(self, tol: float = 1e-7) -> bool:
        return all(abs(x - y) <= tol for x, y in
                   zip((self.b0, self.b1, self.b2, self.a1, self.a2), (1, 0, 0, 0, 0)))

    def is_zero(self) -> bool:
        return self.b0 == self.b1 == self.b2 == 0

    def poles(self) -> np.ndarray:
        return np.roots([1.0, self.a1, self.a2])

    def is_stable(self) -> bool:
        return bool(np.all(np.abs(self.poles()) < 1.0))

    def response_db(self, freqs, fs: float) -> np.ndarray:
        z = np.exp(-2j * np.pi * np.asarray(freqs, float) / fs)
        h = (self.b0 + self.b1 * z + self.b2 * z * z) / (1 + self.a1 * z + self.a2 * z * z)
        return 20 * np.log10(np.abs(h) + 1e-30)


def design(kind: str, freq: float = 1000.0, q: float = 0.707, gain_db: float = 0.0,
           fs: float = 44100.0) -> Biquad:
    """Design an RBJ biquad.  ``kind`` is one of :data:`FILTER_TYPES`."""
    if kind == "flat" or (kind in ("peak", "lowshelf", "highshelf") and gain_db == 0):
        return Biquad.identity()
    if not 0 < freq < fs / 2:
        raise ValueError(f"frequency {freq} Hz outside (0, {fs / 2})")
    if q <= 0:
        raise ValueError("Q must be positive")
    A = 10 ** (gain_db / 40)
    w = 2 * math.pi * freq / fs
    c, s = math.cos(w), math.sin(w)
    al = s / (2 * q)
    if kind == "peak":
        b = (1 + al * A, -2 * c, 1 - al * A)
        a = (1 + al / A, -2 * c, 1 - al / A)
    elif kind in ("lowshelf", "highshelf"):
        sq = 2 * math.sqrt(A) * al
        if kind == "lowshelf":
            b = (A * ((A + 1) - (A - 1) * c + sq), 2 * A * ((A - 1) - (A + 1) * c),
                 A * ((A + 1) - (A - 1) * c - sq))
            a = ((A + 1) + (A - 1) * c + sq, -2 * ((A - 1) + (A + 1) * c),
                 (A + 1) + (A - 1) * c - sq)
        else:
            b = (A * ((A + 1) + (A - 1) * c + sq), -2 * A * ((A - 1) + (A + 1) * c),
                 A * ((A + 1) + (A - 1) * c - sq))
            a = ((A + 1) - (A - 1) * c + sq, 2 * ((A - 1) - (A + 1) * c),
                 (A + 1) - (A - 1) * c - sq)
    elif kind == "lowpass":
        b = ((1 - c) / 2, 1 - c, (1 - c) / 2)
        a = (1 + al, -2 * c, 1 - al)
    elif kind == "highpass":
        b = ((1 + c) / 2, -(1 + c), (1 + c) / 2)
        a = (1 + al, -2 * c, 1 - al)
    else:
        raise ValueError(f"unknown filter type {kind!r}")
    a0 = a[0]
    return Biquad(b[0] / a0, b[1] / a0, b[2] / a0, a[1] / a0, a[2] / a0)


def pack_words(bq: Biquad, layout: str) -> list[int]:
    vals = {"b0": bq.b0, "b1": bq.b1, "b2": bq.b2, "na1": -bq.a1, "na2": -bq.a2}
    if bq.is_identity():
        vals = {"b0": 1.0, "b1": 0.0, "b2": 0.0, "na1": 0.0, "na2": 0.0}
    return [to_q24(vals[k]) for k in LAYOUTS[layout]]


def unpack_words(words, layout: str) -> Biquad:
    vals = dict(zip(LAYOUTS[layout], (from_q24(w) for w in words)))
    return Biquad(vals["b0"], vals["b1"], vals["b2"], -vals["na1"], -vals["na2"])


@dataclass
class FitResult:
    kind: str
    freq: float
    q: float
    gain_db: float
    error: float          # max abs coefficient error

    def as_dict(self) -> dict:
        d = {"type": self.kind}
        if self.kind != "flat":
            d.update(freq=round(self.freq, 2), q=round(self.q, 3))
            if self.kind in ("peak", "lowshelf", "highshelf"):
                d["gain_db"] = round(self.gain_db, 2)
        return d


def fit(bq: Biquad, fs: float = 44100.0) -> FitResult | None:
    """Recover (type, freq, Q, gain) from coefficients.

    Returns ``None`` when no cookbook filter matches within 1e-5.
    Needs scipy.
    """
    if bq.is_identity():
        return FitResult("flat", 0.0, 0.0, 0.0, 0.0)
    if not bq.is_stable():
        return None
    from scipy.optimize import least_squares

    target = np.array([bq.b0, bq.b1, bq.b2, bq.a1, bq.a2])
    freqs = np.geomspace(20, fs / 2 * 0.95, 200)
    m = bq.response_db(freqs, fs)
    best: FitResult | None = None
    for kind in ("peak", "lowshelf", "highshelf", "lowpass", "highpass"):
        has_gain = kind in ("peak", "lowshelf", "highshelf")
        for f0 in (freqs[np.argmax(np.abs(m))], 40, 150, 600, 2500, 9000):
            g0 = float(m[np.argmax(np.abs(m))]) if kind == "peak" else float(m[-1] - m[0])

            def err(x):
                g = x[2] if has_gain else 0.0
                try:
                    c = design(kind, math.exp(x[0]), math.exp(x[1]), g, fs)
                except ValueError:
                    return np.full(5, 10.0)
                return np.array([c.b0, c.b1, c.b2, c.a1, c.a2]) - target

            x0 = [math.log(min(max(f0, 10), fs / 2 * 0.9)), math.log(0.7)] + ([g0] if has_gain else [])
            try:
                r = least_squares(err, x0, xtol=1e-14, ftol=1e-15, gtol=1e-15)
            except Exception:
                continue
            e = float(np.abs(r.fun).max())
            if best is None or e < best.error:
                best = FitResult(kind, math.exp(r.x[0]), math.exp(r.x[1]),
                                 float(r.x[2]) if has_gain else 0.0, e)
            if e < 1e-7:
                break
    if best is None or best.error > 1e-5:
        return None
    return best
