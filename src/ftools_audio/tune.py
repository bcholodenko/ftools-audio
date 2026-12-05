# SPDX-License-Identifier: GPL-3.0-only
"""Apply an editable tune (JSON) to a DSP CARCFG slot, with safety limits.

Tune file sketch (every section optional; omitted values are left alone)::

    {
      "output_names": 2,
      "both_modes": {
        "levels_db":       {"front_right_tweeter": 1.0},
        "levels_delta_db": {"subwoofer": 3},
        "delay_delta_ms":  {"front_left_door": 2.1, "front_left_tweeter": 2.1},
        "eq": {"5": {"type": "peak", "freq": 80, "q": 2, "gain_db": -3}}
      },
      "modes": {"A": {"delay_units": {"center": 99}}},
      "output_filters": {"3": {"type": "highpass", "freq": 3500, "q": 0.707}},
      "fir_banks": {"2": {"op": "eq", "filters": [{"type": "peak", "freq": 5000, "q": 1.4, "gain_db": 2}]}}
    }

FIR bank operations: ``eq`` (apply peak/shelf filters to the existing FIR,
keeping its latency), ``scale`` (``gain_db``), ``bypass`` (flat, same latency),
``mute`` and ``taps`` (``taps`` list or ``file`` .npy/.csv/.txt).

``eq`` and ``output_filters`` accept either a list (index = position, ``null``
to skip) or a dict keyed by index.  Filter ``type`` is one of
peak/lowshelf/highshelf/lowpass/highpass/flat/mute.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .biquad import Biquad, design, pack_words
from pathlib import Path

import numpy as np

from . import fir as firmod
from .dspamp import (DELAY_UNIT_US, EQ_BANDS_PER_MODE, FIR_LENGTHS, FS, MODES,
                     OUTPUT_FILTER_COUNT, OUTPUT_KEYS, DspTune)

__all__ = ["Limits", "SafetyError", "apply_tune"]


class SafetyError(Exception):
    pass


@dataclass
class Limits:
    max_level_db: float = 12.0          # absolute output gain ceiling
    max_level_increase_db: float = 6.0  # vs the file you started from
    max_boost_db: float = 6.0           # peak/shelf gain ceiling
    min_q: float = 0.2
    max_q: float = 20.0
    min_freq: float = 15.0
    max_freq: float = 20000.0
    tweeter_hp_min_hz: float = 1500.0   # applies to output filter 3
    max_delay_units: int = 630         # highest factory value; larger values muted the output in tests
    # Per-output delay ceilings below the general one. The subwoofer has played
    # at up to 89 units but went silent at 122 in testing (Dec 2026):
    # its delay line is shorter. Raise only after a test shows it plays.
    output_max_delay_units: dict = field(default_factory=lambda: {"subwoofer": 89})
    max_fir_error_db: float = 1.5       # allowed deviation of an FIR "eq" edit from its goal
    raw_max_scale: float = 1.0          # raw table edits may only scale down (attenuate)
    raw_allow_set: bool = False         # writing arbitrary raw values needs --unsafe

    @classmethod
    def unsafe(cls) -> "Limits":
        return cls(max_level_db=24, max_level_increase_db=48, max_boost_db=24, min_q=0.05,
                   max_q=100, min_freq=1, max_freq=21000, tweeter_hp_min_hz=0,
                   max_delay_units=100000, max_fir_error_db=100, raw_max_scale=4.0,
                   raw_allow_set=True, output_max_delay_units={})


def _items(spec, count: int):
    if spec is None:
        return []
    if isinstance(spec, list):
        return [(i, v) for i, v in enumerate(spec) if v is not None]
    return [(int(k), v) for k, v in spec.items() if v is not None]


def _make_filter(spec: dict, lim: Limits, what: str) -> Biquad:
    kind = spec.get("type", "peak")
    if kind == "mute":
        return Biquad(0.0, 0.0, 0.0, 0.0, 0.0)
    if kind == "flat":
        return Biquad.identity()
    if kind == "raw":
        c = spec["coefficients"]
        bq = Biquad(*map(float, c))
    else:
        f = float(spec["freq"])
        q = float(spec.get("q", 0.707))
        g = float(spec.get("gain_db", 0.0))
        if not lim.min_freq <= f <= lim.max_freq:
            raise SafetyError(f"{what}: frequency {f} Hz outside [{lim.min_freq}, {lim.max_freq}]")
        if not lim.min_q <= q <= lim.max_q:
            raise SafetyError(f"{what}: Q {q} outside [{lim.min_q}, {lim.max_q}]")
        if kind in ("peak", "lowshelf", "highshelf") and g > lim.max_boost_db:
            raise SafetyError(f"{what}: boost {g:+.1f} dB exceeds +{lim.max_boost_db} dB")
        bq = design(kind, f, q, g, FS)
    if not bq.is_zero() and not bq.is_stable():
        raise SafetyError(f"{what}: filter is unstable")
    return bq


def _same_filter(a: Biquad, b: Biquad) -> bool:
    return pack_words(a, "b012_na12") == pack_words(b, "b012_na12") or all(
        abs(x - y) < 2.5 / (1 << 24) for x, y in
        zip((a.b0, a.b1, a.b2, a.a1, a.a2), (b.b0, b.b1, b.b2, b.a1, b.a2)))


def apply_tune(dt: DspTune, tune: dict, limits: Limits | None = None) -> list[str]:
    """Apply ``tune`` to ``dt`` in place and return a human-readable change log."""
    lim = limits or Limits()
    log: list[str] = []
    baseline = {(m, o): dt.get_level_db(m, o) for m in MODES for o in OUTPUT_KEYS}

    sections: list[tuple[str, dict]] = []
    if "both_modes" in tune:
        sections += [(m, tune["both_modes"]) for m in MODES]
    for m, sec in (tune.get("modes") or {}).items():
        if m not in MODES:
            raise SafetyError(f"unknown mode {m!r}; use one of {MODES}")
        sections.append((m, sec))

    for m, sec in sections:
        # ---- levels
        wanted: dict[str, float] = {}
        for o, v in (sec.get("levels_db") or {}).items():
            wanted[o] = float(v)
        for o, v in (sec.get("levels_delta_db") or {}).items():
            wanted[o] = wanted.get(o, dt.get_level_db(m, o)) + float(v)
        for o, db in wanted.items():
            if o not in OUTPUT_KEYS:
                raise SafetyError(f"unknown output {o!r}")
            if db > lim.max_level_db:
                raise SafetyError(f"mode {m} {o}: {db:+.1f} dB exceeds +{lim.max_level_db} dB")
            if db - baseline[(m, o)] > lim.max_level_increase_db:
                raise SafetyError(f"mode {m} {o}: raises level by {db - baseline[(m, o)]:.1f} dB "
                                  f"(limit {lim.max_level_increase_db} dB)")
            cur = dt.get_level_db(m, o)
            if not math.isfinite(cur) or abs(cur - db) > 0.005:
                dt.set_level_db(m, o, db)
                log.append(f"mode {m} level {o}: {cur:+.2f} -> {db:+.2f} dB")
        # ---- delays
        dwant: dict[str, int] = {}
        for o, v in (sec.get("delay_units") or {}).items():
            dwant[o] = int(v)
        for o, v in (sec.get("delay_ms") or {}).items():
            dwant[o] = int(round(float(v) * 1000 / DELAY_UNIT_US))
        for key, scale in (("delay_delta_units", 1.0), ("delay_delta_ms", 1000 / DELAY_UNIT_US)):
            for o, v in (sec.get(key) or {}).items():
                dwant[o] = dwant.get(o, dt.get_delay_units(m, o)) + int(round(float(v) * scale))
        for o, u in dwant.items():
            if o not in OUTPUT_KEYS:
                raise SafetyError(f"unknown output {o!r}")
            if not 0 <= u <= lim.max_delay_units:
                raise SafetyError(f"mode {m} {o}: delay {u} outside 0..{lim.max_delay_units} units. "
                                  "The amp mutes an output whose delay is above its range "
                                  "(somewhere between 630 and 754 units), so values above "
                                  "the factory maximum of 630 are refused.")
            omax = lim.output_max_delay_units.get(o)
            if omax is not None and u > omax:
                raise SafetyError(f"mode {m} {o}: delay {u} units is above {omax}, the highest value "
                                  f"known to play on this output (a {o} delay of 122 went silent). "
                                  "Test a higher value with --unsafe and check it still plays.")
            cur = dt.get_delay_units(m, o)
            if cur != u:
                dt.set_delay_units(m, o, u)
                log.append(f"mode {m} delay {o}: {cur} -> {u} units "
                           f"({cur * DELAY_UNIT_US / 1000:.2f} -> {u * DELAY_UNIT_US / 1000:.2f} ms)")
        # ---- main EQ
        for band, spec in _items(sec.get("eq"), EQ_BANDS_PER_MODE):
            if not 0 <= band < EQ_BANDS_PER_MODE:
                raise SafetyError(f"EQ band {band} out of range")
            new = _make_filter(spec, lim, f"mode {m} EQ band {band}")
            if not _same_filter(new, dt.get_eq(m, band)):
                dt.set_eq(m, band, new)
                log.append(f"mode {m} EQ band {band}: {spec}")

    for idx, spec in _items(tune.get("output_filters"), OUTPUT_FILTER_COUNT):
        if not 0 <= idx < OUTPUT_FILTER_COUNT:
            raise SafetyError(f"output filter {idx} out of range")
        if idx == 3 and spec.get("type") == "highpass" and float(spec["freq"]) < lim.tweeter_hp_min_hz:
            raise SafetyError(f"output filter 3 (tweeter high-pass): {spec['freq']} Hz is below "
                              f"{lim.tweeter_hp_min_hz} Hz")
        if idx == 3 and spec.get("type") in ("flat", "mute", "peak", "lowshelf", "highshelf") \
                and lim.tweeter_hp_min_hz > 0:
            raise SafetyError("output filter 3 is the tweeter high-pass; replacing it with a "
                              "non-high-pass filter needs --unsafe")
        new = _make_filter(spec, lim, f"output filter {idx}")
        if not _same_filter(new, dt.get_output_filter(idx)):
            dt.set_output_filter(idx, new)
            log.append(f"output filter {idx}: {spec}")

    for idx, spec in _items(tune.get("fir_banks"), len(FIR_LENGTHS)):
        log.extend(_apply_fir(dt, idx, spec, lim, base_dir=tune.get("_base_dir")))
    for spec in tune.get("raw") or []:
        log.extend(_apply_raw(dt, spec, lim))
    return log


def _apply_raw(dt: DspTune, spec: dict, lim: Limits) -> list[str]:
    """Experimental edits of undecoded tables (slot-relative Q8.24 words).

    By default only scaling *down* (0 <= scale <= 1) is allowed, never inside
    a decoded region; ``values`` (set words directly) needs --unsafe.
    """
    from .dspamp import DECODED_REGIONS, SLOT_SIZE
    off = int(str(spec["offset"]), 0)
    if "values" in spec:
        count = len(spec["values"])
    else:
        count = int(spec["count"])
    end = off + 4 * count
    if off % 4 or off < 0 or end > SLOT_SIZE or count < 1:
        raise SafetyError(f"raw {off:#06x}: must be word-aligned, inside the slot and non-empty")
    for lo, hi, name in DECODED_REGIONS:
        if off < hi and end > lo:
            raise SafetyError(f"raw {off:#06x}-{end:#06x} overlaps the decoded {name} "
                              f"({lo:#06x}-{hi:#06x}); use the regular tune keys for those")
    old = dt.get_raw(off, count)
    if np.isnan(old).any():
        raise SafetyError(f"raw {off:#06x}: range contains unused (0xFFFFFFFF) words")
    if "values" in spec:
        if not lim.raw_allow_set:
            raise SafetyError("raw 'values' writes arbitrary data and needs --unsafe; "
                              "use 'scale' (0..1) for a safe experiment")
        new = np.asarray(spec["values"], float)
        what = "set"
    else:
        f = float(spec["scale"])
        if not 0 <= f <= lim.raw_max_scale:
            raise SafetyError(f"raw {off:#06x}: scale {f} outside 0..{lim.raw_max_scale} "
                              "(only attenuation is allowed without --unsafe)")
        new = old * f
        what = f"scale x{f:g}"
    dt.set_raw(off, new)
    return [f"raw {off:#06x}-{end - 1:#06x} ({count} words): {what}"]


def _load_taps(spec: dict, base_dir) -> np.ndarray:
    if "taps" in spec:
        return np.asarray(spec["taps"], float)
    path = Path(spec["file"])
    if base_dir and not path.is_absolute():
        path = Path(base_dir) / path
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(float).ravel()
    return np.loadtxt(path, delimiter="," if path.suffix.lower() == ".csv" else None).astype(float).ravel()


def _apply_fir(dt: DspTune, idx: int, spec: dict, lim: Limits, base_dir=None) -> list[str]:
    if not 0 <= idx < len(FIR_LENGTHS):
        raise SafetyError(f"FIR bank {idx} out of range")
    old = dt.get_fir(idx)
    op = spec.get("op")
    note = ""
    if op == "bypass":
        new = firmod.bypass_like(old)
    elif op == "mute":
        new = np.zeros_like(old)
    elif op == "scale":
        g = float(spec["gain_db"])
        if g > lim.max_boost_db:
            raise SafetyError(f"FIR bank {idx}: scale {g:+.1f} dB exceeds +{lim.max_boost_db} dB")
        new = old * 10 ** (g / 20)
    elif op == "eq":
        filters = [_make_filter(f, lim, f"FIR bank {idx} eq") for f in spec.get("filters", [])]
        curve = firmod.eq_curve(filters)
        new, method = firmod.apply_eq(old, curve)
        f, H = firmod.spectrum(old)
        fmin = max(150.0, 4 * FS / len(old))
        err = firmod.design_error_db(new, np.abs(H) * 10 ** (curve / 20), fmin)
        if err > lim.max_fir_error_db:
            raise SafetyError(f"FIR bank {idx}: achieved response is off by {err:.1f} dB above "
                              f"{fmin:.0f} Hz (limit {lim.max_fir_error_db} dB). The bank is too "
                              f"short for this EQ; use a biquad band instead")
        note = f" [{method}, max error {err:.2f} dB above {fmin:.0f} Hz]"
    elif op == "taps":
        new = _load_taps(spec, base_dir)
        if new.shape != old.shape:
            raise SafetyError(f"FIR bank {idx}: need {len(old)} taps, got {new.size}")
    else:
        raise SafetyError(f"FIR bank {idx}: unknown op {op!r} (eq/scale/bypass/mute/taps)")
    if np.abs(new).max() >= 127:
        raise SafetyError(f"FIR bank {idx}: tap values out of Q8.24 range")
    if op not in ("mute",):
        old_max = firmod.analyze(old).max_gain_db if old.any() else 0.0
        new_max = firmod.analyze(new).max_gain_db
        if new_max > lim.max_level_db or new_max - old_max > lim.max_boost_db:
            raise SafetyError(f"FIR bank {idx}: peak gain {new_max:+.1f} dB (was {old_max:+.1f} dB) "
                              f"exceeds the limits")
    if np.array_equal(np.round(new * (1 << 24)), np.round(old * (1 << 24))):
        return []
    dt.set_fir(idx, new)
    return [f"FIR bank {idx}: {op} {spec}{note}"]
