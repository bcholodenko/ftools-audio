# SPDX-License-Identifier: GPL-3.0-only
"""In-car measurement: test signals, sweep deconvolution and analysis.

Workflow: play the generated tracks over USB, record them at the listening
position (a phone in a lossless recording mode works; a calibrated USB mic is
better), then analyse.  Each sweep track contains a 1 kHz beep followed by
three identical exponential sweeps 13 s apart; they are deconvolved with the
Farina inverse filter and averaged.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

FS = 44100
SWEEP_F1, SWEEP_F2, SWEEP_T = 20.0, 20000.0, 10.0
SWEEP_LEVEL_DBFS = -12.0
SWEEP_PERIOD_S = 13.0
N_SWEEPS = 3

THIRD_OCTAVES = [25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630,
                 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000,
                 12500, 16000]


# ------------------------------------------------------------------ signals
def _sweep() -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(int(SWEEP_T * FS)) / FS
    L = SWEEP_T / np.log(SWEEP_F2 / SWEEP_F1)
    x = np.sin(2 * np.pi * SWEEP_F1 * L * (np.exp(t / L) - 1))
    fade = int(0.05 * FS)
    x[:fade] *= np.linspace(0, 1, fade)
    x[-fade:] *= np.linspace(1, 0, fade)
    inverse = x[::-1] * np.exp(-t / L)
    return x, inverse


def generate_signals(outdir: str | Path) -> list[Path]:
    """Write CarCal_1_both / 2_left / 3_right sweeps and 4_pinknoise as 16-bit WAV."""
    from scipy.io import wavfile

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    amp = 10 ** (SWEEP_LEVEL_DBFS / 20)
    sw, _ = _sweep()
    sw *= amp
    t = np.arange(int(0.5 * FS)) / FS
    beep = amp * np.sin(2 * np.pi * 1000 * t)
    beep[:200] *= np.linspace(0, 1, 200)
    beep[-200:] *= np.linspace(1, 0, 200)

    def sil(s):
        return np.zeros(int(s * FS))

    parts = [sil(2), beep, sil(2)]
    for _ in range(N_SWEEPS):
        parts += [sw, sil(SWEEP_PERIOD_S - SWEEP_T)]
    mono = np.concatenate(parts)
    files = []
    for name, chans in (("1_both", (0, 1)), ("2_left", (0,)), ("3_right", (1,))):
        st = np.zeros((len(mono), 2))
        for c in chans:
            st[:, c] = mono
        p = outdir / f"CarCal_{name}.wav"
        wavfile.write(p, FS, (st * 32767).astype(np.int16))
        files.append(p)
    # left sweep then right sweep in one track: a shared clock for L/R timing
    lr = [sil(2), beep, sil(2)]
    for _ in range(N_SWEEPS):
        for ch in (0, 1):
            seg = np.zeros((len(sw) + int((SWEEP_PERIOD_S - SWEEP_T) * FS), 2))
            seg[:len(sw), ch] = sw
            lr.append(seg)
    lr_st = np.concatenate([x if x.ndim == 2 else np.column_stack([x, x]) for x in lr])
    p = outdir / "CarCal_5_left_then_right.wav"
    wavfile.write(p, FS, (lr_st * 32767).astype(np.int16))
    files.append(p)
    rng = np.random.default_rng(1)
    n = 30 * FS
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    X[1:] /= np.sqrt(f[1:])
    X[(f < 20) | (f > 20000)] = 0
    pink = np.fft.irfft(X, n)
    pink *= 10 ** (-18 / 20) / np.sqrt(np.mean(pink ** 2))
    p = outdir / "CarCal_4_pinknoise.wav"
    wavfile.write(p, FS, (np.column_stack([pink, pink]) * 32767).astype(np.int16))
    files.append(p)
    return files


# --------------------------------------------------------------- loading
def load_audio(path: str | Path) -> np.ndarray:
    """Load any audio file as mono float at 44.1 kHz (non-WAV needs ffmpeg)."""
    path = Path(path)
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    if path.suffix.lower() != ".wav":
        if not shutil.which("ffmpeg"):
            raise RuntimeError(f"{path.name}: install ffmpeg or convert to WAV first")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "a.wav"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-ac", "1",
                            "-ar", str(FS), "-c:a", "pcm_f32le", str(out)], check=True)
            return load_audio(out)
    sr, x = wavfile.read(path)
    x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != FS:
        g = np.gcd(int(sr), FS)
        x = resample_poly(x, FS // g, int(sr) // g)
    return x


# ------------------------------------------------------------- analysis
def impulse_response(rec: np.ndarray, pre_s: float = 0.05, post_s: float = 0.3) -> np.ndarray:
    """Deconvolve a recording of a sweep track; returns the averaged IR.

    The main peak sits at index ``int(pre_s * FS)``.
    """
    from scipy.signal import fftconvolve

    _, inv = _sweep()
    y = fftconvolve(rec, inv, mode="full")
    # locate the sweeps: the three largest peaks at least 5 s apart
    e = np.abs(y).copy()
    peaks = []
    for _ in range(N_SWEEPS):
        i = int(e.argmax())
        peaks.append(i)
        e[max(0, i - 5 * FS):i + 5 * FS] = 0
    peaks.sort()
    pre, post = int(pre_s * FS), int(post_s * FS)
    ref_c = peaks[0]
    if ref_c < pre or ref_c + post > len(y):
        raise ValueError("could not find the sweeps in this recording")
    ref = y[ref_c - pre:ref_c + post]
    segs = [ref]
    # align the other sweeps to the first by cross-correlation (not by peak
    # picking, which can jump between two similar arrivals)
    lag_max = int(0.005 * FS)
    for c in peaks[1:]:
        if c - pre - lag_max < 0 or c + post + lag_max > len(y):
            continue
        win = y[c - pre - lag_max:c + post + lag_max]
        xc = np.correlate(win, ref, "valid")
        k = int(xc.argmax()) - lag_max
        segs.append(y[c + k - pre:c + k + post])
    return np.mean(segs, axis=0)


def smoothed_db(h: np.ndarray, freqs, frac: int = 6, window_s: float = 0.25,
                pre_s: float = 0.05) -> np.ndarray:
    """Fractional-octave smoothed magnitude (dB) of an IR, gated to ``window_s``."""
    start = int(pre_s * FS) - int(0.01 * FS)
    seg = h[start:start + int(window_s * FS)].copy()
    tail = int(0.05 * FS)
    seg[-tail:] *= np.hanning(2 * tail)[tail:]
    N = 1 << 16
    P = np.abs(np.fft.rfft(seg, N)) ** 2
    f = np.fft.rfftfreq(N, 1 / FS)
    out = []
    for fc in freqs:
        m = (f >= fc * 2 ** (-1 / (2 * frac))) & (f <= fc * 2 ** (1 / (2 * frac)))
        out.append(10 * np.log10(P[m].mean() + 1e-30))
    return np.array(out)


def power_average_db(curves) -> np.ndarray:
    return 10 * np.log10(np.mean([10 ** (np.asarray(c) / 10) for c in curves], axis=0))


def normalise(curve: np.ndarray, freqs, lo: float = 500, hi: float = 2000) -> np.ndarray:
    freqs = np.asarray(freqs)
    return curve - curve[(freqs >= lo) & (freqs <= hi)].mean()


TARGETS = {
    # bass shelf (dB) with corner, treble tilt (dB/octave above 1 kHz)
    "reference": (4.0, 100.0, -0.7),
    "car": (8.0, 90.0, -1.2),
    "flat": (0.0, 100.0, 0.0),
}


def target_curve(freqs, name: str = "reference") -> np.ndarray:
    bass, corner, tilt = TARGETS[name]
    f = np.asarray(freqs, float)
    t = bass / (1 + (f / corner) ** 2) + np.where(f > 1000, tilt * np.log2(f / 1000), 0)
    return normalise(t, f)


def lr_levels(left: np.ndarray, right: np.ndarray) -> dict:
    """Left-minus-right level per band from separate left-only/right-only IRs.

    Separate recordings do not share a clock, so they cannot give timing;
    use :func:`lr_timing` for that.
    """
    def band(h, lo, hi):
        N = 1 << 15
        H = np.fft.rfft(h, N)
        f = np.fft.rfftfreq(N, 1 / FS)
        m = (f > lo) & (f < hi)
        return 10 * np.log10(np.mean(np.abs(H[m]) ** 2))

    return {"left_minus_right_db": {f"{lo}-{hi}": band(left, lo, hi) - band(right, lo, hi)
                                    for lo, hi in ((60, 200), (200, 1000), (1000, 4000), (4000, 12000))}}


def lr_timing(rec: np.ndarray, band: tuple[float, float] = (1000, 6000)) -> dict:
    """Left/right arrival difference from one recording of CarCal_5_left_then_right.

    Both sides are captured on the same clock, so no template matching is
    needed.  The first-arrival time of each sweep's impulse response is found
    in a band-limited envelope; the clock drift between player and recorder
    is estimated from the spacing of same-side sweeps and removed.
    """
    from scipy.signal import butter, fftconvolve, hilbert, sosfiltfilt

    _, inv = _sweep()
    y = fftconvolve(rec, inv, mode="full")
    sos = butter(4, band, btype="bandpass", fs=FS, output="sos")
    yb = sosfiltfilt(sos, y)
    env = np.abs(hilbert(yb))
    e = env.copy()
    peaks = []
    for _ in range(2 * N_SWEEPS):
        i = int(e.argmax())
        peaks.append(i)
        e[max(0, i - 5 * FS):i + 5 * FS] = 0
    peaks.sort()
    left_pk, right_pk = peaks[0::2], peaks[1::2]

    def first_arrival(c, thr=0.25):
        w = env[c - int(0.02 * FS):c + int(0.01 * FS)]
        return c - int(0.02 * FS) + int(np.argmax(w > w.max() * thr))

    la = np.array([first_arrival(c) for c in left_pk], float)
    ra = np.array([first_arrival(c) for c in right_pk], float)
    # drift: nominal spacing between same-side sweeps is 2 * SWEEP_PERIOD_S
    nominal = 2 * SWEEP_PERIOD_S * FS
    spacing = np.concatenate([np.diff(la), np.diff(ra)])
    scale = float(np.median(spacing) / nominal) if len(spacing) else 1.0
    diffs = (ra - la) - SWEEP_PERIOD_S * FS * scale
    ms = diffs / FS * 1000

    def band_level(c, lo, hi):
        seg = y[c - int(0.01 * FS):c + int(0.24 * FS)]
        N = 1 << 15
        H = np.fft.rfft(seg, N)
        f = np.fft.rfftfreq(N, 1 / FS)
        m = (f > lo) & (f < hi)
        return 10 * np.log10(np.mean(np.abs(H[m]) ** 2))

    bands = ((60, 200), (200, 1000), (1000, 4000), (4000, 12000))
    lvl = {f"{lo}-{hi}": float(np.mean([band_level(l, lo, hi) - band_level(r, lo, hi)
                                         for l, r in zip(left_pk, right_pk)]))
           for lo, hi in bands}
    return {"right_minus_left_ms": float(np.median(ms)), "per_pair_ms": ms.tolist(),
            "clock_drift_ppm": (scale - 1) * 1e6, "left_minus_right_db": lvl}


def suggest_peaks(freqs, measured_db, target_db, n: int = 3, max_boost: float = 3.0,
                  max_cut: float = 9.0, fmin: float = 60, fmax: float = 10000) -> list[dict]:
    """Greedy suggestion of up to ``n`` peaking filters that move measured toward target.

    Boosts are capped at ``max_boost`` (filling deep dips rarely works).  This
    is a starting point, not an optimiser; check results by measuring again.
    """
    from .biquad import design

    freqs = np.asarray(freqs, float)
    err = np.asarray(measured_db) - np.asarray(target_db)
    band = (freqs >= fmin) & (freqs <= fmax)
    out = []
    used = np.zeros_like(freqs, dtype=bool)
    for _ in range(n):
        e = np.where(band & ~used, err, 0)
        i = int(np.argmax(np.abs(e)))
        g = float(np.clip(-e[i], -max_cut, max_boost))
        if abs(g) < 1.0:
            break
        # width: span where the error keeps at least half its sign-matched value
        lo = hi = i
        while lo > 0 and np.sign(e[lo - 1]) == np.sign(e[i]) and abs(e[lo - 1]) > abs(e[i]) / 2:
            lo -= 1
        while hi < len(e) - 1 and np.sign(e[hi + 1]) == np.sign(e[i]) and abs(e[hi + 1]) > abs(e[i]) / 2:
            hi += 1
        bw_oct = max(np.log2(freqs[hi] / freqs[lo]), 1 / 6)
        q = float(np.clip(np.sqrt(2 ** bw_oct) / (2 ** bw_oct - 1), 0.5, 8))
        f0 = float(freqs[i])
        bq = design("peak", f0, q, g)
        err = err + bq.response_db(freqs, FS)
        used |= (freqs > f0 / 2 ** (1 / 2)) & (freqs < f0 * 2 ** (1 / 2))   # don't stack filters
        out.append({"type": "peak", "freq": round(f0), "q": round(q, 2), "gain_db": round(g, 1)})
    return out


def load_mic_cal(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a microphone calibration file (Dayton, miniDSP, REW style).

    Lines holding at least two numbers are read as ``frequency  dB [phase]``;
    headers such as ``"Sens Factor =..."`` or ``*`` comments are skipped.  The
    file gives the microphone's own response, which is subtracted from
    measurements.
    """
    fs, db = [], []
    for line in Path(path).read_text(errors="replace").splitlines():
        parts = line.replace(",", " ").replace(";", " ").split()
        try:
            f, d = float(parts[0]), float(parts[1])
        except (ValueError, IndexError):
            continue
        if f > 0:
            fs.append(f)
            db.append(d)
    if len(fs) < 2:
        raise ValueError(f"{path}: no 'frequency dB' lines found in calibration file")
    order = np.argsort(fs)
    return np.asarray(fs)[order], np.asarray(db)[order]


def mic_correction_db(cal: tuple[np.ndarray, np.ndarray], freqs) -> np.ndarray:
    """Microphone response at ``freqs`` (log-frequency interpolation, edges held)."""
    cf, cd = cal
    return np.interp(np.log10(np.asarray(freqs, float)), np.log10(cf), cd)


def analyze(both_files, left_file=None, right_file=None, target: str = "reference",
            lr_file=None, mic_cal: str | Path | None = None) -> dict:
    freqs = np.geomspace(20, 20000, 400)
    corr = mic_correction_db(load_mic_cal(mic_cal), freqs) if mic_cal else 0.0
    curves, irs = {}, {}
    for p in both_files:
        h = impulse_response(load_audio(p))
        irs[str(p)] = h
        curves[str(p)] = smoothed_db(h, freqs) - corr
    avg = normalise(power_average_db(list(curves.values())), freqs)
    tgt = target_curve(freqs, target)
    result = {
        "target": target,
        "mic_cal": str(mic_cal) if mic_cal else None,
        "third_octave": {str(c): {"measured_db": round(float(np.interp(c, freqs, avg)), 2),
                                  "target_db": round(float(np.interp(c, freqs, tgt)), 2)}
                         for c in THIRD_OCTAVES},
        "suggested_peaks": suggest_peaks(freqs, avg, tgt),
    }
    if left_file and right_file:
        result["left_right"] = lr_levels(impulse_response(load_audio(left_file)),
                                         impulse_response(load_audio(right_file)))
    if lr_file:
        result["lr_timing"] = lr_timing(load_audio(lr_file))
    result["_curves"] = {"freqs": freqs.tolist(), "average_db": avg.tolist(), "target_db": tgt.tolist()}
    return result


def save_json(result: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(result, indent=2))
