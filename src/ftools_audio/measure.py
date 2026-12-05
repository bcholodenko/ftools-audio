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


MARKER_F1, MARKER_F2, MARKER_T = 11000.0, 17000.0, 0.04
MARKER_TO_SWEEP_S = 1.0          # marker start to sweep start


def _marker() -> np.ndarray:
    t = np.arange(int(MARKER_T * FS)) / FS
    k = (MARKER_F2 - MARKER_F1) / MARKER_T
    x = np.sin(2 * np.pi * (MARKER_F1 * t + 0.5 * k * t ** 2))
    return x * np.hanning(len(x))


def generate_signals(outdir: str | Path) -> list[Path]:
    """Write the CarCal test tracks as 16-bit WAV.

    1_both / 2_left / 3_right: sweeps; 4_pinknoise; 5_left_then_right: L/R
    timing; 6_timing: sweeps each preceded by an 11-17 kHz marker chirp, for
    the `timing` analysis.
    """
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
    # timing track: a short 11-17 kHz chirp (only the tweeters play it) a fixed
    # time before each sweep, so recordings of different speaker groups share
    # a clock as long as the tweeters keep playing (solo --reference tweeters)
    mk = _marker() * amp
    tm = [sil(2), beep, sil(1)]
    for _ in range(N_SWEEPS):
        gap = np.zeros(int(MARKER_TO_SWEEP_S * FS) - len(mk))
        tm += [mk, gap, sw, sil(SWEEP_PERIOD_S - SWEEP_T)]
    tmono = np.concatenate(tm)
    p = outdir / "CarCal_6_timing.wav"
    wavfile.write(p, FS, (np.column_stack([tmono, tmono]) * 32767).astype(np.int16))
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
    import warnings
    with warnings.catch_warnings():     # iPhone WAVs carry extra chunks scipy does not need
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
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
    "car": (12.0, 100.0, -1.2),   # in-car preference: ~+11 dB at 30 Hz, about -4 dB at 10 kHz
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
                  max_cut: float = 9.0, fmin: float = 60, fmax: float = 10000,
                  max_q: float = 8.0) -> list[dict]:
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
        q = float(np.clip(np.sqrt(2 ** bw_oct) / (2 ** bw_oct - 1), 0.5, max_q))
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
    # Align to the target by the best overall offset (100 Hz-10 kHz) rather
    # than by the 500 Hz-2 kHz average alone: with a fixed 500-2k reference,
    # a boost or cut inside that range wrongly shifts every other band
    # (seen when predicting an EQ change), so curves from different tunes did not
    # compare fairly.
    fit = (freqs >= 100) & (freqs <= 10000)
    avg = avg - float(np.mean((avg - tgt)[fit]))
    err_band = (freqs >= 25) & (freqs <= 16000)
    result = {
        "target": target,
        "mic_cal": str(mic_cal) if mic_cal else None,
        "third_octave": {str(c): {"measured_db": round(float(np.interp(c, freqs, avg)), 2),
                                  "target_db": round(float(np.interp(c, freqs, tgt)), 2)}
                         for c in THIRD_OCTAVES},
        "suggested_peaks": suggest_peaks(freqs, avg, tgt),
        "rms_error_db": round(float(np.sqrt(np.mean((avg - tgt)[err_band] ** 2))), 2),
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


#: frequency bands used by :func:`polarity_compare` (Hz)
POLARITY_BANDS = ((30, 50), (40, 70), (55, 90), (80, 130), (120, 200), (200, 400),
                  (400, 800), (1000, 3000), (3000, 8000))


def polarity_compare(rec_a: np.ndarray, rec_b: np.ndarray, bands=POLARITY_BANDS,
                     align_band=(2000, 8000), window_ms: float = 120.0) -> dict:
    """Band-by-band polarity comparison of two recordings of the same sweep track.

    Both impulse responses are aligned on ``align_band`` (a range the change
    being tested should not touch), then each band's filtered responses are
    correlated over the first ``window_ms``.  About +1 means that band is
    unchanged, about -1 means it was inverted, and values in between mean the
    band mixes speakers whose relationship changed (or the two recordings were
    not made the same way).
    """
    from scipy.signal import butter, sosfiltfilt, fftconvolve

    def bp(x, lo, hi):
        return sosfiltfilt(butter(4, (lo, hi), btype="band", fs=FS, output="sos"), x)

    a = impulse_response(rec_a)
    b = impulse_response(rec_b)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    ha, hb = bp(a, *align_band), bp(b, *align_band)
    c = fftconvolve(hb, ha[::-1])
    lag = int(np.argmax(np.abs(c))) - (n - 1)
    b = np.roll(b, -lag)
    w = slice(0, min(n, int(window_ms / 1000 * FS)))
    rows = []
    for lo, hi in bands:
        xa, xb = bp(a, lo, hi)[w], bp(b, lo, hi)[w]
        den = float(np.sqrt(np.dot(xa, xa) * np.dot(xb, xb)))
        r = float(np.dot(xa, xb) / den) if den > 0 else 0.0
        verdict = "unchanged" if r >= 0.7 else "inverted" if r <= -0.7 else "mixed / partly changed"
        rows.append({"band_hz": [lo, hi], "correlation": r, "verdict": verdict})
    return {"align_band_hz": list(align_band), "alignment_lag_samples": lag, "bands": rows}


# ------------------------------------------------------------------ pairs
PAIR_BANDS = (25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
              1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000)


def band_levels_db(rec: np.ndarray, bands=PAIR_BANDS, mic_cal=None, nfft: int = 1 << 17) -> np.ndarray:
    """Absolute third-octave levels (dB, arbitrary reference) of one recording.

    Unlike analyze() nothing is normalised, so levels from recordings made at
    the same volume and mic position can be added and compared."""
    h = impulse_response(rec)
    H = np.fft.rfft(h, nfft)
    fr = np.fft.rfftfreq(nfft, 1 / FS)
    db = 20 * np.log10(np.abs(H) + 1e-12)
    if mic_cal is not None:
        db = db - mic_correction_db(mic_cal, np.maximum(fr, 1.0))
    out = []
    for b in bands:
        m = (fr >= b / 2 ** (1 / 6)) & (fr < b * 2 ** (1 / 6))
        out.append(10 * np.log10(np.mean(10 ** (db[m] / 10))))
    return np.array(out)


def pair_from_levels(a_db, b_db, pair_db, bands=PAIR_BANDS, fit=(40, 200),
                     max_delay_ms: float = 6.0, step_ms: float = 0.25) -> dict:
    """How two speaker groups add, from solo A, solo B and both together.

    |P|^2 = |A|^2 + |B|^2 + 2|A||B|cos(phi) gives the phase difference phi
    in each band (its sign cannot be known from levels alone). Then every
    polarity / delay change of B within +-max_delay_ms is tried under both
    sign hypotheses, scoring how smooth and loud the sum is over `fit`.
    """
    f = np.asarray(bands, float)
    a, b, p = (10 ** (np.asarray(x, float) / 20) for x in (a_db, b_db, pair_db))
    power = 10 * np.log10(a ** 2 + b ** 2)
    cos = np.clip((p ** 2 - a ** 2 - b ** 2) / (2 * a * b), -1, 1)
    phi = np.degrees(np.arccos(cos))
    gain = np.asarray(pair_db, float) - power
    # bands where one group is >15 dB louder say nothing about phase
    informative = np.abs(np.asarray(a_db) - np.asarray(b_db)) < 15
    rows = []
    for i, fb in enumerate(f):
        if not informative[i]:
            verdict = "one group dominates"
        elif gain[i] <= -3:
            verdict = "CANCELS"
        elif gain[i] < -1:
            verdict = "partly cancels"
        elif gain[i] >= 1.5:
            verdict = "adds in phase"
        else:
            verdict = "adds"
        rows.append({"band_hz": float(fb), "a_db": round(float(a_db[i]), 1), "b_db": round(float(b_db[i]), 1),
                     "pair_db": round(float(pair_db[i]), 1), "power_sum_db": round(float(power[i]), 1),
                     "gain_vs_power_sum_db": round(float(gain[i]), 1),
                     "phase_deg": round(float(phi[i])) if informative[i] else None, "verdict": verdict})

    m = (f >= fit[0]) & (f <= fit[1]) & informative

    def predict(sign, tau_ms, flip):
        ph = np.radians(sign * phi) + 2 * np.pi * f * tau_ms / 1000 + (np.pi if flip else 0)
        return 20 * np.log10(np.abs(a + b * np.exp(1j * ph)))

    def score(y):
        if m.sum() < 4:
            return np.inf, 0.0, 0.0
        x = np.log(f[m])
        dev = float(np.std(y[m] - np.polyval(np.polyfit(x, y[m], 2), x)))
        mean = float(np.mean(y[m]))
        return dev - 0.3 * mean, dev, mean

    now = predict(1, 0.0, False)
    options = []
    for sign in (1, -1):
        best = None
        for flip in (False, True):
            for tau in np.arange(-max_delay_ms, max_delay_ms + 1e-9, step_ms):
                s, dev, mean = score(predict(sign, tau, flip))
                if best is None or s < best[0]:
                    best = (s, flip, float(tau), dev, mean)
        options.append({"assumes_phase_sign": sign, "invert_b": best[1], "delay_b_ms": round(best[2], 2),
                        "roughness_db": round(best[3], 2), "mean_level_db": round(best[4], 1)})
    _, dev0, mean0 = score(now)
    return {"bands": rows, "fit_hz": list(fit),
            "now": {"roughness_db": round(dev0, 2), "mean_level_db": round(mean0, 1)},
            "options": options}


def pair_analysis(solo_a, solo_b, pair, mic_cal=None, offset_a_db: float = 0.0,
                  offset_b_db: float = 0.0, **kw) -> dict:
    cal = load_mic_cal(mic_cal) if mic_cal else None
    a = band_levels_db(load_audio(solo_a), mic_cal=cal) + offset_a_db
    b = band_levels_db(load_audio(solo_b), mic_cal=cal) + offset_b_db
    p = band_levels_db(load_audio(pair), mic_cal=cal)
    ref = float(p.max())        # report levels relative to the loudest band of the pair
    return pair_from_levels(a - ref, b - ref, p - ref, **kw)


# ------------------------------------------------------------------ seats
def seats_analysis(seats: dict, target: str = "car", mic_cal=None, weights: dict | None = None,
                   agree_db: float = 4.0, spread_split_db: float = 6.0) -> dict:
    """Score a tune at several listening seats and find what EQ can fix for everyone.

    `seats` maps a seat name to one or more recordings of CarCal_1_both made
    around that seat (several positions per seat are power-averaged). Each
    seat's tone is aligned to the target on its own (so a quieter back seat is
    not counted as a tonal error); its loudness relative to the others is
    reported separately.

    For every third-octave band the deviations from the target are combined
    with the seat weights. A band is a fix for everyone when all seats err the
    same way and their spread is under `agree_db`; it is seat-specific when the
    spread is `spread_split_db` or more (EQ there helps one seat and hurts
    another). EQ suggestions use only the agreeing bands.
    """
    if not seats:
        raise ValueError("give at least one seat")
    weights = {k: float((weights or {}).get(k, 1.0)) for k in seats}
    freqs = np.geomspace(20, 20000, 400)
    corr = mic_correction_db(load_mic_cal(mic_cal), freqs) if mic_cal else 0.0
    tgt = target_curve(freqs, target)
    fit = (freqs >= 100) & (freqs <= 10000)
    err_band = (freqs >= 25) & (freqs <= 16000)
    loud_band = (freqs >= 200) & (freqs <= 5000)
    raw, aligned = {}, {}
    for name, files in seats.items():
        curves = [smoothed_db(impulse_response(load_audio(p)), freqs) - corr for p in files]
        c = power_average_db(curves)
        raw[name] = c
        aligned[name] = c - float(np.mean((c - tgt)[fit]))
    names = list(seats)
    w = np.array([weights[n] for n in names]); w = w / w.sum()
    dev = np.array([aligned[n] - tgt for n in names])             # seats x freqs
    wdev = (w[:, None] * dev).sum(axis=0)
    spread = dev.max(axis=0) - dev.min(axis=0)
    same_sign = (np.all(dev > 0, axis=0) | np.all(dev < 0, axis=0))
    mean_loud = float(np.mean([np.mean(raw[n][loud_band]) for n in names]))

    worst = dev.min(axis=0)

    def verdict(i_dev, i_spread, i_same, i_worst, i_maxabs):
        if i_spread >= spread_split_db:
            return "seat-specific (don't EQ)"
        if i_worst <= -6.0:
            return "dip at a seat: likely cancellation (don't boost)"
        if not i_same and i_maxabs >= 2.0:
            return "seats disagree"
        if i_same and i_spread < agree_db and abs(i_dev) >= 2.0:
            return "fix for everyone"
        return "ok" if i_maxabs < 2.0 else "shared but unequal"

    bands = {}
    for c in THIRD_OCTAVES:
        i = int(np.argmin(np.abs(freqs - c)))
        bands[str(c)] = {"target_db": round(float(tgt[i]), 2),
                         "seats_db": {n: round(float(np.interp(c, freqs, dev[k])), 2) for k, n in enumerate(names)},
                         "weighted_db": round(float(np.interp(c, freqs, wdev)), 2),
                         "spread_db": round(float(np.interp(c, freqs, spread)), 2),
                         "verdict": verdict(float(np.interp(c, freqs, wdev)), float(np.interp(c, freqs, spread)),
                                            bool(same_sign[i]), float(np.interp(c, freqs, worst)),
                                            float(np.max(np.abs(dev[:, i]))))}
    # EQ suggestions only where the seats agree
    # ... and never boost where any seat has a deep dip (a cancellation) or the
    # deficit is too narrow (under 1/3 octave) to be a tonal imbalance
    agree = (spread < agree_db) & same_sign
    dip = np.convolve((worst <= -6.0).astype(float), np.ones(9), mode="same") > 0
    use = agree & ~(dip & (wdev < 0))
    run = np.zeros_like(use)
    i = 0
    while i < len(use):
        if use[i]:
            j = i
            while j < len(use) and use[j] and np.sign(wdev[j]) == np.sign(wdev[i]):
                j += 1
            if np.log2(freqs[j - 1] / freqs[i]) >= 1 / 3:
                run[i:j] = True
            i = j
        else:
            i += 1
    masked = tgt + np.where(run, wdev, 0.0)
    per_seat = {n: {"rms_error_db": round(float(np.sqrt(np.mean(dev[k][err_band] ** 2))), 2),
                    "loudness_db": round(float(np.mean(raw[n][loud_band]) - mean_loud), 2),
                    "weight": round(float(w[k]), 3), "recordings": len(seats[n])}
                for k, n in enumerate(names)}
    score = float(np.sqrt(np.sum(w * np.array([per_seat[n]["rms_error_db"] ** 2 for n in names]))))
    return {"target": target, "mic_cal": str(mic_cal) if mic_cal else None, "seats": per_seat,
            "combined_error_db": round(score, 2), "third_octave": bands,
            "suggested_peaks": suggest_peaks(freqs, masked, tgt, max_q=3.0)}   # broad, agreed bands only


# ------------------------------------------------------------------ timing
def timed_impulse_response(rec: np.ndarray, pre_s: float = 0.02, post_s: float = 0.3) -> np.ndarray:
    """IR of a CarCal_6_timing recording on a clock set by the tweeter marker.

    Index ``int(pre_s * FS)`` is the moment the marker arrived, shifted to the
    sweep's start: two recordings of different speaker groups (both with the
    tweeters playing as the reference) can then be compared in time and phase.
    """
    from scipy.signal import fftconvolve, butter, sosfiltfilt

    mk = _marker()
    sos = butter(4, [MARKER_F1 * 0.9, min(MARKER_F2 * 1.05, FS / 2 * 0.95)], btype="band", fs=FS, output="sos")
    hp = sosfiltfilt(sos, rec)
    xc = np.abs(fftconvolve(hp, mk[::-1], mode="full"))        # peak at marker end
    sw, inv = _sweep()
    y = fftconvolve(rec, inv, mode="full")
    # sweeps: the N largest deconvolution peaks, then the marker just before each
    e = np.abs(y).copy()
    peaks = []
    for _ in range(N_SWEEPS):
        i = int(e.argmax()); peaks.append(i)
        e[max(0, i - 5 * FS):i + 5 * FS] = 0
    peaks.sort()
    pre, post = int(pre_s * FS), int(post_s * FS)
    offs = int(MARKER_TO_SWEEP_S * FS)
    segs = []
    for c in peaks:
        sweep_start_guess = c - (len(sw) - 1)
        lo = max(0, sweep_start_guess - offs - int(0.05 * FS))
        hi = sweep_start_guess - offs + int(0.05 * FS) + len(mk)
        if hi <= lo or hi > len(xc):
            continue
        m_end = lo + int(np.argmax(xc[lo:hi]))                  # marker end, as it arrived
        m_start = m_end - (len(mk) - 1)
        z = m_start + offs + (len(sw) - 1)                       # where a marker-timed arrival lands
        if z - pre < 0 or z + post > len(y):
            continue
        segs.append(y[z - pre:z + post])
    if not segs:
        raise ValueError("no marker chirps found: record CarCal_6_timing with the tweeters playing")
    # median, not mean: one sweep disturbed by a noise (a car passing, a seat
    # creak) then can't pull the timing
    return np.median(segs, axis=0) if len(segs) >= 3 else np.mean(segs, axis=0)


def timed_response(rec, mic_cal=None, nfft: int = 1 << 16):
    """Complex frequency response (and its frequency axis) on the marker clock."""
    h = timed_impulse_response(rec)
    H = np.fft.rfft(h, nfft)
    f = np.fft.rfftfreq(nfft, 1 / FS)
    pre = int(0.02 * FS)
    H = H * np.exp(2j * np.pi * f * pre / FS)                  # time zero = marker arrival
    if mic_cal is not None:
        H = H / 10 ** (mic_correction_db(mic_cal, np.maximum(f, 1.0)) / 20)
    return f, H


def arrival_ms(f, H, lo: float, hi: float) -> float:
    """Group arrival time in a band: the peak of the band-limited IR envelope."""
    m = (f >= lo) & (f <= hi)
    G = np.where(m, H, 0)
    h = np.fft.irfft(G)
    from scipy.signal import hilbert
    env = np.abs(hilbert(np.roll(h, len(h) // 2)))
    return (int(np.argmax(env)) - len(h) // 2) / FS * 1000


def timing_analysis(groups: dict, fit=(40, 200), mic_cal=None, max_delay_ms: float = 4.0,
                    step_ms: float = 0.05, position_weights=None) -> dict:
    """Arrival times of speaker groups and the delay that makes them add best.

    `groups` maps a group name to recordings of CarCal_6_timing (one per
    position, the same positions in the same order for every group), each made
    with that group plus the tweeters playing. The first group is the
    reference; for each other group B the delay change of B (and polarity)
    that maximises the summed level and smoothness over `fit`, averaged over
    the positions, is reported. Real phase is measured, so the direction is
    known.
    """
    cal = load_mic_cal(mic_cal) if mic_cal else None
    names = list(groups)
    n_pos = {len(v) for v in groups.values()}
    if len(n_pos) != 1:
        raise ValueError("give the same number of recordings (positions) for every group")
    resp = {g: [timed_response(load_audio(p), cal) for p in files] for g, files in groups.items()}
    npos_ = len(next(iter(groups.values())))
    pw = np.ones(npos_) if position_weights is None else np.asarray(position_weights, float)
    if len(pw) != npos_:
        raise ValueError(f"give one weight per position ({npos_})")
    pw = pw / pw.sum()
    f = resp[names[0]][0][0]
    bands = np.array([b for b in PAIR_BANDS if fit[0] <= b <= fit[1]])

    def band_db(H):
        return np.array([10 * np.log10(np.mean(np.abs(H[(f >= b / 2 ** (1 / 6)) & (f < b * 2 ** (1 / 6))]) ** 2) + 1e-30)
                         for b in bands])

    # Volume check: the tweeters play the same in every recording at a given
    # position, so their 11-16 kHz level must match. A large mismatch means a
    # recording was made at another volume: rescale it (timing is unaffected).
    tw = (f >= 11000) & (f <= 16000)
    warnings = []
    npos = next(iter(n_pos))
    L = {g: np.array([10 * np.log10(np.mean(np.abs(resp[g][k][1][tw]) ** 2)) for k in range(npos)]) for g in names}
    for k in range(npos):
        for g in names:
            others = [L[h][k] for h in names if h != g]
            if not others:
                continue
            d = L[g][k] - float(np.median(others))
            own = L[g][k] - float(np.median(np.delete(L[g], k))) if npos > 1 else d
            # odd one out: far from the other groups here AND from its own group elsewhere
            if abs(d) > 10 and (npos == 1 or abs(own) > 10) and np.sign(own) == np.sign(d):
                fq, H = resp[g][k]
                resp[g][k] = (fq, H / 10 ** (d / 20))
                warnings.append(f"{g} recording {k + 1} ({groups[g][k]}): tweeter reference {d:+.1f} dB "
                                f"from the other groups at that position: recorded at another volume? "
                                f"Level corrected; timing is unaffected.")
    out = {"fit_hz": list(fit), "groups": {}, "pairs": [], "warnings": warnings}
    for g in names:
        out["groups"][g] = {"arrival_ms": [round(arrival_ms(f, H, *fit), 3) for _, H in resp[g]]}
    A = names[0]
    for B in names[1:]:
        best = None
        rows = []
        for flip in (False, True):
            for tau in np.arange(-max_delay_ms, max_delay_ms + 1e-9, step_ms):
                sc = []
                for (_, Ha), (_, Hb) in zip(resp[A], resp[B]):
                    S = Ha + (-1 if flip else 1) * Hb * np.exp(-2j * np.pi * f * tau / 1000)
                    y = band_db(S)
                    x = np.log(bands)
                    dev = float(np.std(y - np.polyval(np.polyfit(x, y, 2), x))) if len(bands) >= 4 else 0.0
                    sc.append((dev, float(np.mean(y))))
                dev = float(np.sum(pw * np.array([d for d, _ in sc])))
                mean = float(np.sum(pw * np.array([l for _, l in sc])))
                score = dev - 0.3 * mean
                rows.append((score, flip, float(tau), dev, mean))
                if best is None or score < best[0]:
                    best = (score, flip, float(tau), dev, mean)
        now = [r for r in rows if not r[1] and abs(r[2]) < 1e-9][0]
        def curve(flip, tau):
            ys = []
            for (_, Ha), (_, Hb) in zip(resp[A], resp[B]):
                S = Ha + (-1 if flip else 1) * Hb * np.exp(-2j * np.pi * f * tau / 1000)
                ys.append(band_db(S))
            return np.sum(pw[:, None] * np.array(ys), axis=0)
        c_now, c_best = curve(False, 0.0), curve(best[1], best[2])
        ref = float(c_now.max())
        out["pairs"].append({
            "a": A, "b": B,
            "now": {"roughness_db": round(now[3], 2), "mean_level_db": round(now[4] - ref, 1)},
            "best": {"delay_b_ms": round(best[2], 2), "invert_b": best[1],
                     "delay_b_units": int(round(best[2] / (DELAY_UNIT_MS))),
                     "roughness_db": round(best[3], 2), "mean_level_db": round(best[4] - ref, 1)},
            "bands_hz": bands.tolist(),
            "level_now_db": [round(float(v - ref), 1) for v in c_now],
            "level_best_db": [round(float(v - ref), 1) for v in c_best]})
    return out


DELAY_UNIT_MS = 1000.0 / FS       # one delay unit = one sample at 44.1 kHz
