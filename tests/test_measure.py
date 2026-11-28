# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter

from ftools_audio import measure
from ftools_audio.biquad import design


def _record(path, delay_samples=0, gain=1.0, bq=None, seed=0):
    sr, x = wavfile.read(path)
    x = x[:, 0].astype(float) if x[:, 0].any() else x[:, 1].astype(float)
    if bq is not None:
        x = lfilter([bq.b0, bq.b1, bq.b2], [1, bq.a1, bq.a2], x)
    y = np.concatenate([np.zeros(12345 + delay_samples), gain * x])
    y += np.random.default_rng(seed).normal(0, 1e-3 * np.abs(y).max(), len(y))
    return y


def test_sweep_recovers_filter(tmp_path):
    files = measure.generate_signals(tmp_path)
    bq = design("peak", 1000, 1.0, -6)
    h = measure.impulse_response(_record(files[0], bq=bq))
    freqs = np.array([200, 1000, 5000])
    m = measure.smoothed_db(h, freqs, frac=12)
    m -= m[0]
    assert abs(m[1] + 6) < 1.0 and abs(m[2]) < 1.0


def test_lr_levels(tmp_path):
    files = measure.generate_signals(tmp_path)
    left = measure.impulse_response(_record(files[1], seed=1))
    right = measure.impulse_response(_record(files[2], gain=0.5, seed=2))
    r = measure.lr_levels(left, right)
    assert all(abs(v - 6.0) < 0.5 for v in r["left_minus_right_db"].values())


def test_suggest_peaks_reduces_error():
    f = np.geomspace(20, 20000, 400)
    measured = design("peak", 80, 2, 8).response_db(f, 44100)
    target = np.zeros_like(f)
    sug = measure.suggest_peaks(f, measured, target, n=1)
    assert sug and 60 < sug[0]["freq"] < 100 and sug[0]["gain_db"] < -5


def test_lr_timing_shared_clock(tmp_path):
    files = measure.generate_signals(tmp_path)
    sr, x = wavfile.read(files[3])
    x = x.astype(float)
    L = lfilter(*_ba(design("peak", 400, 1.0, 6)), x[:, 0])
    R = 0.5 * lfilter(*_ba(design("highshelf", 3000, 0.7, 4)), x[:, 1])
    R = np.concatenate([np.zeros(66), R])[:len(R)]              # right 1.5 ms late
    y = L + R
    # simulate +80 ppm clock drift between player and recorder
    t_new = np.arange(int(len(y) * (1 + 80e-6))) / (1 + 80e-6)
    y = np.interp(t_new, np.arange(len(y)), y)
    y = np.concatenate([np.zeros(5000), y])
    y += np.random.default_rng(3).normal(0, 1e-3 * np.abs(y).max(), len(y))
    r = measure.lr_timing(y)
    assert abs(r["right_minus_left_ms"] - 1.5) < 0.1
    assert abs(r["clock_drift_ppm"] - 80) < 20


def _ba(bq):
    return [bq.b0, bq.b1, bq.b2], [1, bq.a1, bq.a2]
