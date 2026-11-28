# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import pytest
from scipy.signal import firwin, minimum_phase

from ftools_audio import fir
from ftools_audio.biquad import design
from ftools_audio.dspamp import DspTune
from ftools_audio.tune import SafetyError, apply_tune


def _linear_phase(n=512):
    h = firwin(n - 1, [300, 6000], pass_zero=False, fs=44100)
    return np.concatenate([h, [0.0]])


def test_classify():
    assert fir.classify(np.zeros(256)) == "zero"
    imp = np.zeros(256); imp[0] = 1
    assert fir.classify(imp) == "impulse"
    assert fir.classify(_linear_phase()) == "linear-phase"
    mp = minimum_phase(firwin(511, 4000, fs=44100), half=False)[:512]
    assert fir.classify(np.pad(mp, (0, 512 - len(mp)))) == "minimum-phase"


@pytest.mark.parametrize("make", ["linear", "minimum"])
def test_apply_eq_keeps_timing_and_hits_target(make):
    h = _linear_phase()
    if make == "minimum":
        h = np.pad(minimum_phase(h, half=False), (0, 0))[:512]
        h = np.pad(h, (0, 512 - len(h)))
    lat0 = fir.analyze(h).latency_samples
    curve = fir.eq_curve([design("peak", 3000, 1.4, -4)])
    new, method = fir.apply_eq(h, curve)
    f, H = fir.spectrum(h)
    assert fir.design_error_db(new, np.abs(H) * 10 ** (curve / 20), 400) < 0.5
    if make == "linear":
        assert method == "zero-phase"
        assert abs(fir.analyze(new).latency_samples - lat0) < 0.5


def test_bypass_keeps_latency():
    h = _linear_phase()
    b = fir.bypass_like(h)
    assert np.count_nonzero(b) == 1 and abs(np.argmax(b) - fir.analyze(h).latency_samples) <= 1


def test_set_get_fir(carcfg):
    dt = DspTune(carcfg)
    h = _linear_phase()
    dt.set_fir(2, h)
    assert np.allclose(dt.get_fir(2), h, atol=1e-7)
    assert dt.decode()["fir_banks"][2]["state"] == "linear-phase"


def test_tune_fir_ops(carcfg, tmp_path):
    dt = DspTune(carcfg)
    dt.set_fir(2, _linear_phase())
    np.save(tmp_path / "t.npy", np.eye(1, 256, 0).ravel() * 0.5)
    log = apply_tune(dt, {"fir_banks": {
        "2": {"op": "eq", "filters": [{"type": "peak", "freq": 4000, "q": 1.4, "gain_db": -3}]},
        "3": {"op": "scale", "gain_db": -6},
        "5": {"op": "taps", "file": "t.npy"},
        "7": {"op": "mute"}}, "_base_dir": str(tmp_path)})
    assert len(log) == 4
    assert abs(dt.get_fir(3)[0] - 0.5012) < 1e-3
    assert not dt.get_fir(7).any()


@pytest.mark.parametrize("spec", [
    {"op": "scale", "gain_db": 10},
    {"op": "taps", "taps": [1.0] * 10},
    {"op": "eq", "filters": [{"type": "peak", "freq": 400, "q": 12, "gain_db": -9}]},  # too narrow for 512 taps
    {"op": "explode"},
])
def test_fir_safety(carcfg, spec):
    dt = DspTune(carcfg)
    dt.set_fir(2, _linear_phase())
    with pytest.raises(SafetyError):
        apply_tune(dt, {"fir_banks": {"2": spec}})
