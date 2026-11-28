# SPDX-License-Identifier: GPL-3.0-only
import json
import os
from pathlib import Path

import numpy as np
import pytest

from ftools_audio.biquad import Biquad, design, fit, pack_words, unpack_words
from ftools_audio.cli import main
from ftools_audio.dspamp import DspTune, LayoutError
from ftools_audio.tune import Limits, SafetyError, apply_tune
from ftools_audio.vbf import Vbf, VbfError


# ----------------------------------------------------------------- VBF
def test_vbf_roundtrip_is_byte_identical(carcfg):
    raw = carcfg.to_bytes()
    assert Vbf.from_bytes(raw).to_bytes() == raw


def test_vbf_detects_corruption(carcfg):
    raw = bytearray(carcfg.to_bytes())
    raw[-100] ^= 0xFF
    with pytest.raises(VbfError):
        Vbf.from_bytes(bytes(raw))


def test_vbf_metadata(carcfg):
    assert carcfg.sw_part_number == "TEST-14C656-AA"
    assert carcfg.sw_part_type == "CARCFG"
    assert carcfg.ecu_address == 0x783
    assert carcfg.description == "AudioLevelID=7"


# -------------------------------------------------------------- biquads
@pytest.mark.parametrize("kind,f,q,g", [
    ("peak", 100, 2.8, -12), ("peak", 6000, 1.6, 3), ("lowshelf", 120, 0.7, -4),
    ("highshelf", 9000, 0.7, 2), ("highpass", 300, 0.707, 0), ("lowpass", 85, 0.707, 0),
])
def test_design_fit_roundtrip(kind, f, q, g):
    r = fit(design(kind, f, q, g))
    assert r is not None and r.kind == kind
    assert abs(r.freq - f) / f < 1e-4 and abs(r.q - q) < 1e-3
    if kind in ("peak", "lowshelf", "highshelf"):
        assert abs(r.gain_db - g) < 1e-3


@pytest.mark.parametrize("layout", ["b012_na12", "b210_na21"])
def test_pack_unpack(layout):
    bq = design("peak", 500, 1.0, -6)
    back = unpack_words(pack_words(bq, layout), layout)
    assert np.allclose([back.b0, back.b1, back.b2, back.a1, back.a2],
                       [bq.b0, bq.b1, bq.b2, bq.a1, bq.a2], atol=1e-7)


def test_peak_gain_at_centre():
    bq = design("peak", 1000, 2.0, -6)
    assert abs(bq.response_db([1000], 44100)[0] + 6) < 1e-6


# -------------------------------------------------------------- layout
def test_slot_detection(carcfg):
    dt = DspTune(carcfg)
    assert dt.slot == 1
    assert dt.audio_level_id == 7


def test_rejects_unknown_file():
    v = Vbf('header { sw_part_type = EXE; ecu_address = 0x700; file_checksum = 0x0; }', [])
    with pytest.raises(LayoutError):
        DspTune(v)


def test_decode_defaults(carcfg):
    t = DspTune(carcfg).decode()
    assert t["modes"]["A"]["levels_db"]["subwoofer"] == 0.0
    assert t["modes"]["B"]["delay_units"]["center"] == 1
    assert all(b["type"] == "flat" for b in t["modes"]["A"]["eq"])
    assert all(b["type"] == "flat" for b in t["output_filters"])


def test_only_selected_slot_changes(carcfg):
    before = bytes(carcfg.blocks[0].data)
    dt = DspTune(carcfg)
    dt.set_level_db("A", "subwoofer", 3.0)
    after = bytes(carcfg.blocks[0].data)
    changed = [i for i in range(len(before)) if before[i] != after[i]]
    assert changed and all(0x8000 <= i < 0x10000 for i in changed)


# ---------------------------------------------------------------- tune
def test_apply_tune(carcfg):
    dt = DspTune(carcfg)
    log = apply_tune(dt, {
        "both_modes": {"levels_db": {"front_right_tweeter": -2},
                       "delay_delta_ms": {"front_left_door": 2.1},
                       "eq": {"0": {"type": "peak", "freq": 80, "q": 2, "gain_db": -3}}},
        "output_filters": {"3": {"type": "highpass", "freq": 3500, "q": 0.707}},
    })
    assert len(log) == 7
    assert abs(dt.get_level_db("B", "front_right_tweeter") + 2) < 0.01
    assert dt.get_delay_units("A", "front_left_door") == 1 + 93
    assert fit(dt.get_eq("A", 0)).kind == "peak"
    assert fit(dt.get_output_filter(3)).kind == "highpass"
    # applying the same tune again is a no-op
    assert apply_tune(dt, {"both_modes": {"levels_db": {"front_right_tweeter": -2}}}) == []


@pytest.mark.parametrize("tune", [
    {"both_modes": {"levels_db": {"subwoofer": 9}}},                     # +9 dB over baseline
    {"both_modes": {"eq": {"0": {"type": "peak", "freq": 60, "q": 1, "gain_db": 10}}}},
    {"output_filters": {"3": {"type": "highpass", "freq": 800, "q": 0.7}}},
    {"output_filters": {"3": {"type": "flat"}}},
    {"both_modes": {"levels_db": {"nonexistent": 0}}},
])
def test_safety_limits(carcfg, tune):
    with pytest.raises(SafetyError):
        apply_tune(DspTune(carcfg), tune)


def test_unsafe_allows_override(carcfg):
    apply_tune(DspTune(carcfg), {"both_modes": {"levels_db": {"subwoofer": 9}}}, Limits.unsafe())


# ----------------------------------------------------------------- CLI
def test_cli_apply_and_diff(tmp_path, carcfg, capsys):
    base = tmp_path / "base.vbf"
    carcfg.write(base)
    tune = tmp_path / "t.json"
    tune.write_text(json.dumps({"modes": {"A": {"levels_delta_db": {"center": -6}}}}))
    out = tmp_path / "out.vbf"
    assert main(["apply", str(base), str(tune), "-o", str(out)]) == 0
    assert main(["diff", str(base), str(out)]) == 0
    assert "mode A level center: +0.00 -> -6.00 dB" in capsys.readouterr().out
    assert main(["apply", str(base), str(tune), "-o", str(base)]) == 2   # never overwrite input


# --------------------------------------------------- optional real file
REAL = os.environ.get("FTOOLS_AUDIO_TEST_VBF")


@pytest.mark.skipif(not REAL, reason="set FTOOLS_AUDIO_TEST_VBF to a CARCFG file to run")
def test_real_file_roundtrip():
    raw = Path(REAL).read_bytes()
    v = Vbf.from_bytes(raw)
    assert v.to_bytes() == raw
    DspTune(v).decode()
