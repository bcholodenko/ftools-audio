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


def test_mic_cal_file_parsing(tmp_path):
    cal = tmp_path / "imm6c.txt"
    cal.write_text('"Sens Factor =-1.5dB, SERNO: 1234567"\n* comment\n20 -2.0 0\n1000 0.0\n10000 3.0 12.5\n')
    f, d = measure.load_mic_cal(cal)
    assert list(f) == [20, 1000, 10000] and list(d) == [-2.0, 0.0, 3.0]
    c = measure.mic_correction_db((f, d), [10, 1000, 3162.3, 20000])
    assert np.allclose(c, [-2.0, 0.0, 1.5, 3.0], atol=0.01)


def test_analyze_applies_mic_cal(tmp_path):
    files = measure.generate_signals(tmp_path)
    rec = tmp_path / "rec.wav"
    y = _record(files[0])
    wavfile.write(rec, measure.FS, (y / np.abs(y).max() * 0.5 * 32767).astype(np.int16))
    cal = tmp_path / "cal.txt"
    cal.write_text("20 0\n1000 0\n2000 0\n8000 6\n20000 6\n")
    plain = measure.analyze([rec])
    fixed = measure.analyze([rec], mic_cal=cal)
    d8 = fixed["third_octave"]["8000"]["measured_db"] - plain["third_octave"]["8000"]["measured_db"]
    d1 = fixed["third_octave"]["1000"]["measured_db"] - plain["third_octave"]["1000"]["measured_db"]
    # curves are aligned to the target by best fit, so check the shape change
    assert abs((d8 - d1) + 6) < 0.5


def test_compare_command(tmp_path, capsys):
    from ftools_audio.cli import main
    files = measure.generate_signals(tmp_path)
    y = _record(files[0])
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    for path, g in ((a, 0.4), (b, 0.2)):
        wavfile.write(path, measure.FS, (y / np.abs(y).max() * g * 32767).astype(np.int16))
    assert main(["compare", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "average change by region" in out and "presence" in out


def test_polarity_compare_finds_inverted_bass(tmp_path):
    files = measure.generate_signals(tmp_path)
    sr, x = wavfile.read(files[0])
    x = x[:, 0].astype(float) if x[:, 0].any() else x[:, 1].astype(float)
    lo = design("lowpass", 100, 0.707, 0)
    hi = design("highpass", 1000, 0.707, 0)
    bass = lfilter([lo.b0, lo.b1, lo.b2], [1, lo.a1, lo.a2], x)
    top = lfilter([hi.b0, hi.b1, hi.b2], [1, hi.a1, hi.a2], x)
    pad = np.zeros(12345)
    rec_a = np.concatenate([pad, bass + top])
    rec_b = np.concatenate([pad, -bass + top])
    r = measure.polarity_compare(rec_a, rec_b)
    by = {tuple(row["band_hz"]): row for row in r["bands"]}
    assert by[(30, 50)]["verdict"] == "inverted"
    assert by[(3000, 8000)]["verdict"] == "unchanged"


def test_analyze_aligns_to_target_and_reports_error(tmp_path):
    import numpy as np
    from ftools_audio import measure
    paths = measure.generate_signals(tmp_path)
    both = [p for p in paths if "both" in p.name or "sweep" in p.name][0]
    r = measure.analyze([both], target="flat")
    rows = r["third_octave"]
    diffs = [rows[f]["measured_db"] - rows[f]["target_db"] for f in rows if 100 <= float(f) <= 10000]
    assert abs(np.mean(diffs)) < 1.0      # best-fit alignment, not a fixed 500 Hz-2 kHz reference
    assert "rms_error_db" in r and r["rms_error_db"] >= 0


def test_pair_detects_cancellation_and_suggests_fix():
    import numpy as np
    from ftools_audio.measure import pair_from_levels
    f = np.array([40, 50, 63, 80, 100, 125, 160, 200], float)
    a = np.full(f.shape, 50.0); b = np.full(f.shape, 50.0)
    tau = 4e-3                                   # B arrives 4 ms late
    p = 20 * np.log10(np.abs(10 ** 2.5 + 10 ** 2.5 * np.exp(-2j * np.pi * f * tau)))
    r = pair_from_levels(a, b, p, bands=f, fit=(40, 200))
    v = {row["band_hz"]: row["verdict"] for row in r["bands"]}
    assert v[125.0] == "CANCELS"                 # 125 Hz * 4 ms = half a cycle
    best = min(r["options"], key=lambda o: o["roughness_db"])
    assert best["roughness_db"] < r["now"]["roughness_db"]
    assert any(abs(abs(o["delay_b_ms"]) - 4.0) <= 0.5 or o["invert_b"] for o in r["options"])


def test_seats_analysis(tmp_path):
    from ftools_audio import measure
    paths = measure.generate_signals(tmp_path)
    both = [p for p in paths if "both" in p.name or "sweep" in p.name][0]
    r = measure.seats_analysis({"driver": [both], "passenger": [both]}, target="flat",
                               weights={"driver": 2})
    assert r["seats"]["driver"]["weight"] > r["seats"]["passenger"]["weight"]
    assert all(row["spread_db"] < 0.01 for row in r["third_octave"].values())   # same file: no spread
    assert r["combined_error_db"] == r["seats"]["driver"]["rms_error_db"]


def test_timing_finds_relative_delay(tmp_path):
    import numpy as np
    from scipy.signal import butter, sosfiltfilt
    from scipy.io import wavfile
    from ftools_audio import measure
    paths = measure.generate_signals(tmp_path)
    tr = [p for p in paths if "6_timing" in p.name][0]
    fs, x = wavfile.read(tr); x = x[:, 0].astype(float) / 32767
    hi = sosfiltfilt(butter(4, 6000, "high", fs=fs, output="sos"), x)     # "tweeters"
    lo = sosfiltfilt(butter(4, 1500, "low", fs=fs, output="sos"), x)      # a woofer group

    def record(path, group_delay, start_pad):
        d_tw = 50
        y = np.zeros(len(x) + 2000)
        y[d_tw:d_tw + len(x)] += hi
        y[group_delay:group_delay + len(x)] += lo
        y = np.concatenate([np.zeros(start_pad), y, np.zeros(3000)])   # random recording start
        wavfile.write(path, fs, (y * 0.5 * 32767).astype(np.int16))

    record(tmp_path / "a.wav", 150, 1234)
    record(tmp_path / "b.wav", 194, 777)            # B arrives 44 samples (~1.0 ms) after A
    r = measure.timing_analysis({"a": [tmp_path / "a.wav"], "b": [tmp_path / "b.wav"]}, fit=(100, 1000))
    ta, tb = r["groups"]["a"]["arrival_ms"][0], r["groups"]["b"]["arrival_ms"][0]
    assert abs((tb - ta) - 44 / fs * 1000) < 0.1
    assert abs(ta - (150 - 50) / fs * 1000) < 0.1     # relative to the tweeter reference
    best = r["pairs"][0]["best"]
    assert not best["invert_b"] and abs(best["delay_b_ms"] + 1.0) < 0.15   # advance B by ~1 ms


def test_seats_cli_writes_json(tmp_path):
    import json
    from ftools_audio import measure
    from ftools_audio.cli import main
    paths = measure.generate_signals(tmp_path)
    both = str([p for p in paths if "both" in p.name][0])
    out = tmp_path / "s.json"
    assert main(["seats", "--seat", "driver", both, "--seat", "rear", both, "--target", "flat", "-o", str(out)]) == 0
    assert "combined_error_db" in json.loads(out.read_text())


def test_timing_corrects_a_recording_made_louder(tmp_path):
    import numpy as np
    from scipy.signal import butter, sosfiltfilt
    from scipy.io import wavfile
    from ftools_audio import measure
    paths = measure.generate_signals(tmp_path)
    tr = [p for p in paths if "6_timing" in p.name][0]
    fs, x = wavfile.read(tr); x = x[:, 0].astype(float) / 32767
    hi = sosfiltfilt(butter(4, 6000, "high", fs=fs, output="sos"), x)
    lo = sosfiltfilt(butter(4, 1500, "low", fs=fs, output="sos"), x)

    def record(path, d, gain, pad):
        y = np.zeros(len(x) + 2000); y[50:50 + len(x)] += hi; y[d:d + len(x)] += lo
        y = np.concatenate([np.zeros(pad), y, np.zeros(3000)]) * gain
        wavfile.write(path, fs, (y * 0.05 * 32767).astype(np.int16))
    for g, d in (("a", 150), ("b", 194)):
        for k, pad in enumerate((500, 900)):
            record(tmp_path / f"{g}{k}.wav", d, 20.0 if (g, k) == ("a", 0) else 1.0, pad)   # a0 made 26 dB louder
    r = measure.timing_analysis({"a": [tmp_path / "a0.wav", tmp_path / "a1.wav"],
                                 "b": [tmp_path / "b0.wav", tmp_path / "b1.wav"]}, fit=(100, 1000))
    assert len(r["warnings"]) == 1 and "a recording 1" in r["warnings"][0]


def test_fit_corrects_shared_bump_only():
    import numpy as np
    from ftools_audio import fit
    f = fit.FREQS
    from ftools_audio.measure import target_curve
    tgt = target_curve(f, "flat")
    bump = 6 * np.exp(-0.5 * (np.log2(f / 1000) / 0.4) ** 2)       # broad +6 dB at 1 kHz at every seat
    narrow = 8 * np.exp(-0.5 * (np.log2(f / 3000) / 0.05) ** 2)    # narrow +8 dB at one seat only
    curves = [tgt + bump, tgt + bump + narrow, tgt + bump * 1.1]
    corr, _ = fit.correction_curve(curves, tgt, (200, 8000))
    peaks = fit.fit_peaks(corr, (200, 8000))
    assert peaks and abs(peaks[0]["freq"] - 1000) < 200 and peaks[0]["gain_db"] < -3
    assert all(abs(p["freq"] - 3000) > 500 for p in peaks)           # the one-seat peak is left alone
    dip = -10 * np.exp(-0.5 * (np.log2(f / 500) / 0.3) ** 2)        # a deep dip everywhere: never boosted
    corr2, _ = fit.correction_curve([tgt + dip] * 3, tgt, (200, 8000))
    assert corr2.max() < 0.5
