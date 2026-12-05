# SPDX-License-Identifier: GPL-3.0-only
"""Command-line interface: ``ftools-audio <command> ...``"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from . import __version__
from .dspamp import (DELAY_UNIT_US, MODES, OUTPUT_KEYS, OUTPUTS, DspTune, LayoutError,
                     audio_level_id_from_description, is_dsp_carcfg, strategy_code_checksum)
from .tune import Limits, SafetyError, apply_tune
from .vbf import Vbf, VbfError


def _load(path: str, verify: bool = True) -> Vbf:
    return Vbf.read(path, verify=verify)


# ---------------------------------------------------------------- commands
def cmd_info(a) -> int:
    v = _load(a.file, verify=not a.no_verify)
    print(f"file:            {a.file}")
    print(f"sw_part_number:  {v.sw_part_number}")
    print(f"sw_part_type:    {v.sw_part_type}")
    print(f"description:     {v.description}")
    print(f"ecu_address:     {v.ecu_address:#x}" if v.ecu_address is not None else "ecu_address:     ?")
    print(f"file_checksum:   {v.stored_file_checksum:#010x} (ok)")
    for b in v.blocks:
        print(f"block:           {b.start:#08x}-{b.end:#08x} ({len(b.data)} bytes)")
    if is_dsp_carcfg(v):
        dt = DspTune(v, slot=0)
        labels = dt.slot_labels()
        print("type:            DSP amplifier car configuration (tunable)")
        print(f"audio level id:  {dt.audio_level_id} (description says "
              f"{audio_level_id_from_description(v)})")
        for i, lab in enumerate(labels):
            mark = "  <- active (matches sw_part_number)" if lab == v.sw_part_number else ""
            print(f"slot {i}:          {lab}{mark}")
    cs = strategy_code_checksum(v)
    if cs:
        state = "ok" if cs["ok"] else "MISMATCH"
        print(f"code checksum:   {cs['stored']:#06x} over {cs['start']:#x}-{cs['end']:#x} ({state})")
    return 0


def _print_summary(t: dict) -> None:
    f = t["file"]
    print(f"{f['sw_part_number']}  slot {f['slot']} ({f['slot_labels'][f['slot']]})  "
          f"AudioLevelID {f['audio_level_id']}")
    print(f"\n{'output':22s} " + "  ".join(f"mode {m}: level / delay" for m in MODES))
    for o in OUTPUTS:
        cells = []
        for m in MODES:
            lv = t["modes"][m]["levels_db"][o.key]
            du = t["modes"][m]["delay_units"][o.key]
            cells.append(f"{lv:+7.2f} dB / {du:4d} ({du * DELAY_UNIT_US / 1000:5.2f} ms)")
        conf = "" if o.confidence == "confirmed" else " *"
        print(f"{o.key + conf:22s} " + "  ".join(cells))
    print("  * output name assumed, not yet confirmed by test")
    for m in MODES:
        print(f"\nmode {m} EQ:")
        for i, b in enumerate(t["modes"][m]["eq"]):
            print(f"  band {i}: {_fmt_filter(b)}")
    print("\noutput filter chain:")
    for i, b in enumerate(t["output_filters"]):
        hint = f"   [{b['hint']}]" if "hint" in b else ""
        print(f"  {i:2d}: {_fmt_filter(b)}{hint}")
    print("\nFIR banks:")
    for x in t["fir_banks"]:
        print("  " + _fmt_fir(x))


def _fmt_fir(x: dict) -> str:
    s = f"{x['index']}: {x['taps']:3d} taps  {x['state']:13s}"
    if x["state"] not in ("zero",):
        s += f" latency {x['latency_ms']:6.3f} ms  peak {x['max_gain_db']:+5.1f} dB"
        if x["response_db"]:
            s += "  |" + " ".join(f"{float(k):g}:{v:+.1f}" for k, v in x["response_db"].items())
    if x.get("hint"):
        s += f"   [{x['hint']}]"
    return s


def _fmt_filter(b: dict) -> str:
    k = b["type"]
    if k in ("flat", "mute"):
        return k
    if k == "raw":
        return f"raw (not a cookbook filter) stable={b['stable']}"
    s = f"{k:9s} {b['freq']:8.1f} Hz  Q {b['q']:.2f}"
    if "gain_db" in b:
        s += f"  {b['gain_db']:+.1f} dB"
    return s


def cmd_decode(a) -> int:
    v = _load(a.file)
    t = DspTune(v, slot=a.slot, force=a.force).decode()
    if a.output:
        Path(a.output).write_text(json.dumps(t, indent=2))
        print(f"wrote {a.output}")
    if a.json:
        print(json.dumps(t, indent=2))
    elif not a.output or a.summary:
        _print_summary(t)
    return 0


def cmd_fir(a) -> int:
    import numpy as np
    from . import fir as firmod

    dt = DspTune(_load(a.file), slot=a.slot, force=a.force)
    banks = dt.fir_banks()
    print(f"FIR banks in slot {dt.slot} ({dt.slot_labels()[dt.slot]}), 44.1 kHz, Q8.24:")
    for i, h in enumerate(banks):
        d = firmod.analyze(h).as_dict()
        d["index"] = i
        print("  " + _fmt_fir(d))
    if a.export:
        out = Path(a.export)
        out.mkdir(parents=True, exist_ok=True)
        for i, h in enumerate(banks):
            np.savetxt(out / f"fir_bank_{i}.csv", h, delimiter=",", fmt="%.10f")
        print(f"exported {len(banks)} banks to {out}/fir_bank_N.csv")
    if a.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed; skipping plot", file=sys.stderr)
            return 0
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for i, h in enumerate(banks):
            if h.any():
                f, H = firmod.spectrum(h)
                m = (f >= 20) & (f <= 20000)
                ax.semilogx(f[m], 20 * np.log10(np.abs(H[m]) + 1e-12), label=f"bank {i}")
        ax.set_xlim(20, 20000); ax.set_ylim(-30, 15); ax.grid(True, which="both", alpha=.3)
        ax.set_xlabel("Hz"); ax.set_ylabel("dB"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(a.plot, dpi=130)
        print(f"wrote {a.plot}")
    return 0


def _uses_front_names(tune: dict) -> bool:
    names = ("front_left_door", "front_right_door", "front_left_tweeter", "front_right_tweeter")
    return any(n in json.dumps(tune) for n in names)


def cmd_apply(a) -> int:
    if Path(a.output).resolve() == Path(a.base).resolve():
        print("refusing to overwrite the input file; choose another --output", file=sys.stderr)
        return 2
    v = _load(a.base)
    dt = DspTune(v, slot=a.slot, force=a.force)
    tune = json.loads(Path(a.tune).read_text())
    tune["_base_dir"] = str(Path(a.tune).resolve().parent)   # for FIR "file" paths
    limits = Limits.unsafe() if a.unsafe else Limits()
    if tune.get("output_names", 1) < 2 and _uses_front_names(tune):
        print("WARNING: this tune sets front door/tweeter outputs by name but has no "
              '"output_names": 2. Tunes written before Dec 2026 used swapped names '
              "(front_*_door meant the tweeters). Check the names, then add "
              '"output_names": 2 to silence this warning.', file=sys.stderr)
    log = apply_tune(dt, tune, limits)
    if not log:
        print("tune matches the base file already; nothing written")
        return 0
    for line in log:
        print("  " + line)
    if a.dry_run:
        print(f"dry run: {len(log)} change(s), nothing written")
        return 0
    v.write(a.output)
    print(f"wrote {a.output} ({len(log)} change(s); block CRCs and file_checksum recomputed and verified)")
    return 0


def cmd_solo(a) -> int:
    from .solo import GROUPS, apply_solo
    sets = [[g] for g in GROUPS] if a.all else [k.split("+") for k in a.keep]
    if not sets:
        print("give --keep GROUP (repeatable, or GROUP+GROUP) or --all", file=sys.stderr)
        return 2
    out = Path(a.output)
    if a.all or len(sets) > 1:
        out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.base).stem
    for keep in sets:
        v = _load(a.base)
        dt = DspTune(v, slot=a.slot, force=a.force)
        log = apply_solo(dt, keep, reference=a.reference)
        name = "+".join(keep) + (f"+REF-{a.reference}" if a.reference else "")
        dest = out / f"{stem}_SOLO-{name}.VBF" if out.is_dir() else out
        if dest.resolve() == Path(a.base).resolve():
            print("refusing to overwrite the input file", file=sys.stderr)
            return 2
        v.write(dest)
        print(f"wrote {dest} (plays only: {name}; {len(log)} mute(s))")
    print("Check by ear that each file plays only its group before measuring.")
    return 0


def cmd_diff(a) -> int:
    da_, db_ = DspTune(_load(a.a), slot=a.slot), DspTune(_load(a.b), slot=a.slot)
    ta, tb = da_.decode(), db_.decode()
    n = 0
    for m in MODES:
        for o in OUTPUT_KEYS:
            la, lb = ta["modes"][m]["levels_db"][o], tb["modes"][m]["levels_db"][o]
            if la != lb:
                print(f"mode {m} level {o}: {la:+.2f} -> {lb:+.2f} dB"); n += 1
            da, db = ta["modes"][m]["delay_units"][o], tb["modes"][m]["delay_units"][o]
            if da != db:
                print(f"mode {m} delay {o}: {da} -> {db} units"); n += 1
        for i, (x, y) in enumerate(zip(ta["modes"][m]["eq"], tb["modes"][m]["eq"])):
            if x != y:
                print(f"mode {m} EQ band {i}: {_fmt_filter(x)}  ->  {_fmt_filter(y)}"); n += 1
    for i, (x, y) in enumerate(zip(ta["output_filters"], tb["output_filters"])):
        x2 = {k: v for k, v in x.items() if k != "hint"}
        y2 = {k: v for k, v in y.items() if k != "hint"}
        if x2 != y2:
            print(f"output filter {i}: {_fmt_filter(x)}  ->  {_fmt_filter(y)}"); n += 1
    for x, y in zip(ta["fir_banks"], tb["fir_banks"]):
        if x != y:
            print(f"FIR bank {x['index']}:\n  was {_fmt_fir(x)}\n  now {_fmt_fir(y)}"); n += 1
    # undecoded tables: report changed word runs outside the decoded regions
    from .dspamp import DECODED_REGIONS, SLOT_SIZE
    import numpy as np
    wa, wb = da_.get_raw(0, SLOT_SIZE // 4), db_.get_raw(0, SLOT_SIZE // 4)
    changed = ~((wa == wb) | (np.isnan(wa) & np.isnan(wb)))
    for lo, hi, _ in DECODED_REGIONS:
        changed[lo // 4:hi // 4] = False
    idx = np.flatnonzero(changed)
    if idx.size:
        runs, start, prev = [], idx[0], idx[0]
        for i in idx[1:]:
            if i != prev + 1:
                runs.append((start, prev)); start = i
            prev = i
        runs.append((start, prev))
        for s0, s1 in runs:
            print(f"raw {4 * s0:#06x}-{4 * s1 + 3:#06x} ({s1 - s0 + 1} words changed in an undecoded table)"); n += 1
    print(f"{n} difference(s)")
    return 0


def cmd_signals(a) -> int:
    from .measure import generate_signals
    for p in generate_signals(a.outdir):
        print(f"wrote {p}")
    return 0


COMPARE_REGIONS = (("bass", 40, 160), ("low-mid", 200, 1000), ("presence", 1250, 4000), ("treble", 5000, 12500))


def cmd_raw(a) -> int:
    """Show undecoded slot tables as Q8.24 values (read-only)."""
    from .dspamp import RAW_TABLE_HINTS, DECODED_REGIONS
    dt = DspTune(_load(a.file), slot=a.slot, force=a.force)
    if a.offset is None:
        print("undecoded tables found so far (slot-relative offsets):")
        for off, hint in sorted(RAW_TABLE_HINTS.items()):
            print(f"  {off:#06x}  {hint}")
        from .dspamp import FIRMWARE_SECTION_HINTS
        print("firmware sections (how the strategy firmware uses each one):")
        for off, hint in sorted(FIRMWARE_SECTION_HINTS.items()):
            print(f"  {off:#06x}  {hint}")
        print("decoded regions (edit with the regular tune keys):")
        for lo, hi, name in DECODED_REGIONS:
            print(f"  {lo:#06x}-{hi:#06x}  {name}")
        return 0
    off = int(a.offset, 0)
    vals = dt.get_raw(off, a.count)
    for i in range(0, len(vals), a.cols):
        row = " ".join("     ----" if v != v else f"{v:+9.4f}" for v in vals[i:i + a.cols])
        print(f"{off + 4 * i:#06x}  {row}")
    return 0


def cmd_compare(a) -> int:
    """Third-octave difference between two recordings of the same test track."""
    from .measure import analyze
    rb = analyze([a.before], target=a.target, mic_cal=a.mic_cal)
    ra = analyze([a.after], target=a.target, mic_cal=a.mic_cal)
    before, after = rb["third_octave"], ra["third_octave"]
    print(f"{'Hz':>7s} {'before':>8s} {'after':>8s} {'change':>7s}   (before/after relative to the {a.target} target)")
    diffs = {}
    for f in before:
        b = before[f]["measured_db"] - before[f]["target_db"]
        n = after[f]["measured_db"] - after[f]["target_db"]
        diffs[float(f)] = n - b
        print(f"{float(f):7.0f} {b:+8.1f} {n:+8.1f} {n - b:+7.1f}")
    eb, ea = rb["rms_error_db"], ra["rms_error_db"]
    print(f"\noverall error vs the target: before {eb:.2f} dB, after {ea:.2f} dB rms")
    print("\naverage change by region:")
    for name, lo, hi in COMPARE_REGIONS:
        v = [d for f, d in diffs.items() if lo <= f <= hi]
        if v:
            print(f"  {name:9s} {lo:>5d}-{hi:<5d} Hz  {sum(v) / len(v):+5.1f} dB")
    if a.polarity:
        from .measure import load_audio, polarity_compare
        pc = polarity_compare(load_audio(a.before), load_audio(a.after))
        print(f"\npolarity by band (aligned on {pc['align_band_hz'][0]}-{pc['align_band_hz'][1]} Hz; "
              "+1 = unchanged, -1 = inverted):")
        for row in pc["bands"]:
            lo, hi = row["band_hz"]
            print(f"  {lo:5d}-{hi:<5d} Hz  {row['correlation']:+5.2f}  {row['verdict']}")
    print("\nCompare only recordings made with the same phone or mic, in the same spot, "
          "with the same recording settings.")
    return 0


def cmd_seats(a) -> int:
    from .measure import save_json, seats_analysis
    seats = {}
    for group in a.seat:
        if len(group) < 2:
            print("each --seat needs a name and at least one recording", file=sys.stderr)
            return 2
        seats.setdefault(group[0], []).extend(group[1:])
    weights = {}
    for item in a.weight:
        name, _, val = item.partition("=")
        if name not in seats or not val:
            print(f"--weight {item!r}: use NAME=NUMBER with a seat name given by --seat", file=sys.stderr)
            return 2
        weights[name] = float(val)
    r = seats_analysis(seats, target=a.target, mic_cal=a.mic_cal, weights=weights)
    names = list(seats)
    print(f"target: {a.target}   (deviation from target in dB; each seat aligned on its own)")
    head = " ".join(f"{n[:9]:>9s}" for n in names)
    print(f"{'Hz':>7s} {'target':>6s} {head} {'weighted':>8s} {'spread':>6s}  verdict")
    for band, row in r["third_octave"].items():
        cells = " ".join(f"{row['seats_db'][n]:+9.1f}" for n in names)
        print(f"{float(band):7.0f} {row['target_db']:6.1f} {cells} {row['weighted_db']:+8.1f} "
              f"{row['spread_db']:6.1f}  {row['verdict']}")
    print("\nper seat:")
    for n, s_ in r["seats"].items():
        print(f"  {n:12s} error {s_['rms_error_db']:.2f} dB   loudness {s_['loudness_db']:+.1f} dB   "
              f"weight {s_['weight']:.2f}   ({s_['recordings']} recording(s))")
    print(f"combined error (weighted): {r['combined_error_db']:.2f} dB  <- use this to rank tunes")
    print("\nsuggested peaking filters (only bands where every seat agrees):")
    for p in r["suggested_peaks"] or []:
        print(f"  {p['freq']:7.0f} Hz  Q {p['q']:.2f}  {p['gain_db']:+.1f} dB")
    if not r["suggested_peaks"]:
        print("  none")
    print("Only 'fix for everyone' bands are EQ material. 'seats disagree' and 'seat-specific' bands "
          "would help one seat and hurt another; deep dips are cancellations. Fix those with timing, "
          "or leave them.")
    if a.output:
        save_json(r, a.output)
    return 0


def cmd_fit(a) -> int:
    from .fit import fit_group
    lo, hi = a.band
    r = fit_group(a.recordings, (lo, hi), target=a.target, mic_cal=a.mic_cal,
                  weights=a.position_weights, max_filters=a.max_filters,
                  max_cut_db=a.max_cut, max_boost_db=a.max_boost)
    print(f"correction for {lo:.0f}-{hi:.0f} Hz from {len(a.recordings)} position(s), target {a.target}:")
    for p in r["filters"]:
        print(f"  peak {p['freq']:7.0f} Hz  Q {p['q']:.2f}  {p['gain_db']:+.1f} dB")
    if not r["filters"]:
        print("  none: the positions agree on no broad error large enough to correct")
    print("\nerror vs target in the band, per position (before -> after, predicted):")
    for p in r["positions"]:
        print(f"  {Path(p['file']).name:28s} {p['before_db']:.2f} -> {p['after_db']:.2f} dB")
    print(f"  combined                     {r['combined_before_db']:.2f} -> {r['combined_after_db']:.2f} dB")
    print(f"largest effect below the band: {r['max_effect_below_band_db']:.2f} dB")
    if a.output:
        banks = a.bank or []
        tune = {"output_names": 2,
                "_comment": f"fit: {lo:.0f}-{hi:.0f} Hz correction from {len(a.recordings)} solo recordings; "
                            f"predicted {r['combined_before_db']:.2f} -> {r['combined_after_db']:.2f} dB",
                "fir_banks": {str(b): {"op": "eq", "filters": r["filters"]} for b in banks}}
        Path(a.output).write_text(json.dumps(tune, indent=1) + "\n")
        print(f"wrote {a.output} (FIR bank(s) {', '.join(map(str, banks)) or 'none: add --bank'})")
    return 0


def cmd_timing(a) -> int:
    from .measure import timing_analysis
    groups = {}
    for g in a.group:
        if len(g) < 2:
            print("each --group needs a name and at least one recording", file=sys.stderr)
            return 2
        groups.setdefault(g[0], []).extend(g[1:])
    lo, hi = a.fit
    r = timing_analysis(groups, fit=(lo, hi), mic_cal=a.mic_cal, max_delay_ms=a.max_delay,
                        position_weights=a.position_weights)
    for w in r.get("warnings", []):
        print("WARNING:", w)
    print(f"arrival times in {lo:.0f}-{hi:.0f} Hz, ms after the tweeter reference (one value per position):")
    for g, v in r["groups"].items():
        print(f"  {g:14s} " + "  ".join(f"{x:+7.2f}" for x in v["arrival_ms"]))
    for p in r["pairs"]:
        b = p["best"]
        print(f"\n{p['a']} + {p['b']}:")
        print(f"  {'Hz':>6s} " + " ".join(f"{int(x):>6d}" for x in p["bands_hz"]))
        print(f"  {'now':>6s} " + " ".join(f"{x:6.1f}" for x in p["level_now_db"]))
        print(f"  {'best':>6s} " + " ".join(f"{x:6.1f}" for x in p["level_best_db"]))
        act = ("delay" if b["delay_b_ms"] >= 0 else "advance")
        print(f"  best: {'invert ' + p['b'] + ' and ' if b['invert_b'] else ''}{act} {p['b']} by "
              f"{abs(b['delay_b_ms']):.2f} ms ({abs(b['delay_b_units'])} units)"
              f"  -> mean level {p['now']['mean_level_db']:+.1f} -> {b['mean_level_db']:+.1f} dB, "
              f"roughness {p['now']['roughness_db']:.1f} -> {b['roughness_db']:.1f} dB (averaged over positions)")
        if b["delay_b_ms"] < 0:
            print(f"  (to advance {p['b']}, lower its delay; if it is already near 0, delay {p['a']} "
                  f"and everything that must stay aligned with it by the same amount)")
    print("\nRecord every group with the tweeters playing as the reference "
          "(solo --reference tweeters), track CarCal_6_timing, same positions for every group.")
    return 0


def cmd_pair(a) -> int:
    from .measure import pair_analysis
    lo, hi = a.fit
    r = pair_analysis(a.solo_a, a.solo_b, a.pair, mic_cal=a.mic_cal, offset_a_db=a.offset_a,
                      offset_b_db=a.offset_b, fit=(lo, hi), max_delay_ms=a.max_delay)
    print(f"{'Hz':>7s} {'A':>6s} {'B':>6s} {'A+B':>6s} {'power':>6s} {'gain':>6s} {'phase':>6s}  verdict")
    for row in r["bands"]:
        ph = "   -" if row["phase_deg"] is None else f"{row['phase_deg']:4d}"
        print(f"{row['band_hz']:7.0f} {row['a_db']:6.1f} {row['b_db']:6.1f} {row['pair_db']:6.1f} "
              f"{row['power_sum_db']:6.1f} {row['gain_vs_power_sum_db']:+6.1f}   {ph}  {row['verdict']}")
    print("\n'gain' is the pair compared with the two solos added as unrelated sound: about 0 = neutral, "
          "positive = in phase, negative = cancelling. Phase is the angle between A and B (0-180; its sign is unknown).")
    n = r["now"]
    print(f"\nnow, {lo:.0f}-{hi:.0f} Hz: roughness {n['roughness_db']:.1f} dB, mean level {n['mean_level_db']:.1f} dB")
    print("best change to group B under each phase-sign assumption (only one is right; test both):")
    for o in r["options"]:
        print(f"  {'invert B and ' if o['invert_b'] else ''}delay B by {o['delay_b_ms']:+.2f} ms "
              f"-> roughness {o['roughness_db']:.1f} dB, mean {o['mean_level_db']:.1f} dB")
    print("A negative delay for B means delaying A (or everything except B) by that amount instead.")
    print("Record solos and pair at the same volume, mic spot and settings; use --offset-a/-b to "
          "correct a solo recorded at another volume.")
    return 0


def cmd_analyze(a) -> int:
    from .measure import analyze, save_json
    r = analyze(a.both, a.left, a.right, target=a.target, lr_file=a.lr, mic_cal=a.mic_cal)
    if a.mic_cal:
        print(f"microphone calibration: {a.mic_cal}")
    print(f"{'Hz':>7s} {'measured':>9s} {'target':>7s} {'diff':>6s}")
    for f, row in r["third_octave"].items():
        d = row["measured_db"] - row["target_db"]
        print(f"{float(f):7.0f} {row['measured_db']:+9.1f} {row['target_db']:+7.1f} {d:+6.1f}")
    print(f"\noverall error vs the {a.target} target: {r['rms_error_db']:.2f} dB rms (25 Hz-16 kHz)")
    print("\nsuggested peaking filters (starting point only):")
    for s in r["suggested_peaks"]:
        print(f"  {s}")
    if "left_right" in r:
        print("\nleft/right levels (from separate recordings; no timing):")
        for band, d in r["left_right"]["left_minus_right_db"].items():
            print(f"  {band} Hz: left - right {d:+.1f} dB")
    if "lr_timing" in r:
        lt = r["lr_timing"]
        print(f"\nL/R timing (shared clock): right arrives {lt['right_minus_left_ms']:+.2f} ms after left "
              f"(per pair: {', '.join(f'{x:+.2f}' for x in lt['per_pair_ms'])}; "
              f"clock drift {lt['clock_drift_ppm']:+.0f} ppm)")
        for band, d in lt["left_minus_right_db"].items():
            print(f"  {band} Hz: left - right {d:+.1f} dB")
    if a.output:
        save_json(r, a.output)
        print(f"\nwrote {a.output}")
    if a.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed; skipping plot", file=sys.stderr)
        else:
            c = r["_curves"]
            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.semilogx(c["freqs"], c["average_db"], label="measured (average)")
            ax.semilogx(c["freqs"], c["target_db"], label=f"target: {a.target}", ls="--")
            ax.set_xlim(20, 20000); ax.set_ylim(-25, 15); ax.grid(True, which="both", alpha=.3)
            ax.set_xlabel("Hz"); ax.set_ylabel("dB"); ax.legend()
            fig.tight_layout(); fig.savefig(a.plot, dpi=130)
            print(f"wrote {a.plot}")
    return 0


# -------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ftools-audio",
                                description="Decode, tune and measure DSP amplifier VBF calibrations.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("info", help="show VBF header, blocks, slots and checksums")
    s.add_argument("file"); s.add_argument("--no-verify", action="store_true")
    s.set_defaults(fn=cmd_info)

    s = sub.add_parser("decode", help="decode the tune in a CARCFG file")
    s.add_argument("file"); s.add_argument("--slot", type=int)
    s.add_argument("-o", "--output", help="write the tune as JSON")
    s.add_argument("--json", action="store_true", help="print JSON instead of a summary")
    s.add_argument("--summary", action="store_true", help="also print the summary with -o")
    s.add_argument("--force", action="store_true", help="skip file-type detection")
    s.set_defaults(fn=cmd_decode)

    s = sub.add_parser("fir", help="analyse (and export) the FIR filter banks")
    s.add_argument("file"); s.add_argument("--slot", type=int)
    s.add_argument("--export", metavar="DIR", help="write each bank's taps as CSV")
    s.add_argument("--plot", help="write a PNG of the bank responses (needs matplotlib)")
    s.add_argument("--force", action="store_true", help="skip file-type detection")
    s.set_defaults(fn=cmd_fir)

    s = sub.add_parser("apply", help="apply a tune JSON to a CARCFG file")
    s.add_argument("base"); s.add_argument("tune")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--slot", type=int)
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--unsafe", action="store_true", help="relax safety limits (risk of speaker damage)")
    s.add_argument("--force", action="store_true", help="skip file-type detection")
    s.set_defaults(fn=cmd_apply)

    s = sub.add_parser("solo", help="write a copy of a tune that plays only some speaker groups")
    s.add_argument("base")
    s.add_argument("-o", "--output", required=True, help="output file, or a folder with --all or several --keep")
    s.add_argument("--keep", action="append", default=[],
                   help="group(s) to keep: sub, front-doors, tweeters, center, rear-doors, cargo; join with + to keep several in one file")
    s.add_argument("--all", action="store_true", help="one file per group")
    s.add_argument("--reference", choices=["tweeters"],
                   help="also keep this group playing, as the clock for CarCal_6_timing recordings")
    s.add_argument("--slot", type=int)
    s.add_argument("--force", action="store_true", help="skip file-type detection")
    s.set_defaults(fn=cmd_solo)

    s = sub.add_parser("diff", help="compare the tunes in two CARCFG files")
    s.add_argument("a"); s.add_argument("b"); s.add_argument("--slot", type=int)
    s.set_defaults(fn=cmd_diff)

    s = sub.add_parser("signals", help="write measurement test tracks")
    s.add_argument("outdir")
    s.set_defaults(fn=cmd_signals)

    s = sub.add_parser("analyze", help="analyse recordings of the test tracks")
    s.add_argument("--both", nargs="+", required=True, help="recordings of CarCal_1_both (1-5 positions)")
    s.add_argument("--left", help="recording of CarCal_2_left (centre position)")
    s.add_argument("--right", help="recording of CarCal_3_right (centre position)")
    s.add_argument("--lr", help="recording of CarCal_5_left_then_right (best for L/R timing)")
    s.add_argument("--target", default="reference", choices=["reference", "car", "flat"])
    s.add_argument("--mic-cal", help="microphone calibration file (e.g. Dayton iMM-6C .txt); "
                                     "its response is subtracted from the measurements")
    s.add_argument("-o", "--output", help="write results as JSON")
    s.add_argument("--plot", help="write a PNG plot (needs matplotlib)")
    s.set_defaults(fn=cmd_analyze)

    s = sub.add_parser("seats", help="score a tune at several seats and find EQ that helps them all")
    s.add_argument("--seat", nargs="+", action="append", required=True, metavar=("NAME", "WAV"),
                   help="a seat name then its recordings of CarCal_1_both (repeat for each seat)")
    s.add_argument("--weight", action="append", default=[], metavar="NAME=W",
                   help="how much a seat counts (default 1 each), e.g. driver=2")
    s.add_argument("--target", choices=["reference", "car", "flat"], default="car")
    s.add_argument("--mic-cal")
    s.add_argument("-o", "--output", help="write results as JSON")
    s.set_defaults(fn=cmd_seats)

    s = sub.add_parser("fit", help="correction filters for one speaker group from its solo recordings")
    s.add_argument("recordings", nargs="+", help="CarCal_1_both recordings of the group alone, one per position")
    s.add_argument("--band", type=float, nargs=2, required=True, metavar=("LO", "HI"),
                   help="the group's working range, e.g. 150 4000 for door woofers")
    s.add_argument("--bank", type=int, action="append", help="FIR bank(s) to write the filters to (repeat)")
    s.add_argument("--target", choices=["reference", "car", "flat"], default="car")
    s.add_argument("--mic-cal")
    s.add_argument("--position-weights", type=float, nargs="+")
    s.add_argument("--max-filters", type=int, default=6)
    s.add_argument("--max-cut", type=float, default=10.0)
    s.add_argument("--max-boost", type=float, default=3.0)
    s.add_argument("-o", "--output", help="write a tune file with the filters for --bank")
    s.set_defaults(fn=cmd_fit)

    s = sub.add_parser("timing", help="measured arrival times and best delays between speaker groups "
                                      "(CarCal_6_timing recordings with the tweeters as reference)")
    s.add_argument("--group", nargs="+", action="append", required=True, metavar=("NAME", "WAV"),
                   help="a group name then its recordings, one per position (repeat per group; the first is the reference)")
    s.add_argument("--fit", type=float, nargs=2, default=(40, 200), metavar=("LO", "HI"),
                   help="band the delay search optimises (default 40 200; keep it below 3000)")
    s.add_argument("--max-delay", type=float, default=4.0, help="largest delay change tried, ms")
    s.add_argument("--position-weights", type=float, nargs="+",
                   help="how much each position counts, in recording order (e.g. 2 1 1 1 for driver first)")
    s.add_argument("--mic-cal")
    s.set_defaults(fn=cmd_timing)

    s = sub.add_parser("pair", help="how two speaker groups add: solo A, solo B and both together")
    s.add_argument("solo_a"); s.add_argument("solo_b"); s.add_argument("pair")
    s.add_argument("--mic-cal")
    s.add_argument("--offset-a", type=float, default=0.0, help="dB to add to solo A (recorded at another volume)")
    s.add_argument("--offset-b", type=float, default=0.0, help="dB to add to solo B")
    s.add_argument("--fit", type=float, nargs=2, default=(40, 200), metavar=("LO", "HI"),
                   help="band (Hz) the delay/polarity search optimises, default 40 200")
    s.add_argument("--max-delay", type=float, default=6.0, help="largest delay change tried, ms")
    s.set_defaults(fn=cmd_pair)

    s = sub.add_parser("raw", help="show undecoded calibration tables (read-only)")
    s.add_argument("file")
    s.add_argument("--offset", help="slot-relative offset, e.g. 0x6B18; omit to list known tables")
    s.add_argument("--count", type=int, default=52, help="number of 32-bit words")
    s.add_argument("--cols", type=int, default=13)
    s.add_argument("--slot", type=int)
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_raw)

    s = sub.add_parser("compare", help="before/after difference of two recordings of the same test track")
    s.add_argument("before", help="recording made with the earlier tune")
    s.add_argument("after", help="recording made with the later tune")
    s.add_argument("--target", default="car", choices=["reference", "car", "flat"])
    s.add_argument("--mic-cal", help="microphone calibration file applied to both recordings")
    s.add_argument("--polarity", action="store_true",
                   help="also compare polarity band by band (shows which bands a change inverted)")
    s.set_defaults(fn=cmd_compare)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (VbfError, LayoutError, SafetyError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
