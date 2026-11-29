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


def cmd_apply(a) -> int:
    if Path(a.output).resolve() == Path(a.base).resolve():
        print("refusing to overwrite the input file; choose another --output", file=sys.stderr)
        return 2
    v = _load(a.base)
    dt = DspTune(v, slot=a.slot, force=a.force)
    tune = json.loads(Path(a.tune).read_text())
    tune["_base_dir"] = str(Path(a.tune).resolve().parent)   # for FIR "file" paths
    limits = Limits.unsafe() if a.unsafe else Limits()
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


def cmd_diff(a) -> int:
    ta = DspTune(_load(a.a), slot=a.slot).decode()
    tb = DspTune(_load(a.b), slot=a.slot).decode()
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
    print(f"{n} difference(s)")
    return 0


def cmd_signals(a) -> int:
    from .measure import generate_signals
    for p in generate_signals(a.outdir):
        print(f"wrote {p}")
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
