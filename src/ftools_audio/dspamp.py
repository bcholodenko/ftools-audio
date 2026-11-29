# SPDX-License-Identifier: GPL-3.0-only
"""Tuning layout of the Sony 14-channel DSP amplifier car-configuration file.

Everything here was worked out by comparing tuning slots against each other
and against in-car measurements.  Items marked ``confidence="assumed"`` are
educated guesses; treat them as such.

Memory map of one CARCFG file (single block, 0xFA0000-0xFCFFFC):

* six 32 KiB *tuning slots* at 0xFA0000 + n*0x8000, each starting with an
  ASCII label (a part number or a placeholder such as ``3333-333333-33``).
  The slot whose label equals the file's ``sw_part_number`` is the tune used
  by that configuration.
* 0xFCFFF0: one byte that matches the ``AudioLevelID`` in the description.

Inside a slot (offsets relative to the slot start):

=========  =====================================================================
+0x0210    26 x Q8.24 linear gains: 13 outputs for mode A then 13 for mode B
+0x0280    26 x int32 delays, same order (one sample at 44.1 kHz; see DELAY_UNIT_US)
+0x02F0    14 biquads, layout b0 b1 b2 -a1 -a2: 7-band EQ mode A, then mode B
+0x2B1C    FIR banks: 5 x 512 + 3 x 256 Q8.24 taps (see fir.py)
+0x5F20    18 biquads, layout b2 b1 b0 -a2 -a1: per-output crossover/EQ chain
=========  =====================================================================

All values are 32-bit big-endian.  Filters run at 44.1 kHz.
"""
from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass

import numpy as np

from . import fir as firmod
from .biquad import Biquad, fit, from_q24, pack_words, to_q24, unpack_words
from .vbf import Vbf, VbfError

FS = 44100.0

SLOT_BASE = 0xFA0000
SLOT_SIZE = 0x8000
SLOT_COUNT = 6
AUDIO_LEVEL_ID_ADDR = 0xFCFFF0

OFF_LEVELS = 0x0210
OFF_DELAYS = 0x0280
OFF_MAIN_EQ = 0x02F0
OFF_FIR = 0x2B1C
OFF_OUTPUT_FILTERS = 0x5F20

OUTPUTS_PER_MODE = 13
MODES = ("A", "B")
EQ_BANDS_PER_MODE = 7
OUTPUT_FILTER_COUNT = 18
FIR_LENGTHS = (512, 512, 512, 512, 512, 256, 256, 256)

#: Delay unit: one sample at 44.1 kHz (22.7 us).  In-car test (2016 Explorer):
#: setting the front-left tweeter from 157 to 0 moved its arrival 4.2 ms earlier
#: (expected 3.6 ms; a 10 us unit could not exceed 1.6 ms).  Values above the
#: valid range (somewhere between 630 and 754) MUTE the output, so tune.Limits
#: caps delays at 630, the highest factory value.
DELAY_UNIT_US = 1e6 / 44100.0


@dataclass(frozen=True)
class Output:
    key: str
    label: str
    confidence: str     # "confirmed" (listening/measurement test) or "assumed"


OUTPUTS: tuple[Output, ...] = (
    Output("center", "Front center", "assumed"),
    Output("front_left_door", "Front left door woofer", "confirmed"),
    Output("front_right_door", "Front right door woofer", "confirmed"),
    Output("front_left_tweeter", "Front left tweeter", "confirmed"),
    Output("front_right_tweeter", "Front right tweeter", "confirmed"),
    Output("rear_left_door", "Rear left door", "assumed"),
    Output("rear_right_door", "Rear right door", "assumed"),
    Output("subwoofer", "Subwoofer", "assumed"),
    Output("front_left_mid", "Front left midrange", "assumed"),
    Output("front_right_mid", "Front right midrange", "assumed"),
    Output("rear_left_tweeter", "Rear left tweeter", "assumed"),
    Output("rear_right_tweeter", "Rear right tweeter", "assumed"),
    Output("rear_center", "Rear center", "assumed"),
)
OUTPUT_KEYS = tuple(o.key for o in OUTPUTS)

#: role hints for the per-output filter chain (index -> description)
OUTPUT_FILTER_HINTS = {
    3: "tweeter high-pass (assumed)",
    9: "subwoofer low-pass (assumed)",
    10: "subwoofer EQ (assumed)",
    11: "subwoofer EQ (assumed)",
}


class LayoutError(Exception):
    pass


def is_dsp_carcfg(vbf: Vbf) -> bool:
    return (vbf.ecu_address == 0x783 and (vbf.sw_part_type or "").upper() == "CARCFG"
            and any(b.contains(SLOT_BASE, SLOT_SIZE * SLOT_COUNT - 4) for b in vbf.blocks))


def audio_level_id_from_description(vbf: Vbf) -> int | None:
    m = re.search(r"AudioLevelID\s*=\s*(\d+)", vbf.description or "")
    return int(m.group(1)) if m else None


class DspTune:
    """Read/modify one tuning slot of a CARCFG VBF in place."""

    def __init__(self, vbf: Vbf, slot: int | None = None, force: bool = False):
        if not is_dsp_carcfg(vbf) and not force:
            raise LayoutError(
                "not a recognised DSP amplifier CARCFG file "
                "(ecu 0x783, sw_part_type CARCFG, block at 0xFA0000); use force=True to override")
        self.vbf = vbf
        self.slot = self._pick_slot() if slot is None else slot
        if not 0 <= self.slot < SLOT_COUNT:
            raise LayoutError(f"slot must be 0..{SLOT_COUNT - 1}")
        self.base = SLOT_BASE + self.slot * SLOT_SIZE

    # ----------------------------------------------------------- slots
    def slot_labels(self) -> list[str]:
        out = []
        for n in range(SLOT_COUNT):
            raw = self.vbf.read_mem(SLOT_BASE + n * SLOT_SIZE, 16)
            out.append(raw.split(b"\0", 1)[0].decode("ascii", "replace"))
        return out

    def _pick_slot(self) -> int:
        pn = (self.vbf.sw_part_number or "").strip()
        labels = self.slot_labels()
        if pn in labels:
            return labels.index(pn)
        raise LayoutError(f"no slot labelled {pn!r}; labels are {labels}. Pass slot=N explicitly.")

    @property
    def audio_level_id(self) -> int:
        return self.vbf.read_mem(AUDIO_LEVEL_ID_ADDR, 1)[0]

    # ------------------------------------------------------ raw helpers
    def _addr(self, off: int) -> int:
        return self.base + off

    def _rd_i32(self, off: int) -> int:
        return struct.unpack(">i", self.vbf.read_mem(self._addr(off), 4))[0]

    def _wr_i32(self, off: int, v: int) -> None:
        self.vbf.write_mem(self._addr(off), struct.pack(">i", v))

    def _rd_words(self, off: int, n: int) -> list[int]:
        return list(struct.unpack(f">{n}i", self.vbf.read_mem(self._addr(off), 4 * n)))

    def _wr_words(self, off: int, words) -> None:
        self.vbf.write_mem(self._addr(off), struct.pack(f">{len(words)}i", *words))

    @staticmethod
    def _index(mode: str, output: str) -> int:
        if mode not in MODES:
            raise LayoutError(f"mode must be one of {MODES}")
        if output not in OUTPUT_KEYS:
            raise LayoutError(f"unknown output {output!r}; choose from {OUTPUT_KEYS}")
        return MODES.index(mode) * OUTPUTS_PER_MODE + OUTPUT_KEYS.index(output)

    # ------------------------------------------------------------ levels
    def get_level_db(self, mode: str, output: str) -> float:
        g = from_q24(self._rd_i32(OFF_LEVELS + 4 * self._index(mode, output)))
        return 20 * math.log10(g) if g > 0 else -math.inf

    def set_level_db(self, mode: str, output: str, db: float) -> None:
        self._wr_i32(OFF_LEVELS + 4 * self._index(mode, output), to_q24(10 ** (db / 20)))

    # ------------------------------------------------------------ delays
    def get_delay_units(self, mode: str, output: str) -> int:
        return self._rd_i32(OFF_DELAYS + 4 * self._index(mode, output))

    def set_delay_units(self, mode: str, output: str, units: int) -> None:
        self._wr_i32(OFF_DELAYS + 4 * self._index(mode, output), int(units))

    # ---------------------------------------------------------- filters
    @staticmethod
    def _eq_off(mode: str, band: int) -> int:
        if not 0 <= band < EQ_BANDS_PER_MODE:
            raise LayoutError(f"band must be 0..{EQ_BANDS_PER_MODE - 1}")
        return OFF_MAIN_EQ + 20 * (MODES.index(mode) * EQ_BANDS_PER_MODE + band)

    def get_eq(self, mode: str, band: int) -> Biquad:
        return unpack_words(self._rd_words(self._eq_off(mode, band), 5), "b012_na12")

    def set_eq(self, mode: str, band: int, bq: Biquad) -> None:
        self._wr_words(self._eq_off(mode, band), pack_words(bq, "b012_na12"))

    @staticmethod
    def _of_off(index: int) -> int:
        if not 0 <= index < OUTPUT_FILTER_COUNT:
            raise LayoutError(f"output filter index must be 0..{OUTPUT_FILTER_COUNT - 1}")
        return OFF_OUTPUT_FILTERS + 20 * index

    def get_output_filter(self, index: int) -> Biquad:
        return unpack_words(self._rd_words(self._of_off(index), 5), "b210_na21")

    def set_output_filter(self, index: int, bq: Biquad) -> None:
        self._wr_words(self._of_off(index), pack_words(bq, "b210_na21"))

    # -------------------------------------------------------------- FIR
    @staticmethod
    def _fir_off(index: int) -> int:
        if not 0 <= index < len(FIR_LENGTHS):
            raise LayoutError(f"FIR bank must be 0..{len(FIR_LENGTHS) - 1}")
        return OFF_FIR + 4 * sum(FIR_LENGTHS[:index])

    def get_fir(self, index: int) -> np.ndarray:
        return np.array(self._rd_words(self._fir_off(index), FIR_LENGTHS[index]), float) / (1 << 24)

    def set_fir(self, index: int, taps) -> None:
        taps = np.asarray(taps, float)
        if taps.shape != (FIR_LENGTHS[index],):
            raise LayoutError(f"FIR bank {index} needs exactly {FIR_LENGTHS[index]} taps, got {taps.shape}")
        self._wr_words(self._fir_off(index), [to_q24(x) for x in taps])

    def fir_banks(self) -> list[np.ndarray]:
        return [self.get_fir(i) for i in range(len(FIR_LENGTHS))]

    # ----------------------------------------------------------- decode
    def decode(self) -> dict:
        """Return the tune as a JSON-serialisable dict (the tune-file format)."""
        modes = {}
        for m in MODES:
            levels = {o: _r(self.get_level_db(m, o), 2) for o in OUTPUT_KEYS}
            delays = {o: self.get_delay_units(m, o) for o in OUTPUT_KEYS}
            eq = []
            for b in range(EQ_BANDS_PER_MODE):
                eq.append(_describe(self.get_eq(m, b)))
            modes[m] = {"levels_db": levels, "delay_units": delays, "eq": eq}
        filters = []
        for i in range(OUTPUT_FILTER_COUNT):
            d = _describe(self.get_output_filter(i))
            if i in OUTPUT_FILTER_HINTS:
                d["hint"] = OUTPUT_FILTER_HINTS[i]
            filters.append(d)
        firs = []
        for i, h in enumerate(self.fir_banks()):
            d = firmod.analyze(h).as_dict()
            d["index"] = i
            firs.append(d)
        return {
            "format": "ftools-audio/dsp-carcfg-tune/1",
            "file": {"sw_part_number": self.vbf.sw_part_number,
                     "description": self.vbf.description,
                     "slot": self.slot, "slot_labels": self.slot_labels(),
                     "audio_level_id": self.audio_level_id},
            "units": {"delay_unit_us": round(DELAY_UNIT_US, 3), "sample_rate": FS},
            "modes": modes,
            "output_filters": filters,
            "fir_banks": firs,
        }


def _r(x: float, n: int):
    return x if not math.isfinite(x) else round(x, n)


def _describe(bq: Biquad) -> dict:
    if bq.is_zero():
        return {"type": "mute"}
    f = fit(bq, FS)
    if f is None:
        return {"type": "raw", "coefficients": [bq.b0, bq.b1, bq.b2, bq.a1, bq.a2],
                "stable": bq.is_stable()}
    return f.as_dict()


# ------------------------------------------------------------- strategy files
def strategy_code_checksum(vbf: Vbf) -> dict | None:
    """Check the 16-bit byte-sum the DSP strategy stores at 0xFF8008.

    Header at 0xFF8000: start (u32 LE), end (u32 LE), checksum (u16 LE) over
    [start, end).  Returns None if the header is not present.
    """
    try:
        hdr = vbf.read_mem(0xFF8000, 10)
    except VbfError:
        return None
    start, end, stored = struct.unpack("<IIH", hdr)
    if not (start < end and end - start < 0x100000):
        return None
    total = 0
    addr = start
    while addr < end:
        b = vbf.block_at(addr)
        chunk_end = min(end, b.end)
        total += sum(b.data[addr - b.start:chunk_end - b.start])
        addr = chunk_end
    calc = total & 0xFFFF
    return {"start": start, "end": end, "stored": stored, "computed": calc, "ok": calc == stored}
