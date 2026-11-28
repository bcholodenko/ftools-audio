# SPDX-License-Identifier: GPL-3.0-only
"""Synthetic fixtures.  No manufacturer data is included in this repository."""
import struct

import pytest

from ftools_audio.biquad import Q24_ONE
from ftools_audio.dspamp import (FIR_LENGTHS, OFF_DELAYS, OFF_FIR, OFF_LEVELS, OFF_MAIN_EQ,
                                OFF_OUTPUT_FILTERS, SLOT_BASE, SLOT_COUNT, SLOT_SIZE)
from ftools_audio.vbf import Vbf, VbfBlock

PART = "TEST-14C656-AA"

HEADER = f"""vbf_version = 2.4;

header {{
    // synthetic test file
       description = {{ "AudioLevelID=7" }};
       sw_part_number = "{PART}";
       sw_part_type = CARCFG;
       network = CAN_HS;
       ecu_address = 0x783;
       frame_format = CAN_STANDARD;
       erase = {{ {{ 0x00fa0000, 0x00030000 }} }};
       file_checksum = 0x00000000;
}}"""


def make_carcfg() -> Vbf:
    data = bytearray(SLOT_SIZE * SLOT_COUNT - 4)
    labels = ["0000-000000-00", PART, "OTHR-14C656-AA", "3333-333333-33",
              "4444-444444-44", "5555-555555-55"]
    for n, lab in enumerate(labels):
        base = n * SLOT_SIZE
        data[base:base + len(lab)] = lab.encode()
        for i in range(26):
            struct.pack_into(">i", data, base + OFF_LEVELS + 4 * i, Q24_ONE)
            struct.pack_into(">i", data, base + OFF_DELAYS + 4 * i, 1)
        for k in range(14):
            struct.pack_into(">5i", data, base + OFF_MAIN_EQ + 20 * k, Q24_ONE, 0, 0, 0, 0)
        for k in range(18):  # reversed layout identity: b2 b1 b0 -a2 -a1
            struct.pack_into(">5i", data, base + OFF_OUTPUT_FILTERS + 20 * k, 0, 0, Q24_ONE, 0, 0)
        off = base + OFF_FIR
        for i, n in enumerate(FIR_LENGTHS):   # bank 0 unused (zero), others unit impulses
            if i:
                struct.pack_into(">i", data, off, Q24_ONE)
            off += 4 * n
    data[0xFCFFF0 - SLOT_BASE] = 7
    v = Vbf(HEADER, [VbfBlock(SLOT_BASE, data)])
    return Vbf.from_bytes(v.to_bytes())   # normalises the header checksum


@pytest.fixture
def carcfg() -> Vbf:
    return make_carcfg()
