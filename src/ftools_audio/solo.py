"""Solo one or more speaker groups by setting every other output level to zero.

Version 1 muted groups through their output filters and FIR banks, but
in-car solo recordings (2016 Explorer, Dec 2026) showed the filter chains are
shared more than the one-at-a-time mute tests suggested: a doors-only file
left the front doors silent (one of filters 9, 0, 7 or 16 also feeds them,
most likely 7), and muting FIR bank 7 only lowered the tweeters by ~25 dB.

The per-output levels are applied at each amp channel, so zeroing a level
silences exactly that channel. Every output whose level is not kept is set
to zero in both modes; filters and FIR banks are left untouched, so the kept
group plays exactly as in the base tune.

Group -> level keys (all confirmed by solo recordings except the unused outputs). If a solo file
plays nothing, its group's keys are wrong, which is useful routing data.
"""
from __future__ import annotations

import math

from .dspamp import MODES, OUTPUT_KEYS, DspTune

GROUPS: dict[str, tuple[str, ...]] = {
    "sub": ("subwoofer",),
    "front-doors": ("front_left_door", "front_right_door"),
    "tweeters": ("front_left_tweeter", "front_right_tweeter"),
    "center": ("center",),
    "rear-doors": ("rear_left_door", "rear_right_door"),
    # rear_center drives both cargo-area surround speakers (confirmed by a
    # solo recording, Dec 2026)
    "cargo": ("rear_center",),
    # outputs with no speaker connected in this car (all at -18 to -20 dB)
    "unused": ("front_left_mid", "front_right_mid", "rear_left_tweeter", "rear_right_tweeter"),
}


def kept_outputs(keep: list[str]) -> set[str]:
    unknown = [g for g in keep if g not in GROUPS]
    if unknown:
        raise ValueError(f"unknown group(s) {unknown}; choose from {list(GROUPS)}")
    if not keep:
        raise ValueError("keep at least one group")
    return {o for g in keep for o in GROUPS[g]}


def apply_solo(dt: DspTune, keep: list[str], reference: str | None = None) -> list[str]:
    """Silence every output not in `keep` (plus the `reference` group, if any).

    With ``reference="tweeters"`` the tweeters keep playing as a timing
    reference for CarCal_6_timing recordings (`ftools-audio timing`).
    """
    kept = kept_outputs(keep + ([reference] if reference else []))
    log = []
    for mode in MODES:
        for out in OUTPUT_KEYS:
            if out in kept:
                continue
            if dt.get_level_db(mode, out) != -math.inf:
                dt.set_level_db(mode, out, -math.inf)
                log.append(f"mode {mode} level {out}: mute")
    return log
