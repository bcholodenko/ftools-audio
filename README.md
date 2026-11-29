If you found this project useful and want to support it and future projects: [<img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" width="150">](https://buymeacoffee.com/bcholodenko)
# ftools-audio

A Python toolkit for decoding, editing and measuring the audio tuning stored
in DSP amplifier calibration (`.vbf`) files, so you can retune a factory
amplifier after changing speakers, or tune it toward a neutral reference
response.

It currently supports the **Sony 14-channel DSP amplifier car-configuration
file** (ECU 0x783, `sw_part_type = CARCFG`). Other layouts can be added; see
[Contributing](#contributing).

### Tested vehicles

| Vehicle | Audio system | Status |
|---|---|---|
| 2016 Ford Explorer Platinum | Sony Audio System (amp strategy GB5T-14C589-BH, car config GB5T-14C656-BD) | **Tested** |
| 2016–2019 Ford Explorer | Sony Audio System | Expected to work (same amplifier family); not yet confirmed |

Other vehicles and DSPs are untested. The tool checks the file type and refuses
files it doesn't recognise unless you pass `--force`.

> **Read the [disclaimer](#disclaimer) first.** Writing a bad calibration can
> damage speakers or leave a module needing recovery. Always keep the original
> file, and start at low volume after every flash.

## Features

- **VBF read/write.** Parses the header and blocks, verifies every block CRC-16
  and the header `file_checksum` (CRC-32), and recalculates both when writing.
  Every output file is re-parsed and verified before it is written.
- **Decode a tune** into readable values:
  - output levels (dB) and delays for 13 outputs, in two sound modes;
  - a 7-band parametric EQ per mode, recovered as type, frequency, Q and gain;
  - an 18-filter per-output crossover/EQ chain (high-pass, low-pass, peak);
  - the 8 FIR filter banks: type (minimum/linear phase), latency and
    response, with tap export to CSV.
- **Apply a tune** from a small JSON file. You give only the changes; values you
  don't mention are left untouched. Safety limits are enforced by default.
- **Edit FIR banks** while keeping their latency: apply EQ to an existing bank,
  scale, bypass, mute or import your own taps.
- **Diff** two calibration files at the tuning level instead of byte by byte.
- **Measure** the car: generate sweep and pink-noise test tracks, analyse phone
  or microphone recordings, compare them against a target curve, suggest EQ
  filters, and measure left/right arrival time and level.
- **Strategy files:** `info` checks the code checksum (16-bit byte sum) that DSP
  strategy files store at 0xFF8008.

## Installation

Requires Python 3.9+, numpy and scipy. `ffmpeg` is needed to analyse
non-WAV recordings (for example `.m4a` files from a phone), and matplotlib is
optional, for plots.

```sh
pip install .            # or: pip install -e ".[plot,test]"
ftools-audio --help
```

## Quick start

```sh
# What is this file? Which tuning slot is active? Are the checksums valid?
ftools-audio info GB5T-14C656-BD.VBF

# Human-readable summary of the active tune, or the full tune as JSON
ftools-audio decode GB5T-14C656-BD.VBF
ftools-audio decode GB5T-14C656-BD.VBF -o stock-tune.json

# Apply your changes; writes a new file and never overwrites the input
ftools-audio apply GB5T-14C656-BD.VBF my-tune.json -o my-tuned.VBF --dry-run
ftools-audio apply GB5T-14C656-BD.VBF my-tune.json -o my-tuned.VBF

# What changed between two calibrations?
ftools-audio diff GB5T-14C656-BD.VBF my-tuned.VBF
```

To flash a modified file with a module-programming tool, give it the part
number the tool expects (for example `GB5T-14C656-BD.VBF`) and keep the
original somewhere safe so you can always restore it.

## Tune file format

Every section is optional. Outputs are named (see `ftools-audio decode`).
`both_modes` applies to modes A and B; `modes.A` and `modes.B` target one mode.

```json
{
  "both_modes": {
    "levels_db":         {"front_right_tweeter": 1.0},
    "levels_delta_db":   {"subwoofer": 3.0},
    "delay_units":       {"center": 99},
    "delay_delta_units": {"front_left_door": 40},
    "eq": {"5": {"type": "peak", "freq": 80, "q": 2.0, "gain_db": -3.0}}
  },
  "modes": {"A": {"levels_db": {"center": 0.0}}},
  "output_filters": {"3": {"type": "highpass", "freq": 3500, "q": 0.707}},
  "fir_banks": {
    "2": {"op": "eq", "filters": [{"type": "peak", "freq": 5000, "q": 1.4, "gain_db": -2.0}]},
    "6": {"op": "bypass"}
  }
}
```

- **Filter types:** `peak`, `lowshelf`, `highshelf`, `lowpass`, `highpass`,
  `flat` (pass-through) and `mute`.
- **Lists or dicts:** `eq` and `output_filters` accept a list (position =
  index, `null` = leave alone) or a dict keyed by index.
- **Delays:** one unit is one sample at 44.1 kHz (22.7 µs); `delay_ms` and
  `delay_delta_ms` convert for you. The amp **mutes** an output whose delay is
  above its range (somewhere between 630 and 754), so delays are capped at 630
  units (14.3 ms), the highest factory value.
- **Filter accuracy:** filters are designed with the RBJ Audio EQ Cookbook
  formulas at 44.1 kHz. Regenerating existing factory filters from their
  decoded settings reproduces the stored coefficients to within 1 LSB of Q8.24,
  so the format is understood exactly.

### FIR banks

The car configuration holds eight FIR filters at slot offset +0x2B1C: five of
512 taps and three of 256 taps, Q8.24, at 44.1 kHz. `ftools-audio fir FILE`
lists them, `--export DIR` writes each bank's taps as CSV and `--plot out.png`
draws their responses.

| `op` | What it does |
|---|---|
| `eq` | Applies peak/shelf/pass `filters` on top of the existing bank. Linear-phase banks are corrected with zero phase (latency unchanged); minimum-phase banks with a minimum-phase correction. |
| `scale` | Changes the bank's gain by `gain_db`. |
| `bypass` | Replaces the bank with a flat response at its original latency, so time alignment is kept. |
| `mute` | All taps zero. |
| `taps` | Loads exactly the right number of taps from a `taps` list or a `file` (`.npy`, `.csv` or `.txt`, relative to the tune file). |

Limitations:

- **Resolution.** A 512-tap filter resolves about 86 Hz and a 256-tap filter
  about 172 Hz. An `eq` that the bank can't reproduce within 1.5 dB (above
  roughly 4 × that spacing) is refused; use a biquad EQ band instead.
- **Routing.** Which bank feeds which speaker is not yet known. Find it by
  muting one bank at a time and listening.
- **Mixed-phase banks.** Some factory banks (for example slot 1 bank 6) are
  neither minimum- nor linear-phase and usually can't be re-EQ'd within the
  error limit. `bypass`, `scale` or `taps` still work.

A complete example is in [`examples/example-tune.json`](examples/example-tune.json).

### Safety limits

`apply` refuses changes outside these limits unless you pass `--unsafe`:

| Limit | Default |
|---|---|
| Output level | ≤ +12 dB, and no more than +6 dB above the base file |
| EQ / shelf boost | ≤ +6 dB |
| Q | 0.2 to 20 |
| Frequency | 15 Hz to 20 kHz |
| Tweeter high-pass (output filter 3) | ≥ 1.5 kHz, and it can't be replaced by a non-high-pass filter |
| Delay | 0 to 630 units; larger values mute the output |
| FIR bank peak gain | ≤ +12 dB, and no more than +6 dB above the original bank |
| FIR `eq` accuracy | within 1.5 dB of the requested response |
| All filters | must be stable |

## Measuring your car

```sh
ftools-audio signals carcal/          # writes the test tracks below
```

| Track | Use |
|---|---|
| `CarCal_1_both` | Frequency response. Record it at about five positions around your head |
| `CarCal_2_left`, `CarCal_3_right` | Left/right level balance |
| `CarCal_5_left_then_right` | Left/right **timing**. Both sides in one recording, so they share a clock |
| `CarCal_4_pinknoise` | Listening checks |

Play the tracks from USB (Bluetooth compresses the audio) with tone controls
flat and speed-compensated volume off. Record at ear height in the listening
seat. A calibrated USB measurement microphone is best. A phone in a lossless
recording mode works between roughly 100 Hz and 10 kHz.

```sh
ftools-audio analyze \
  --both pos1.m4a pos2.m4a pos3.m4a pos4.m4a pos5.m4a \
  --left left.m4a --right right.m4a \
  --lr left_then_right.m4a \
  --target reference -o result.json --plot result.png \
  --mic-cal imm6c_1234567.txt          # optional
```

**Calibrated microphones.** `--mic-cal` reads the microphone's calibration
file (Dayton iMM-6C/UMM-6, miniDSP UMIK and REW-style `.txt` files: one
`frequency dB` pair per line; header lines are ignored) and removes the
microphone's own response from the results. With a USB-C phone microphone such
as the iMM-6C, record with an app that saves uncompressed WAV and has automatic
gain control and noise suppression switched off.

Targets: `reference` (+4 dB bass shelf, −0.7 dB/octave above 1 kHz), `car`
(+8 dB, −1.2 dB/octave) and `flat`. EQ suggestions are a starting point; boosts
are capped at +3 dB because deep dips are usually acoustic cancellations that EQ
can't fill. Measure again after every change.

## Status of the decoded layout

Everything here was worked out by comparing tuning slots and by in-car tests,
not from documentation.

| Item | Status |
|---|---|
| VBF container, CRCs, file checksum | Verified (byte-identical round trip) |
| Tuning slots, active-slot selection, AudioLevelID byte | Verified |
| Level table (Q8.24 linear gain) | Verified by listening tests |
| Front left/right door and tweeter output names | Verified by a mute test |
| Other output names (center, rear, sub, mid, rear tweeters) | Assumed from values and pairing |
| Main 7-band EQ per mode, coefficient layout | Verified (exact reproduction) |
| Per-output filter chain, coefficient layout | Verified (exact reproduction); which output each filter feeds is partly assumed |
| Which mode (A/B) corresponds to which menu setting | Likely: A = Stereo, B = Surround (a mode-B-only change was heard only in Surround) |
| Delay table unit | One sample at 44.1 kHz, verified by an in-car timing test. Values above 630–754 mute the output |
| FIR banks: location, length, Q8.24 format | Verified (stock banks decode as clean minimum- and linear-phase filters) |
| FIR banks: which output each bank feeds | 2016 Explorer (mute tests): 1 sub, 2 rear doors, 3 center (likely), 6 cargo surround, 7 front tweeters; front doors unresolved |
| Volume curve and limiter tables | Not decoded |

## Contributing

Measurements and test results that confirm or correct the assumed items are
very welcome, as are layouts for other amplifiers. Please never commit
manufacturer firmware or calibration files to this repository. Tests use
synthetic files. To run the optional real-file round-trip test locally:

```sh
FTOOLS_AUDIO_TEST_VBF=/path/to/file.VBF pytest
```

## Disclaimer

* No Affiliation: This project is completely independent and has no affiliation, association, authorization, endorsement, or official connection with Ford Motor Company, Lincoln Motor Company, Mazda Motor Corporation, Volvo Car Corporation, Jaguar Land Rover (JLR), Geely Auto, Sony Group Corporation, or any of their subsidiaries or affiliates.
* Trademarks: All product names, logos, brands, and trademarks (including "Ford", "Lincoln", "Mazda", "Volvo", "Jaguar", "Land Rover", "Geely", "Sony", and ".vbf") are the property of their respective owners. Their use in this project is strictly for asset identification and compatibility purposes and does not imply any endorsement or relationship.
* Use at Your Own Risk: This software is provided "as is" without warranty of any kind. The author assumes no responsibility for any damage, data loss, or bricked hardware caused by the use or misuse of this tool. Use of this software may void your vehicle's warranty.

## License

This project is licensed under the GNU General Public License v3.0 (GPLv3). See the `LICENSE` file for the full license text.
