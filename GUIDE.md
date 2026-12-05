# ftools-audio: a step-by-step tuning guide

This guide walks through a complete tuning session, from your first look at the
calibration file to per-speaker timing fixes. The [README](README.md) is the
reference (file format, safety limits, decoded layout); this is the workflow.

It is written from tuning a 2016 Ford Explorer Platinum with the Sony amplifier
and aftermarket speakers; the examples and lessons below come from that car.

> Read the README's [disclaimer](README.md#disclaimer) first. Keep the
> original calibration file, raise the volume slowly after every flash, and
> never publish manufacturer VBF files.

---

## 1. What you need

| Item | Notes |
|---|---|
| Python 3.9+ | `pip install .` in this folder (`pip install -e ".[plot,test]"` for plots and tests) |
| Your amp's calibration file | e.g. `GB5T-14C656-BD.VBF`. Keep an untouched copy |
| A way to flash it | Whatever module-programming tool you already use for this module |
| A measurement microphone | A calibrated USB mic (e.g. Dayton iMM-6C) plus its calibration `.txt` file. A phone's own mic is only good for timing and before/after comparisons |
| A recording app that saves uncompressed WAV | Automatic gain and noise suppression off |
| A USB stick | For playing the test tracks. Bluetooth compresses the audio |
| A battery charger or the engine running | Each session takes a while with the ignition on |

## 2. Look at your file

```sh
ftools-audio info GB5T-14C656-BD.VBF       # file type, active slot, checksums
ftools-audio decode GB5T-14C656-BD.VBF     # readable summary of the active tune
ftools-audio decode GB5T-14C656-BD.VBF -o stock.json   # the same as JSON
ftools-audio fir GB5T-14C656-BD.VBF        # the factory FIR correction filters
ftools-audio raw GB5T-14C656-BD.VBF        # undecoded tables and firmware sections
```

`decode` lists every output with its level and delay in both sound modes,
the 7-band main EQ per mode, the 18 output filters and the FIR banks. Read the
**output names** and how sure the tool is of each (`confirmed` / `assumed`):
an assumed name may drive a different speaker in your car (see step 8).

## 3. Set up the measurement

Make the test tracks once and copy them to the USB stick:

```sh
ftools-audio signals carcal/
```

`CarCal_1_both` is the one you will use most: a frequency-response sweep played
on both sides.

**Settings in the car** (keep them identical for every recording):

- Bass, treble, fader and balance at their middle positions; speed-compensated volume off.
- The same sound mode (Stereo or Surround) and the same volume (e.g. 12 on the Explorer).
- The same car state: engine running, or engine off with a charger connected. The supply voltage changes how loud the amp can play.
- Doors closed, blower off.

**The microphone:**

- Mount it at the listening position, at ear height, between where your ears would be.
  Measure where people actually sit: on the Explorer the driver's seat measured
  more than 1 dB better than the passenger headrest for the same tune. To tune
  for several seats, measure them all (step 7a).
- Point it forward (at the windshield) when the calibration file is the usual 0° file.
- Clamp it (a phone mount on the headrest posts works). Don't hand-hold it.
- **Don't move it during a session.** Comparisons are only fair from the same spot.
- Sitting in the car is fine if someone always will be. Keep still and quiet while recording.

**Check the mic is really in use.** Tap the mic tip at the start of each
recording. A recording made by the phone's own mic instead shows about 20 dB less deep
bass and may be saved at a different sample rate. On the Explorer, one
recording came out at 48 kHz instead of 44.1 kHz because the mic wasn't connected.

**Name files consistently**, e.g. `v2_stereo_v12_driver.wav`: tune version, mode,
volume, position.

## 4. Measure the starting point

```sh
ftools-audio analyze --both stock_stereo_v12.wav --target car \
    --mic-cal iMM-6C_1234567.txt -o stock.json --plot stock.png
```

What you get:

- A third-octave table of the measured response against the **target**:
  - `car` is an in-car listener-preference curve: about +11 dB bass shelf below 100 Hz, gently falling treble.
  - `reference` is milder.
  - `flat` is flat.
- **Overall error**: one number, in dB rms from 25 Hz to 16 kHz. Lower is better. Use it to rank tunes.
- **Suggested peaking filters**: a starting point, not a recipe.

How to read it:

- **Broad regions** that are too high or too low (a whole octave or more) are EQ problems. Fix them with the main EQ.
- **Narrow, deep dips** (one band, −6 dB or more) are usually two speakers cancelling,
  or a cabin resonance. EQ can't fill them. Boosting just wastes amplifier power.
  Use step 8.
- **Repeatability is about ±2 dB per band** between sessions. Don't chase
  single-band changes smaller than that. Look at the overall error and at regions.

## 5. Write a tune file

A tune is a small JSON file holding only what you want to change. Everything
not mentioned stays as it is in the file you apply it to, so build each tune on
the previous one.

```json
{
  "output_names": 2,
  "_comment": "What this tune changes and why. Write it for yourself in six months.",
  "both_modes": {
    "levels_db": {"subwoofer": 8.5},
    "eq": {"5": {"type": "peak", "freq": 80, "q": 2.0, "gain_db": -2.0}}
  },
  "modes": {
    "A": {"eq": {"6": {"type": "highshelf", "freq": 10000, "q": 0.707, "gain_db": -2.5}}},
    "B": {"delay_units": {"center": 117}}
  },
  "output_filters": {"0": {"type": "highpass", "freq": 200, "q": 0.707}},
  "fir_banks": {"3": {"op": "eq", "filters": [{"type": "peak", "freq": 4500, "q": 1.5, "gain_db": -5}]}}
}
```

| What you want | Where | Notes |
|---|---|---|
| Change a speaker's level | `levels_db` (absolute) or `levels_delta_db` (relative) | Per output name |
| Change timing | `delay_units` (samples, 22.7 µs each at 44.1 kHz) or `delay_ms` | Values above about 630 units **mute** the output. The tool refuses them |
| Tone for the whole system | `eq`, bands 0–6, per mode | `peak`, `lowshelf`, `highshelf`, `flat` |
| Crossover or EQ for one speaker group | `output_filters` (0–17) | `highpass`, `lowpass`, `peak`, `flat`, `mute` |
| Flip one speaker group's polarity | `output_filters` with `"type": "raw"` and that filter's coefficients with b0, b1, b2 negated | Copy the filter's coefficients from `decode -o`, e.g. `{"9": {"type": "raw", "coefficients": [-b0, -b1, -b2, a1, a2]}}` |
| Reshape a factory correction filter | `fir_banks` op `eq`, `scale`, `bypass`, `mute` or `taps` | `eq` keeps the bank's latency |

`"output_names": 2` marks the tune as written with the corrected front
door/tweeter names. `apply` warns when a tune names those outputs without it,
because tunes written before December 2026 used them the other way round.

**Safety limits** (see the README) stop large boosts, steep level jumps,
low tweeter high-passes and muting delays. `--unsafe` relaxes them. Don't use it unless
you know why a limit applies.

## 6. Build, check, flash, listen

```sh
ftools-audio apply v1.VBF changes.json -o v2.VBF --dry-run   # show what would change
ftools-audio apply v1.VBF changes.json -o v2.VBF
ftools-audio diff  v1.VBF v2.VBF                              # confirm exactly what changed
```

**Always read the `diff` before flashing.** It is the last check that the tune
does what you meant. On the Explorer it caught an EQ change aimed at the wrong
band. Then:

1. Rename or copy the file to the name your flashing tool expects, and flash it.
2. Start at low volume, check every speaker plays, then raise it.
3. Listen to music you know well, especially vocals, before measuring.

## 7. Measure again and compare

```sh
ftools-audio analyze --both v2_stereo_v12.wav --target car --mic-cal cal.txt
ftools-audio compare v1_stereo_v12.wav v2_stereo_v12.wav --mic-cal cal.txt
```

`compare` prints both overall errors, the third-octave change and the average
change per region. `--polarity` adds which bands a change inverted, useful
after polarity edits.

**Your ears decide between close results.** Measurements come from one point.
The Explorer's preferred center timing measured worse at the passenger headrest
but better at the driver's head, where it was being judged.

## 7a. Tuning for several seats

A tune that's perfect at one head position can be poor two seats away. To tune
for the driver, the front passenger and the rear passengers together, measure
**every seat after every change** and let `seats` decide what EQ can fix for
all of them.

### Recording protocol (Stereo, same volume, same car state)

| Seat | Positions | File names |
|---|---|---|
| Driver | 3: head center, 15 cm left, 15 cm right | `v2_driver_c.wav`, `v2_driver_l.wav`, `v2_driver_r.wav` |
| Front passenger | 2: head center, 15 cm toward the window | `v2_pass_c.wav`, `v2_pass_w.wav` |
| Rear (2nd row) | 2: behind the driver, behind the passenger | `v2_rear_l.wav`, `v2_rear_r.wav` |

- Mic at ear height and pointing forward at every position.
- Use the **same marked positions every session** (a strip of tape on each
  headrest, a ruler for the 15 cm offsets). Comparisons between tunes are only
  fair from the same points.
- With nobody in the measured seat, sit somewhere that isn't being measured, or
  outside, and keep still.
- Optional: the same set in Surround, at least the driver and rear.

### Analyse

```sh
ftools-audio seats --mic-cal cal.txt --target car \
    --seat driver v2_driver_c.wav v2_driver_l.wav v2_driver_r.wav \
    --seat passenger v2_pass_c.wav v2_pass_w.wav \
    --seat rear v2_rear_l.wav v2_rear_r.wav \
    --weight driver=2 -o v2_seats.json
```

The recordings for each seat are averaged, and each seat is scored on its own.
You get:

- **Per-seat error and loudness.** A rear seat a few dB quieter than the front is
  normal. Large imbalances are fixed with levels, not EQ.
- **Combined error:** the seat errors weighted by `--weight` (default 1 each).
  **Use this number to rank tunes.**
- **A verdict per band:**

| Verdict | Meaning | Action |
|---|---|---|
| fix for everyone | All seats err the same way by a similar amount | EQ it: the suggestions only use these bands |
| seats disagree | One seat is high, another low | Don't EQ: it would trade one seat against another. Timing may help |
| seat-specific | Seats differ by 6 dB or more | Don't EQ |
| dip at a seat: likely cancellation | A seat is 6 dB or more low | Don't boost. Fix with timing/polarity, or accept it |
| shared but unequal | Same direction, different amounts | A gentle EQ toward the smaller error is safe |

For timing changes (`pair`, A/B tests), judge with the combined error and by
listening from more than one seat. A delay that helps the driver can move a
cancellation onto the passenger.

## 8. Per-speaker work: solo and pair recordings

When a problem can't be fixed with EQ (narrow dips, a hollow or harsh
region), find out which speakers are fighting.

### Make solo files

```sh
ftools-audio solo v2.VBF --all -o solo/                        # one file per group
ftools-audio solo v2.VBF --keep sub+front-doors -o solo/sub+doors.VBF
ftools-audio solo v2.VBF --keep center+front-doors -o solo/center+doors.VBF
```

Groups: `sub`, `front-doors`, `tweeters`, `center`, `rear-doors`, `cargo` (rear_center), `unused`.
Each file sets every other output's level to zero and leaves all filters
untouched, so the kept speakers play exactly as in the tune.

**Listen to each solo file before recording it.** If the wrong speaker plays,
or nothing plays, that output's name is wrong for your car. That's useful: on the
Explorer, a "front doors" solo played only the tweeters, which showed the two
names were swapped. (Muting by filter instead of by level fails, because
several speakers share filter chains.)

### Record and analyse a pair

Record three files at the same volume and mic position: group A alone, group B
alone, and both together. Then:

```sh
ftools-audio pair S_sub.wav S_doors.wav S_sub+doors.wav --mic-cal cal.txt
ftools-audio pair S_center.wav S_doors.wav S_center+doors.wav --mic-cal cal.txt --fit 150 800
ftools-audio pair S_doors.wav S_tweeters.wav S_doors+tweeters.wav --mic-cal cal.txt --fit 2000 8000
```

For each band it shows whether the two groups **add**, **add in phase** or
**cancel**, and the angle between them. It then suggests the polarity or delay
change for group B that makes them add best.

- `--fit LO HI` sets the band to optimise: the crossover region of the two groups.
- `--offset-a/--offset-b` correct a solo recorded at the wrong volume. Above
  ~8 kHz only the tweeters play, so compare a tweeter solo with the pair there to find the offset.
- **Record the solos on the same tune as the pair.** A solo from an older tune
  can be adjusted, but the result is less reliable.

### Measure timing directly (recommended)

`pair` has to infer phase from levels, so it can't tell which direction a delay
should go. The `timing` command measures it. Every recording carries a shared
clock: track `CarCal_6_timing` plays a short 11–17 kHz chirp before each sweep,
and only the tweeters can play it. Keep the tweeters on in every solo file:

```sh
ftools-audio signals carcal/                     # includes CarCal_6_timing.wav
for g in sub front-doors center rear-doors; do
  ftools-audio solo v2.VBF --keep $g --reference tweeters -o v2_TIMING-$g.VBF
done
```

Flash each file in turn and record `CarCal_6_timing` at the same positions for
every group (e.g. driver, passenger, rear). Then:

```sh
ftools-audio timing --mic-cal cal.txt --fit 40 200 \
    --group front-doors D_drv.wav D_pas.wav D_rear.wav \
    --group sub         S_drv.wav S_pas.wav S_rear.wav
ftools-audio timing --mic-cal cal.txt --fit 150 800 \
    --group front-doors D_drv.wav D_pas.wav D_rear.wav \
    --group center      C_drv.wav C_pas.wav C_rear.wav
```

It prints each group's arrival time after the tweeters at every position, and
the delay change (in ms and units, with its direction) that makes each group
add best with the first one, averaged over the positions. Keep `--fit` below
about 3 kHz, since the tweeters also play the sweep above that, and don't
change the tweeters' delay during a round. Tweeter timing itself can't be
measured this way. Use `pair` for that.

### Rebuild a speaker's correction filter (`fit`)

Sony's FIR banks were designed for the factory speakers. `fit` designs a
gentle correction for a speaker group from its solo recordings at several
seats, as peaking filters applied to the group's FIR bank (its latency is
kept, so tuned timing stays put):

```sh
ftools-audio fit S_tw_drv.wav S_tw_pas.wav S_tw_rl.wav S_tw_rr.wav \
    --band 4000 16000 --bank 7 --position-weights 2 1 1 1 \
    --mic-cal cal.txt -o tune-tweeters.json
```

It corrects only errors that every position shares (same direction, within
4 dB, at least 1/3 octave wide), never boosts into a dip, cuts up to 10 dB and
boosts up to 3 dB, and prints the predicted error before and after at every
position. "None" is a valid answer: on the Explorer the door woofers' errors
differed so much between seats that no speaker correction would help them.
Banks shared by two speaker groups (bank 1: sub + doors, bank 6: cargo +
doors) change both groups. Keep `--band` above the other group's range, and
check the printed "largest effect below the band".

### Turn it into an A/B test

Levels alone can't tell whether a delay should go one way or the other, so
`pair` gives two candidates. Build both and let the car decide:

1. Make two tunes that differ only in that one change (e.g. `center-earlier.json`
   moves the center 0.4 ms earlier, `center-later.json` 0.4 ms later).
2. Record both from the same spot and listen to both.
3. The right one usually sounds clearly better. The wrong one sounds clearly worse.
4. Keep the winner and note the result in its `_comment`.

If two versions measure within about 1 dB of each other in the region they
change, the change doesn't matter audibly. Keep the simpler one. (On the
Explorer, moving the tweeters ±0.5 ms made no measurable difference.)

### Delay or polarity?

- A **polarity flip** fixes a cancellation that covers a wide range. A **delay**
  is needed when the cancellation moves when you flip polarity. On the Explorer,
  flipping the center moved its dip from 250 Hz to 315–400 Hz. That is a timing offset.
- Delaying one speaker moves it relative to *every* other speaker it overlaps.
  To shift A against B without disturbing the rest, delay A. If A is already at its
  minimum delay, delay everything except A.

## 9. A suggested order

1. Measure the stock tune (step 4) so you have a baseline.
2. Set levels and the main EQ for the broad balance (bass shelf, smooth midrange, falling treble).
3. Set crossovers (`output_filters`) to suit your speakers, e.g. high-pass small speakers above where they strain.
4. Fix sub-to-front timing with a sub/doors pair: the biggest bass gain.
5. Fix center-to-doors timing with a center/doors pair: vocal warmth and focus.
6. Check woofer-to-tweeter timing with a doors/tweeters pair.
7. Trim the EQ again from multi-seat recordings (step 7a).
8. Only then consider replacing the factory FIR correction filters, which were designed for the factory speakers.

Change one kind of thing per round. When a round has two variants, change
nothing else between them.

## 10. Troubleshooting

| Symptom | Likely cause |
|---|---|
| A speaker went silent after a tune | A delay above its output's range: about 630 units for most outputs, but the subwoofer went silent at 122 (89 is the highest known to play). The tool refuses both. Or a `mute` filter, or a level of zero |
| Deep bass (below 50 Hz) gone, 63–100 Hz normal | The sub isn't playing: check its delay first |
| A solo file plays the wrong speaker, or nothing | That output's name is wrong for your car. Note what played and correct the name |
| Deep bass about 20 dB lower than usual | The recording used the phone's mic, not the measurement mic |
| A recording has a different sample rate from the rest | Same as above: check the mic was connected |
| Big single-band changes with no tune change there | Normal session-to-session variation (about ±2 dB), or the mic moved |
| `apply` warns about output names | The tune names front door/tweeter outputs without `"output_names": 2`. Check the names, then add it |
| An FIR `eq` edit is refused | The bank's length can't reach the requested shape within 1.5 dB. Use a gentler filter or a higher frequency |
| A buzz only during the sweep | A loose trim panel resonating at one frequency. Music rarely excites it |

## 11. What helped most on the test car

- **A calibrated mic:** a phone's own mic had understated the deep bass by about 8–10 dB, so the bass had been tuned too high.
- **The sub's polarity:** flipping it gave much fuller bass.
- **The center channel:** taming its boxiness and upper-mid peak, raising its high-pass to stop a buzz, and playing it louder than the doors put vocals on the dash.
- **Timing between groups:** delaying the sub filled a cancellation with the door woofers. Some timing choices helped one seat and hurt another, so confirm every timing change at all seats.
- **Speaker corrections from solo recordings:** worthwhile for the tweeters, but not for the door woofers, whose errors came from the cabin and differed by seat.
