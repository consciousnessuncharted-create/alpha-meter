# Alpha Meter

A small, real-time EEG alpha-rhythm detector for the [OpenBCI Cyton](https://docs.openbci.com/).
It reads one or two occipital channels, measures how much of the signal sits in the
8-12 Hz alpha band, and flips a state when alpha rises (the classic eyes-closed
response over the back of the head). Output is a live text bar, an optional
neon-on-black "eyes" window that closes when alpha is up, and an optional macOS voice.

## How it works

The whole thing is one short pipeline:

```
stream -> window -> spectrum (Welch PSD) -> alpha band power -> decision -> output
```

1. **Stream** raw EEG from the board (or a synthetic source).
2. **Window** the last ~1-2 seconds of signal.
3. **Spectrum**: detrend, optional mains notch (50/60 Hz), then Welch's method for a stable PSD.
4. **Relative alpha**: alpha-band power divided by total-band power. The ratio cancels
   most drift from contact and amplitude, so a calibrated threshold still means something
   a minute later.
5. **Decision**: a baseline calibration sets ON/OFF thresholds with hysteresis (plus a
   dwell timer) so the state doesn't flicker. An optional adaptive mode tracks baseline drift.
6. **Output**: a text VU-meter, the eyes window, and a voice cue, all driven by the same decision.

Two channels (O1 + O2) can be fused with `avg` (best SNR), `min` (both must pass),
`max` (either passes), or `single`.

## Hardware

- OpenBCI Cyton board + USB dongle (channels O1/O2 by default, i.e. board channels 7/8).
- Runs without hardware in `synthetic` and `demo` modes for development.

## Install

```bash
pip install -r requirements.txt
```

`numpy` and `brainflow` are required. `matplotlib` is optional and only used for the
eyes window (`--no-gui` skips it). The voice uses the macOS `say` command and is
skipped automatically off macOS or with `--mute`.

## Usage

Run offline first to confirm the pipeline, then go live.

```bash
# 1. Offline: synthetic signal, text only. Proves the math and the loop run.
python3 alpha_meter.py --board synthetic --no-gui --mute

# 2. Presentation test: no hardware, fakes the state to check the eyes + voice.
python3 alpha_meter.py --demo

# 3. Live: real Cyton over the dongle (auto-detects the serial port).
python3 alpha_meter.py --board cyton
```

Useful flags:

| Flag | What it does |
|------|--------------|
| `--combine avg\|min\|max\|single` | fuse O1 + O2 (default `single`) |
| `--window SECONDS` | signal per measurement; shorter = less lag, noisier |
| `--smooth SECONDS` | EMA on the band-power output to cut jitter |
| `--dwell SECONDS` | a state change must persist this long to count |
| `--calib-mode twostate\|ratio` | learn the boundary from eyes-open and eyes-closed, or a simple multiplier |
| `--adapt` | track the eyes-open baseline live so thresholds follow drift |
| `--total-band LO HI` | narrowing (e.g. `4 15`) excludes EMG/mains and often boosts separation |
| `--diagnose` | don't detect; print a spectrum report (alpha peak, separation, EMG, mains) |
| `--notch 60\|50\|off` | mains notch (60 Hz NA / 50 Hz EU) |
| `--no-gui` / `--mute` / `--voice NAME` | drop the eyes window / voice, or pick a macOS voice |

Run `python3 alpha_meter.py --help` for the full list.

## Notes

- The OpenBCI GUI and this script cannot share the dongle at the same time
  (the serial port is exclusive). Quit the GUI before a live run.
- The eyes window uses matplotlib's native macOS backend, not Tk, which is broken
  on some macOS point-releases. If matplotlib or the voice is missing, the text bar
  still works.

## License

MIT. See [LICENSE](LICENSE).
