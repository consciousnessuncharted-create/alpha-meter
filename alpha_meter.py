#!/usr/bin/env python3
"""
Alpha Meter - real-time EEG alpha-rhythm detector.

The complete signal pipeline, kept small and readable:
    stream  ->  window  ->  spectrum (FFT/Welch)  ->  alpha band power  ->  decision  ->  output

It reads one EEG channel (default O1, the Cyton's channel 7), measures how much
of the signal lives in the 8-12 Hz "alpha" band, and prints a live bar that
rises when alpha goes up. Close your eyes and relax -> alpha rises over the
back of the head -> the bar jumps and the state flips to "ALPHA UP".

Presentation layer:
    With the GUI on, alongside the text bar you also get:
      * a large pair of eyes that CLOSE when alpha is up (eyes-closed detected)
        and OPEN when it's low, drawn neon-on-black, and
      * an optional macOS voice that says "eyes closed" / "eyes open" the instant
        the state flips (only on the flip, never every frame).
    The decision logic is the same one the bar uses; the eyes and the voice are
    just two more output steps hanging off it.

Modes (same signal code, so the algorithm and the hardware can be debugged separately):
    --board synthetic   BrainFlow's fake signal generator. No hardware. Proves
                        the pipeline runs and the math is sane. (It won't show
                        real eyes-closed alpha; synthetic data is fake. It just
                        proves nothing crashes and the loop works.)
    --board cyton       A real Cyton over the USB dongle. The actual BCI.
    --demo              No board, no EEG. Fakes the eyes-closed/open state on a
                        timer to test the graphics + voice with nothing plugged in.

Presentation flags:
    --no-gui            text bar only, no eyes window (e.g. headless/offline).
    --mute              no voice.
    --voice NAME        which macOS 'say' voice to use (default Zarvox).

See README.md for setup and the recommended offline-first run order.

NOTE: the OpenBCI GUI and this script cannot share the dongle at the same time
(the serial port is exclusive). Quit the GUI before running --board cyton.
NOTE: the eyes window uses matplotlib's native macOS backend (not Tk, which is
broken on some macOS point-releases) and the voice needs macOS 'say'. Both
degrade gracefully: if either is missing you still get the text bar.
"""

import argparse
import glob
import math
import shutil
import subprocess
import sys
import time

import numpy as np
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from brainflow.data_filter import DataFilter, DetrendOperations, WindowOperations, NoiseTypes


# ---- Signal-processing parameters -----------------------------------------
WINDOW_SECONDS = 2.0      # how much recent signal each measurement uses
UPDATE_SECONDS = 0.25     # how often we recompute (4x per second)
ALPHA_BAND = (8.0, 12.0)  # the alpha rhythm
TOTAL_BAND = (2.0, 40.0)  # reference band we normalise against (excludes 60Hz mains)
BASELINE_SECONDS = 5.0    # eyes-OPEN calibration at the start
THRESHOLD_MULT = 1.5      # "alpha up" = relative alpha above 1.5x the baseline
NOTCH_HZ = 60             # mains notch for the live detector (60 NA / 50 EU / None off)

# ---- Display palette (neon-on-black) --------------------------------------
BG = "#0B0B14"
CYAN = "#19E3E8"
MAGENTA = "#F03FC9"
WHITE = "#FFFFFF"
MUTED = "#3A3A52"


def relative_alpha(window, sampling_rate):
    """Turn one window of raw EEG into a single number: alpha power / total power.

    Why RELATIVE (alpha/total) instead of raw alpha? Raw power drifts with
    contact, gel, amplitude. The ratio cancels most of that, so the threshold
    you set in calibration still means something a minute later.
    """
    data = np.ascontiguousarray(window, dtype=np.float64)

    # 1. Remove the DC offset / slow drift so it doesn't swamp the spectrum.
    DataFilter.detrend(data, DetrendOperations.CONSTANT.value)

    # 1b. Notch out mains hum (60 Hz NA / 50 Hz EU). It sits outside our 2-40 band
    #     so it barely moves the ratio, but with huge line pickup it cleans up
    #     spectral leakage and keeps the estimate steadier window to window.
    if NOTCH_HZ == 60:
        DataFilter.remove_environmental_noise(data, int(sampling_rate), NoiseTypes.SIXTY.value)
    elif NOTCH_HZ == 50:
        DataFilter.remove_environmental_noise(data, int(sampling_rate), NoiseTypes.FIFTY.value)

    # 2. Welch's method: chop the window into overlapping pieces, FFT each,
    #    average -> a stable power spectral density (PSD). nfft must be a power
    #    of two and <= the window length.
    # nfft must be a power of two and <= the window length. Pick the LARGEST
    # power of two that fits, so this also works for short (low-lag) windows.
    n = len(data)
    nfft = DataFilter.get_nearest_power_of_two(n)
    if nfft > n:
        nfft //= 2
    psd = DataFilter.get_psd_welch(
        data, nfft, nfft // 2, sampling_rate, WindowOperations.HANNING.value
    )

    # 3. Integrate the PSD over each band to get band power.
    alpha = DataFilter.get_band_power(psd, ALPHA_BAND[0], ALPHA_BAND[1])
    total = DataFilter.get_band_power(psd, TOTAL_BAND[0], TOTAL_BAND[1])
    return alpha / total if total > 0 else 0.0


def combined_relalpha(data, rows, sampling_rate, combine):
    """One score from one or two occipital channels.

    avg  -> mean of both (uncorrelated noise averages down: steadier estimate).
    min  -> the SMALLER channel must clear the bar (= BOTH must pass = strict AND;
            best artifact rejection, but a weak electrode can gate it).
    max  -> the LARGER channel passes (= either = OR).
    single (or one row) -> just that channel.
    Returning ONE number means calibration / hysteresis / adapt all stay unchanged.
    """
    vals = [relative_alpha(data[r], sampling_rate) for r in rows]
    if len(vals) == 1 or combine == "single":
        return vals[0]
    if combine == "min":
        return min(vals)
    if combine == "max":
        return max(vals)
    return sum(vals) / len(vals)  # avg


def _spectrum_metrics(window, sampling_rate):
    """Full band breakdown for ONE window, for --diagnose (not the live loop)."""
    data = np.ascontiguousarray(window, dtype=np.float64)
    DataFilter.detrend(data, DetrendOperations.CONSTANT.value)
    n = len(data)
    nfft = DataFilter.get_nearest_power_of_two(n)
    if nfft > n:
        nfft //= 2
    psd = DataFilter.get_psd_welch(data, nfft, nfft // 2, sampling_rate,
                                   WindowOperations.HANNING.value)
    alpha = DataFilter.get_band_power(psd, 8, 12)
    tw = DataFilter.get_band_power(psd, 2, 40)     # current wide reference
    tn = DataFilter.get_band_power(psd, 4, 15)     # proposed narrow reference
    emg = DataFilter.get_band_power(psd, 20, 40)   # EMG / high-freq proxy
    line = DataFilter.get_band_power(psd, 58, 62)  # 60 Hz mains
    ampl, freqs = psd[0], psd[1]
    mask = (freqs >= 7) & (freqs <= 13)
    peak = float(freqs[mask][int(np.argmax(ampl[mask]))]) if np.any(mask) else float("nan")
    return dict(rel_wide=alpha / tw if tw > 0 else 0.0,
                rel_narrow=alpha / tn if tn > 0 else 0.0,
                emg=emg, line=line, peak=peak)


def diagnose(args, board, eeg_channels, sampling_rate):
    """Capture eyes-open then eyes-closed and print a spectrum report so we can
    SEE what's limiting detection instead of guessing at thresholds."""
    win = int(2.0 * sampling_rate)  # force a 2s window for good frequency resolution
    chans = [args.channel, args.channel2]
    names = {7: "O1", 8: "O2"}

    def capture(secs):
        acc = {c: [] for c in chans}
        time.sleep(2.0)  # let the buffer fill
        t_end = time.time() + secs
        while time.time() < t_end:
            data = board.get_current_board_data(win)
            if data.shape[1] >= win:
                for c in chans:
                    acc[c].append(_spectrum_metrics(data[eeg_channels[c - 1]], sampling_rate))
            time.sleep(UPDATE_SECONDS)
        return {c: {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
                for c, ms in acc.items() if ms}

    print(f"\n=== DIAGNOSE 1/2: eyes OPEN {args.calibrate:.0f}s ===  relax, look around")
    op = capture(args.calibrate)
    print(f"=== DIAGNOSE 2/2: eyes CLOSED {args.calibrate:.0f}s ===  relax, eyes shut")
    cl = capture(args.calibrate)

    print("\n  phase   ch   alphaPk  rel(2-40)  rel(4-15)   EMG(20-40)    60Hz")
    for label, d in (("open", op), ("closed", cl)):
        for c in chans:
            if c in d:
                m = d[c]
                print(f"  {label:<6} {names.get(c, 'ch'+str(c)):<3}  {m['peak']:6.1f}   "
                      f"{m['rel_wide']:7.3f}    {m['rel_narrow']:7.3f}   {m['emg']:10.2f}  {m['line']:7.2f}")
    print("\n  separation (closed / open, higher = easier to detect):")
    for c in chans:
        if c in op and c in cl and op[c]['rel_wide'] > 0 and op[c]['rel_narrow'] > 0:
            sw = cl[c]['rel_wide'] / op[c]['rel_wide']
            sn = cl[c]['rel_narrow'] / op[c]['rel_narrow']
            print(f"    {names.get(c, 'ch'+str(c))}:  rel(2-40) {sw:.2f}x    rel(4-15) {sn:.2f}x")
    print("\n  HOW TO READ IT:")
    print("  - rel(4-15) separates better than rel(2-40)  -> EMG/60Hz is diluting you;")
    print("        rerun the detector with  --total-band 4 15")
    print("  - EMG(20-40) or 60Hz large                   -> contamination; re-gel, unclench jaw")
    print("  - alphaPk not ~8-12, or barely rises closed  -> signal/contact, not the algorithm")


def make_bar(value, lo, hi, width=40):
    """A little text VU-meter so you can SEE alpha move in real time."""
    frac = 0.0 if hi <= lo else max(0.0, min(1.0, (value - lo) / (hi - lo)))
    filled = int(frac * width)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


# ===========================================================================
#  Presentation layer: the funny voice + the pair of eyes.
#  Both are OPTIONAL and fail soft. They read the SAME decision the bar uses.
# ===========================================================================

class Voice:
    """Speaks 'eyes closed' / 'eyes open' through macOS 'say', non-blocking.

    Non-blocking matters: we Popen and walk away, so the audio plays while the
    EEG loop keeps sampling. We only speak on a STATE CHANGE, never every frame.
    """

    def __init__(self, voice="Zarvox", muted=False):
        self.voice = voice
        # available only if not muted AND the macOS 'say' binary exists
        self.enabled = (not muted) and (shutil.which("say") is not None)

    def _speak(self, text):
        if not self.enabled:
            return
        try:
            subprocess.Popen(
                ["say", "-v", self.voice, text],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except Exception:
            # never let the mouth break the brain: drop voice, keep running
            self.enabled = False

    def announce(self, closed):
        self._speak("eyes closed" if closed else "eyes open")

    def cue(self, text):
        """Speak a calibration cue, e.g. 'open your eyes' / 'close your eyes'."""
        self._speak(text)


class EyesDisplay:
    """A matplotlib window that draws a big pair of eyes: closed when alpha is up.

    Uses matplotlib's NATIVE macOS backend ('macosx'), NOT Tk. Tk's bundled
    framework refuses to run on some macOS point-releases, and the native
    backend sidesteps that entirely. We don't run a blocking event loop; the
    EEG loop calls .render(...) then .pump() ~4x/second, which is plenty smooth
    for opening and closing a pair of eyes.
    """

    W, H = 760, 500  # data-coordinate canvas (y is UP, matplotlib style)

    def __init__(self):
        # imported here so --no-gui / headless never needs matplotlib at all
        import matplotlib
        matplotlib.use("macosx")            # native Cocoa backend, no Tk
        import matplotlib.pyplot as plt
        from matplotlib.patches import Ellipse, Circle, Rectangle
        self.plt, self.Ellipse, self.Circle, self.Rectangle = plt, Ellipse, Circle, Rectangle
        self._np = np

        plt.ion()                            # interactive: draw without blocking
        self.fig, self.ax = plt.subplots(figsize=(7.6, 5.0))
        self.fig.canvas.manager.set_window_title("Alpha Meter - eyes")
        self.fig.patch.set_facecolor(BG)
        self.alive = True
        # closing the window flips us off cleanly
        self.fig.canvas.mpl_connect("close_event", lambda _e: setattr(self, "alive", False))
        self.fig.show()

    def _setup_axes(self):
        ax = self.ax
        ax.cla()
        ax.set_xlim(0, self.W)
        ax.set_ylim(0, self.H)
        ax.set_aspect("equal")               # circles stay round
        ax.axis("off")
        ax.set_facecolor(BG)

    def _eye(self, cx, cy, closed):
        ax, ew, eh = self.ax, 130, 84        # half-width / half-height of an open eye
        if closed:
            # a calm "‿" curve (a contented closed eye) + a few lashes
            t = self._np.linspace(-1, 1, 60)
            xs = cx + t * ew
            ys = cy - 22 * (1 - t ** 2)       # dips in the middle
            ax.plot(xs, ys, color=CYAN, lw=9, solid_capstyle="round", zorder=3)
            for dx in (-0.55, 0.0, 0.55):
                lx = cx + dx * ew
                ax.plot([lx, lx], [cy - 24, cy - 48], color=CYAN, lw=4,
                        solid_capstyle="round", zorder=3)
        else:
            # open: white almond, cyan iris, dark pupil, a little highlight
            ax.add_patch(self.Ellipse((cx, cy), 2 * ew, 2 * eh,
                                      facecolor=WHITE, edgecolor=CYAN, lw=4, zorder=2))
            ax.add_patch(self.Circle((cx, cy), 52, facecolor=CYAN, edgecolor="none", zorder=3))
            ax.add_patch(self.Circle((cx, cy), 26, facecolor=BG, edgecolor="none", zorder=4))
            ax.add_patch(self.Circle((cx + 14, cy + 22), 9, facecolor=WHITE, edgecolor="none", zorder=5))

    def render(self, closed, value, threshold, lo, hi, calibrating=False):
        if not self.alive:
            return
        ax = self.ax
        self._setup_axes()
        # the eyes (upper area)
        self._eye(220, 300, closed)
        self._eye(540, 300, closed)
        # state label
        if calibrating:
            label, col = "CALIBRATING  ·  keep eyes OPEN", MUTED
        elif closed:
            label, col = "EYES CLOSED   ·   alpha up", CYAN
        else:
            label, col = "EYES OPEN   ·   alpha low", MAGENTA
        ax.text(self.W / 2, 150, label, color=col, ha="center", va="center",
                fontsize=24, fontweight="bold")
        # a slim alpha bar with a threshold tick (echoes the text VU-meter)
        bx, by, bw, bh = 130, 70, self.W - 260, 24
        ax.add_patch(self.Rectangle((bx, by), bw, bh, facecolor="none",
                                    edgecolor=MUTED, lw=2))
        frac = 0.0 if hi <= lo else max(0.0, min(1.0, (value - lo) / (hi - lo)))
        if frac > 0:
            ax.add_patch(self.Rectangle((bx, by), bw * frac, bh,
                                        facecolor=(CYAN if closed else MAGENTA),
                                        edgecolor="none"))
        tfrac = 0.0 if hi <= lo else max(0.0, min(1.0, (threshold - lo) / (hi - lo)))
        tx = bx + bw * tfrac
        ax.plot([tx, tx], [by - 8, by + bh + 8], color=WHITE, lw=2)
        ax.text(self.W / 2, by - 24,
                f"rel-alpha {value:5.3f}    (threshold {threshold:5.3f})",
                color=MUTED, ha="center", va="center", fontsize=11)

    def pump(self):
        """Flush the native backend's events without a blocking show()."""
        if not self.alive:
            return
        try:
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
        except Exception:
            self.alive = False

    def close(self):
        try:
            self.plt.close(self.fig)
        except Exception:
            pass


def present(display, voice, last_closed, closed, value, threshold, lo, hi,
            text_state, calibrating=False):
    """Push one decision to all three outputs: text bar, eyes, voice.

    Returns the (possibly updated) last_closed so the caller can track flips.
    The voice fires ONLY when closed != last_closed, i.e. on the transition.
    """
    # 1. text bar (always on)
    print(f"\rrel-alpha {value:5.3f} {make_bar(value, lo, hi)} {text_state:34s}",
          end="", flush=True)
    # 2. eyes window
    if display is not None:
        display.render(closed, value, threshold, lo, hi, calibrating=calibrating)
        display.pump()
    # 3. voice: only on a real state change (and not during calibration)
    if (not calibrating) and voice is not None and closed != last_closed:
        voice.announce(closed)
    return closed


def run_demo(display, voice):
    """No board, no EEG: fake the state so you can test eyes + voice.

    Toggles eyes-closed/open every ~3 s and feeds plausible rel-alpha values,
    so the graphics animate and the voice fires on each flip. Ctrl-C to stop.
    """
    print("DEMO MODE - no hardware. Faking eyes-closed/open every ~3s. Ctrl-C to stop.\n")
    threshold, lo, hi = 0.30, 0.0, 0.60
    last_closed = None
    t0 = time.time()
    try:
        while display is None or display.alive:
            closed = int((time.time() - t0) // 3) % 2 == 1
            value = (0.45 if closed else 0.12) + 0.02 * np.sin(time.time() * 6)
            text_state = "ALPHA UP  (demo)" if closed else "alpha low (demo)"
            last_closed = present(display, voice, last_closed, closed, value,
                                  threshold, lo, hi, text_state)
            time.sleep(UPDATE_SECONDS)
    except KeyboardInterrupt:
        print("\nStopping demo.")


def build_display(args):
    """Create the eyes window (matplotlib macosx backend), or None. Fails soft."""
    if args.no_gui:
        return None
    try:
        return EyesDisplay()
    except Exception as e:
        print(f"(eyes window unavailable, text only: {e})")
        return None


def collect_relalpha(board, rows, sampling_rate, window_samples, seconds, combine):
    """Stream for `seconds` and return every combined-score value (terminal phase)."""
    vals = []
    t_end = time.time() + seconds
    while time.time() < t_end:
        data = board.get_current_board_data(window_samples)
        if data.shape[1] >= window_samples:
            vals.append(combined_relalpha(data, rows, sampling_rate, combine))
        time.sleep(UPDATE_SECONDS)
    return vals


def _ratio_thresholds(open_vals, args):
    """Simple, rigid: ON/OFF as fixed multiples of the eyes-open median."""
    base = float(np.median(open_vals)) if open_vals else 0.0
    on_th = base * args.threshold_mult
    off_th = base * min(args.off_mult, args.threshold_mult)  # OFF must sit <= ON
    how = f"median {base:.3f} x [{args.threshold_mult}, {args.off_mult}]"
    return on_th, off_th, base, how


def calibrate(args, board, rows, sampling_rate, window_samples, voice):
    """Compute (on_th, off_th). Terminal-only, before the eyes window opens.

    'ratio'    -> median x multiplier (rigid, simple).
    'twostate' -> measure eyes-OPEN and eyes-CLOSED distributions and place the
                  boundary where they actually separate, the hysteresis gap
                  scaled to your real contrast. Falls back to ratio if the two
                  states don't clearly separate (weak signal / didn't relax).
    """
    cal = args.calibrate

    # ---- phase 1: eyes OPEN (both modes need this) ---------------------
    print(f"\nCALIBRATION 1 - keep your EYES OPEN {cal:.0f}s, relax, look around a little...")
    if voice is not None:
        voice.cue("open your eyes")
    time.sleep(args.window)  # let the buffer fill with eyes-open data first
    open_vals = collect_relalpha(board, rows, sampling_rate, window_samples, cal, args.combine)

    if args.calib_mode == "ratio":
        on_th, off_th, base, how = _ratio_thresholds(open_vals, args)
        print(f"Calibrated (ratio): ON > {on_th:.3f}  OFF < {off_th:.3f}   [{how}]")
        return on_th, off_th, base

    # ---- phase 2: eyes CLOSED (twostate only) --------------------------
    print(f"CALIBRATION 2 - now CLOSE your eyes {cal:.0f}s and relax...")
    if voice is not None:
        voice.cue("close your eyes")
    time.sleep(args.window)  # flush the buffer so it holds eyes-closed data
    closed_vals = collect_relalpha(board, rows, sampling_rate, window_samples, cal, args.combine)
    if voice is not None:
        voice.cue("open your eyes")

    o_mu, o_sd = float(np.mean(open_vals)), float(np.std(open_vals)) + 1e-9
    c_mu, c_sd = float(np.mean(closed_vals)), float(np.std(closed_vals)) + 1e-9

    # If eyes-closed isn't clearly above eyes-open, the contrast is bad.
    if c_mu <= o_mu + 0.5 * o_sd:
        print(f"  [warn] eyes-closed ({c_mu:.3f}) not clearly above eyes-open "
              f"({o_mu:.3f} +/- {o_sd:.3f}). Weak contrast -> falling back to ratio.")
        on_th, off_th, base, how = _ratio_thresholds(open_vals, args)
        print(f"Calibrated (ratio fallback): ON > {on_th:.3f}  OFF < {off_th:.3f}   [{how}]")
        return on_th, off_th, base

    # Boundary = the std-weighted crossing of the two distributions: it lands
    # nearer the TIGHTER one, so a steady eyes-open lets a small rise trigger,
    # while a noisy eyes-open demands a bigger rise to be sure.
    boundary = o_mu + (c_mu - o_mu) * o_sd / (o_sd + c_sd)
    gap = c_mu - o_mu
    half = 0.15 * gap                    # hysteresis half-width, scaled to contrast
    on_th = min(boundary + half, c_mu)   # reachable: don't exceed typical closed
    off_th = max(boundary - half, o_mu)  # safe: don't sit down in eyes-open noise
    if off_th >= on_th:                  # guard a collapsed band
        on_th, off_th = boundary + 0.05 * gap, boundary - 0.05 * gap
    print(f"Calibrated (two-state): open {o_mu:.3f}+/-{o_sd - 1e-9:.3f} | "
          f"closed {c_mu:.3f}+/-{c_sd - 1e-9:.3f}")
    print(f"  boundary {boundary:.3f} -> ON > {on_th:.3f}  OFF < {off_th:.3f}  (gap {gap:.3f})")
    return on_th, off_th, o_mu


def main():
    ap = argparse.ArgumentParser(description="Alpha Meter - real-time EEG alpha-rhythm detector")
    ap.add_argument("--board", choices=["synthetic", "cyton"], default="synthetic")
    ap.add_argument("--serial-port", default="",
                    help="Cyton dongle port, e.g. /dev/cu.usbserial-XXXX (cyton only)")
    ap.add_argument("--channel", type=int, default=7,
                    help="1-based Cyton channel number (O1 = 7, O2 = 8)")
    ap.add_argument("--channel2", type=int, default=8,
                    help="second channel for --combine (O2 = 8); ignored when --combine single")
    ap.add_argument("--combine", choices=["single", "avg", "min", "max"], default="single",
                    help="fuse two occipital channels: avg (best SNR), min (BOTH must pass = strict AND), max (either = OR), single (one channel)")
    ap.add_argument("--window", type=float, default=1.0,
                    help="seconds of signal per measurement; SHORTER = less lag, noisier (default 1.0)")
    ap.add_argument("--smooth", type=float, default=0.4, metavar="SECONDS",
                    help="EMA time constant on the band-power output; cuts 1s-window jitter (default 0.4, 0 = off)")
    ap.add_argument("--dwell", type=float, default=0.4, metavar="SECONDS",
                    help="a state change must PERSIST this long to count; ignores rapid fluctuations (default 0.4, 0 = off)")
    ap.add_argument("--threshold-mult", type=float, default=2.1,
                    help="ON threshold = this x eyes-open baseline; raise to kill false positives (default 2.1)")
    ap.add_argument("--off-mult", type=float, default=1.3,
                    help="OFF threshold = this x baseline; the gap below --threshold-mult is the hysteresis that stops flicker (default 1.3)")
    ap.add_argument("--calibrate", type=float, default=10.0, metavar="SECONDS",
                    help="seconds per calibration phase at the start (default 10; longer = steadier)")
    ap.add_argument("--calib-mode", choices=["ratio", "twostate"], default="twostate",
                    help="twostate = learn the boundary from eyes-open AND eyes-closed (default, robust); ratio = median x multiplier (simple)")
    ap.add_argument("--adapt", action="store_true",
                    help="DYNAMIC threshold: track the eyes-open baseline live so ON/OFF follow drift (gel, fatigue)")
    ap.add_argument("--adapt-tau", type=float, default=30.0, metavar="SECONDS",
                    help="adaptation time constant; bigger = slower threshold drift (default 30s)")
    ap.add_argument("--alpha-band", type=float, nargs=2, metavar=("LO", "HI"),
                    help="alpha band in Hz (default 8 12)")
    ap.add_argument("--total-band", type=float, nargs=2, metavar=("LO", "HI"),
                    help="reference band for the ratio (default 2 40); NARROWING e.g. 4 15 excludes EMG/60Hz and often boosts separation")
    ap.add_argument("--diagnose", action="store_true",
                    help="don't detect: capture eyes-open vs eyes-closed and print a spectrum report (alpha peak, separation, EMG, 60Hz) to find the real problem")
    ap.add_argument("--notch", choices=["60", "50", "off"], default="60",
                    help="mains notch for the live detector (60 NA / 50 EU / off)")
    ap.add_argument("--demo", action="store_true",
                    help="no board: fake the state to test the eyes + voice")
    ap.add_argument("--no-gui", action="store_true", help="text bar only, no eyes window")
    ap.add_argument("--mute", action="store_true", help="no voice announcements")
    ap.add_argument("--voice", default="Zarvox",
                    help="macOS 'say' voice (Zarvox, Bubbles, Boing, Cellos, Trinoids, Bahh)")
    args = ap.parse_args()

    # let --alpha-band / --total-band / --notch override the feature definition
    global ALPHA_BAND, TOTAL_BAND, NOTCH_HZ
    if args.alpha_band:
        ALPHA_BAND = (args.alpha_band[0], args.alpha_band[1])
    if args.total_band:
        TOTAL_BAND = (args.total_band[0], args.total_band[1])
    NOTCH_HZ = None if args.notch == "off" else int(args.notch)

    # Voice is cheap and harmless, so build it now. The eyes WINDOW is
    # deliberately NOT created yet: for a real run we calibrate in the terminal
    # first and only pop the window once the baseline is locked (see below).
    voice = Voice(voice=args.voice, muted=args.mute)
    if not args.mute and not voice.enabled:
        print("(voice unavailable: 'say' not found; running silent)")

    # ---- demo short-circuit: no board, so pop the window right away ---------
    if args.demo:
        display = build_display(args)
        try:
            run_demo(display, voice)
        finally:
            if display is not None:
                display.close()
        return

    board_id = BoardIds.SYNTHETIC_BOARD if args.board == "synthetic" else BoardIds.CYTON_BOARD

    params = BrainFlowInputParams()
    if board_id == BoardIds.CYTON_BOARD:
        port = args.serial_port
        if not port:
            found = sorted(glob.glob("/dev/cu.usbserial-*"))
            if not found:
                sys.exit("No /dev/cu.usbserial-* found. Plug in the dongle, or pass --serial-port.")
            port = found[0]
            print(f"(auto-detected dongle: {port})")
        params.serial_port = port

    sampling_rate = BoardShim.get_sampling_rate(board_id)   # 250 for Cyton
    eeg_channels = BoardShim.get_eeg_channels(board_id)     # row indices in the buffer
    if not 1 <= args.channel <= len(eeg_channels):
        sys.exit(f"--channel must be 1..{len(eeg_channels)} for this board")
    rows = [eeg_channels[args.channel - 1]]                 # O1 -> channel 7 -> this row
    if args.combine != "single":
        if not 1 <= args.channel2 <= len(eeg_channels):
            sys.exit(f"--channel2 must be 1..{len(eeg_channels)} for this board")
        rows.append(eeg_channels[args.channel2 - 1])        # O2 -> channel 8
    window_samples = int(args.window * sampling_rate)

    def ch_name(c):
        return "O1" if c == 7 else "O2" if c == 8 else f"ch{c}"
    chans = ch_name(args.channel) if args.combine == "single" else \
        f"{args.combine}({ch_name(args.channel)}+{ch_name(args.channel2)})"

    board = BoardShim(board_id, params)
    print(f"Board: {args.board} | {sampling_rate} Hz | reading {chans}")

    display = None  # created AFTER calibration so the window pops with the live run
    board.prepare_session()
    board.start_stream()
    try:
        # ---- Diagnose short-circuit: measure, don't detect -----------------
        if args.diagnose:
            diagnose(args, board, eeg_channels, sampling_rate)
            return

        # ---- Calibrate (TERMINAL ONLY, no window yet) ----------------------
        on_th, off_th, base_open = calibrate(args, board, rows, sampling_rate,
                                             window_samples, voice)
        print("Calibration done. Opening the eyes window...")

        # The ON/OFF bars sit at fixed OFFSETS above the eyes-open baseline.
        # If --adapt is on, we slide that baseline live, so the bars ride along.
        on_off, off_off = on_th - base_open, off_th - base_open
        o_live = base_open
        adapt_a = (1.0 - math.exp(-UPDATE_SECONDS / args.adapt_tau)) if args.adapt else 0.0
        if args.adapt:
            print(f"Adaptive threshold ON (tau {args.adapt_tau:.0f}s): "
                  f"baseline tracks live, ON/OFF follow it.")

        # training is over -> NOW pop the eyes window for the live loop
        display = build_display(args)
        print("\nNow CLOSE YOUR EYES and relax. Watch the eyes (and the bar). Ctrl-C to stop.\n")

        # ---- Live BCI loop --------------------------------------------------
        lo, hi = 0.0, max(0.6, on_th * 2)  # bar scale (fixed so it doesn't jiggle)
        last_closed = None
        closed = False  # hysteresis state: ra>on_th flips ON, ra<off_th flips OFF
        ra_s = None     # smoothed band-power (EMA), if --smooth is on
        smooth_b = (1.0 - math.exp(-UPDATE_SECONDS / args.smooth)) if args.smooth > 0 else None
        pending, pending_since = None, 0.0  # dwell: a flip must persist before it counts
        while True:
            if display is not None and not display.alive:
                break  # user closed the eyes window
            data = board.get_current_board_data(window_samples)
            if data.shape[1] >= window_samples:
                ra_raw = combined_relalpha(data, rows, sampling_rate, args.combine)
                # smooth the OUTPUT: kills single-window jitter, keeps the fast
                # window. Adds ~--smooth seconds of lag, far less than a big window.
                if smooth_b is not None:
                    ra_s = ra_raw if ra_s is None else (1.0 - smooth_b) * ra_s + smooth_b * ra_raw
                    ra = ra_s
                else:
                    ra = ra_raw
                # hysteresis sets the instantaneous target: above ON -> closed,
                # below OFF -> open, inside the gap -> hold current state.
                if ra > on_th:
                    target = True
                elif ra < off_th:
                    target = False
                else:
                    target = closed
                # dwell: only COMMIT a change that persists --dwell seconds, so a
                # brief spike that crosses and falls right back is ignored.
                if target == closed:
                    pending = None                      # fluctuation didn't last
                else:
                    now = time.time()
                    if target != pending:
                        pending, pending_since = target, now
                    if now - pending_since >= args.dwell:
                        closed = target
                        pending = None
                text_state = ("ALPHA UP  (eyes closed / relaxed)" if closed
                              else "alpha low (eyes open)")
                last_closed = present(display, voice, last_closed, closed, ra,
                                      on_th, lo, hi, text_state)
                # adaptive baseline: nudge ONLY on clearly eyes-open frames
                # (state OFF and below the OFF bar), so eyes-closed can't drag
                # the threshold up and blind it. Slow EWMA = follows drift only.
                if args.adapt and (not closed) and ra < off_th:
                    o_live = (1.0 - adapt_a) * o_live + adapt_a * ra
                    on_th, off_th = o_live + on_off, o_live + off_off
            time.sleep(UPDATE_SECONDS)

    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        board.stop_stream()
        board.release_session()
        if display is not None:
            display.close()


if __name__ == "__main__":
    main()
