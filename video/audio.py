#!/usr/bin/env python3
"""
CuckooChime promo soundtrack - built around the app's own recorded chimes.

The five sounds in CuckooChimeApp/app/src/main/res/raw/ are the product. A promo
that paraphrases them with synthesis is advertising a different app, so these
are used verbatim: decoded, trimmed, level-matched and placed. Only the
accompaniment (pad, music box, mechanism) is synthesised, and it is deliberately
thin so it never masks a chime.

Why the accompaniment is tuned the way it is
--------------------------------------------
The real cuckoo is C6 -> G#5, a *falling* major third. That fixes the harmony:
a C major bed sits under it without grinding, because C is the cuckoo's own
tonic and G# is the leading tone resolving home. An earlier version synthesised
a rising E5-F#5/A5-B5 call over a D major bed - musically tidy, but it was
inventing a sound the app does not make, and the invented bird sat in a
different key from the real one. Thinner bed, real chimes, no invented bird.

Levels are matched by RMS (the app itself offers a chime-volume slider, so
relative loudness is a product behaviour), then a per-file trim keeps the
attack transient intact.
"""

import os
import subprocess
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
APP_RAW = "/home/warenix/code/github/CuckooChime/CuckooChimeApp/app/src/main/res/raw"
BUILD = os.path.join(HERE, "build")
APP_WAV = os.path.join(BUILD, "app")

SR = 48000
DUR = 36.0
N = int(SR * DUR)
RNG = np.random.default_rng(20260914)

# C major, matching the real cuckoo's C6 -> G#5. See module docstring.
C2, G2 = 65.41, 98.00
C3, D3, E3, G3, A3 = 130.81, 146.83, 164.81, 196.00, 220.00
C4, D4, E4, F4, G4, A4 = 261.63, 293.66, 329.63, 349.23, 392.00, 440.00
C5, D5, E5, F5, G5, A5, B5 = 523.25, 587.33, 659.25, 698.46, 783.99, 880.00, 987.77
C6, G6 = 1046.50, 1567.98
F6 = 1396.91

MOTIF = [E5, G5, A5, G5]      # the bed's own figure, deliberately plain

# The real chime files, in the order the app lists them in the sound picker.
APP_SOUNDS = ["cuckoo", "cuckoo_clock", "ding", "sweet_bird_chirping",
              "bird_singing"]

# All five chimes are normalised to this RMS so the picker scene reads as five
# equal alternatives. They arrive very uneven - the cuckoo peaks at -11 dBFS
# while cuckoo_clock peaks at -3.5 - so without this the row that lights up is
# not the row you hear. Peak is ceilinged afterwards to keep headroom.
CHIME_RMS_TARGET = 0.105
CHIME_PEAK_CEILING = 0.86


# --------------------------------------------------------------------------
# app sample loading
# --------------------------------------------------------------------------

def load_app(name, resample=SR):
    """Decode one of the app's raw resources to float32 stereo at 48 kHz."""
    os.makedirs(APP_WAV, exist_ok=True)
    mp3 = os.path.join(APP_RAW, name + ".mp3")
    if not os.path.exists(mp3):
        raise FileNotFoundError(f"missing app sound: {mp3}")
    wav = os.path.join(APP_WAV, name + ".wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp3,
                    "-ac", "2", "-ar", str(SR), "-c:a", "pcm_s16le", wav],
                   check=True)
    w = wave.open(wav)
    x = np.frombuffer(w.readframes(w.getnframes()), "<i2")
    x = x.astype(np.float32) / 32768.0
    x = x.reshape(-1, 2)
    x -= x.mean(axis=0, keepdims=True)          # strip any DC
    x = trim_silence(x)
    x = normalize_rms(x, CHIME_RMS_TARGET, CHIME_PEAK_CEILING)
    # fade the very edges so repeated chimes never click
    f = min(int(0.004 * SR), len(x) // 2)
    if f > 1:
        ramp = np.linspace(0, 1, f)[:, None]
        x[:f] *= ramp
        x[-f:] *= ramp[::-1]
    return x


def normalize_rms(x, target, peak_ceiling=0.86):
    """
    Scale to a target RMS, then back off if that would exceed the peak ceiling.

    RMS rather than peak, because these files have very different crest factors
    - the cuckoo's loudest note is its *second* note, so its peak arrives late
    and peak-matching would leave the first note inaudible. RMS matches what a
    listener perceives as loudness.
    """
    rms = float(np.sqrt((x ** 2).mean()))
    if rms > 0:
        x = x * (target / rms)
    pk = float(np.abs(x).max())
    if pk > peak_ceiling:
        x *= peak_ceiling / pk
    return x


def trim_silence(x, thresh=0.015, pad=0.004):
    env = np.abs(x).max(axis=1)
    nz = np.where(env > thresh)[0]
    if len(nz) == 0:
        return x
    a = max(0, nz[0] - int(pad * SR))
    b = min(len(x), nz[-1] + int(pad * SR))
    return x[a:b]


_CACHE = {}
_PEAK = {}


def chime(name):
    if name not in _CACHE:
        _CACHE[name] = load_app(name)
    return _CACHE[name]


def peak_offset(name):
    """
    Seconds from the sample's start to its loudest point.

    Not all of these recordings peak at the attack. The cuckoo's loudest note
    is the *second* one, 73% of the way in; bird_singing peaks at 75%. Timing
    a row by when its sample starts therefore overlaps the loudest part of one
    chime with the start of the next, and the picker scene audibly ducks.
    """
    if name not in _PEAK:
        _PEAK[name] = float(np.abs(chime(name)).max(axis=1).argmax()) / SR
    return _PEAK[name]


def report_samples():
    for n in APP_SOUNDS:
        x = chime(n)
        pk = np.abs(x).max()
        rms = np.sqrt((x ** 2).mean())
        print(f"    {n:20s} {len(x)/SR:5.2f}s  peak {pk:5.3f}  "
              f"rms {rms:.4f} ({20*np.log10(rms+1e-9):+5.1f} dBFS)")


# --------------------------------------------------------------------------
# synthesised accompaniment
# --------------------------------------------------------------------------

def ts(dur):
    return np.arange(int(dur * SR)) / SR


def exp_env(t, attack=0.004, tau=0.2):
    a = np.minimum(t / attack, 1.0) if attack > 0 else 1.0
    return np.exp(-t / tau) * a


def soft_env(t, attack, release):
    a = np.clip(t / max(attack, 1e-6), 0.0, 1.0)
    r = np.clip((t[-1] - t) / max(release, 1e-6), 0.0, 1.0)
    ease = lambda z: 0.5 - 0.5 * np.cos(np.pi * z)  # noqa: E731
    return ease(a) * ease(r)


def bandpass(x, lo, hi, ramp_hz=None):
    if ramp_hz is None:
        ramp_hz = max(lo, hi) * 0.35
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    H = np.clip((f - lo) / ramp_hz, 0, 1) * np.clip((hi - f) / ramp_hz, 0, 1)
    H = 0.5 - 0.5 * np.cos(np.pi * np.clip(H, 0, 1))
    return np.fft.irfft(X * H, len(x))


def musicbox(f, dur=1.6, amp=1.0, tau=0.85):
    t = ts(dur)
    ph = 2 * np.pi * f * t
    y = np.zeros_like(t)
    for mul, a, decay in ((1.0, 1.00, 1.0), (2.00, 0.46, 0.55),
                          (3.01, 0.26, 0.38), (4.18, 0.14, 0.26),
                          (6.27, 0.07, 0.16)):
        y += a * np.sin(mul * ph) * np.exp(-t / (tau * decay))
    return y / 2.0 * exp_env(t, 0.0025, tau) * amp


def pad(freqs, dur, amp=1.0, attack=1.4, release=2.0, detune=0.16):
    t = ts(dur)
    y = np.zeros_like(t)
    for f in freqs:
        for k in (-1, 1):
            y += np.sin(2 * np.pi * (f + k * detune) * t)
    y /= max(len(freqs) * 2, 1)
    return y * soft_env(t, attack, release) * amp


def whoosh(dur=0.55, amp=0.30, lo=280, hi=5200):
    t = ts(dur)
    x = RNG.standard_normal(len(t))
    body = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 2.2
    y = np.zeros_like(x)
    steps = 26
    for i in range(steps):
        seg = slice(int(i * len(x) / steps), int((i + 1) * len(x) / steps))
        if seg.stop <= seg.start:
            continue
        y[seg] = bandpass(x[seg], lo * (1 + 1.9 * i / steps), hi, 700)
    return y * body * amp


def tick(amp=1.0, tau=0.010):
    t = ts(0.05)
    y = RNG.standard_normal(len(t)) * np.exp(-t / tau)
    return bandpass(y, 1400, 9000, 1200) * amp * 0.5


def tick_tock(m, start, period, count, amp=0.10, pan=0.0):
    for k in range(count):
        at = start + k * period
        if at > DUR:
            break
        a = amp * (1.0 if k % 2 == 0 else 0.74)
        m.add(tick(amp=a, tau=0.011 if k % 2 == 0 else 0.016), at,
              pan=pan + (0.06 if k % 2 else -0.06))
        m.add(tick(amp=a * 0.35, tau=0.004), at + period * 0.5,
              pan=pan - (0.06 if k % 2 else -0.06))


def ratchet(dur=0.30, amp=1.0, clicks=16):
    t = ts(dur)
    n = len(t)
    y = np.zeros(n)
    for k in range(clicks):
        i0 = int(k * (dur / clicks) * SR)
        ln = int(0.022 * SR)
        if i0 + ln >= n:
            break
        y[i0:i0 + ln] += RNG.standard_normal(ln) * np.exp(-np.arange(ln) / SR / 0.0030)
        y[i0:i0 + ln] *= 0.75 - 0.028 * k
    return bandpass(y, 900, 6500, 900) * amp * 0.45


class Mix:
    """Stereo accumulator with constant-power panning."""

    def __init__(self, n):
        self.L = np.zeros(n)
        self.R = np.zeros(n)

    def add(self, sig, at, gain=1.0, pan=0.0):
        """sig may be mono (N,) or stereo (N,2)."""
        i0 = int(at * SR)
        if i0 < 0:
            sig = sig[-i0:]
            i0 = 0
        if sig.ndim == 2:                       # real stereo sample: keep it
            seg = sig[:max(0, len(self.L) - i0)] * gain
            n = len(seg)
            if n <= 0:
                return
            self.L[i0:i0 + n] += seg[:, 0]
            self.R[i0:i0 + n] += seg[:, 1]
            return
        n = min(len(sig), len(self.L) - i0)
        if n <= 0:
            return
        seg = sig[:n] * gain
        th = (max(-1.0, min(1.0, pan)) + 1.0) * np.pi / 4.0
        self.L[i0:i0 + n] += seg * np.cos(th)
        self.R[i0:i0 + n] += seg * np.sin(th)

    def chime(self, name, at, gain=1.0, pan=0.0, speed=1.0, count=1,
              gap=0.30, align='start'):
        """
        Play one of the app's real chimes.

        `at` is the placement time. With align='peak' it means "the chime's
        loudest moment lands exactly here", which is what the UI needs - the
        gold highlight and the audible peak must coincide.

        count>1 mimics the app's hourly repeat: the same recording played back
        once per hour, with the app's own default pause.
        """
        x = chime(name)
        if speed != 1.0:
            x = resample_linear(x, speed)
        off = peak_offset(name) / speed if align == 'peak' else 0.0
        for i in range(count):
            self.add(x, at + i * gap - off, gain=gain, pan=pan)


def resample_linear(x, speed):
    n = int(len(x) / speed)
    if n < 2:
        return x
    t_old = np.arange(len(x))
    t_new = np.linspace(0, len(x) - 1, n)
    if x.ndim == 2:
        return np.stack([np.interp(t_new, t_old, x[:, c]) for c in range(2)],
                        axis=1)
    return np.interp(t_new, t_old, x)


# --------------------------------------------------------------------------
# arrangement
# --------------------------------------------------------------------------

# Scene boundaries must stay in step with render.py's SCENES.
def build():
    m = Mix(N)

    # ---- 0.0-3.2  cold open: the real cuckoo, unaccompanied ----------------
    # Deliberately bare. No bed yet - the point is that this is the app's sound.
    tick_tock(m, 0.22, 0.28, 9, amp=0.10)
    # room tone so the cold open is not digital silence before the first tick
    m.add(pad([C2, G2], 3.4, amp=0.022, attack=1.2, release=1.0), 0.0)
    m.add(ratchet(amp=0.55), 1.32)
    m.chime("cuckoo", 1.58, gain=1.30)
    m.add(ratchet(amp=0.45), 2.12)
    m.chime("cuckoo", 2.16, gain=1.05)

    # ---- 3.2-6.6  title: bed enters, very thin ---------------------------
    m.add(pad([C3, G3], 8.2, amp=0.040, attack=1.8), 2.7)
    for i, f in enumerate(MOTIF):
        m.add(musicbox(f, 1.7, amp=0.13), 3.10 + i * 0.30, pan=-0.28 + 0.19 * i)
    m.add(musicbox(C5, 2.6, amp=0.16), 4.45)
    m.add(whoosh(0.7, amp=0.16), 6.35)

    # ---- 6.6-11.6  the clock: the app's clock chime, struck ---------------
    m.add(pad([C3, E3, G3], 6.0, amp=0.046, attack=1.2), 6.4)
    for i, f in enumerate([C5, E5, G5, E5]):
        m.add(musicbox(f, 1.5, amp=0.11), 6.9 + i * 0.34, pan=0.24 - 0.16 * i)
    tick_tock(m, 8.05, 0.52, 7, amp=0.065)
    m.add(ratchet(amp=0.45), 9.60)
    # three strikes, like the third hour - the repeat is the app's own behaviour
    m.chime("cuckoo_clock", 9.86, gain=0.80, count=3, gap=0.55)
    m.add(whoosh(0.7, amp=0.16), 11.35)

    # ---- 11.6-17.2  sound picker: each highlight plays its own sound ------
    # The most important sync in the film. The row that lights up is the row
    # whose recording is heard - these are the app's five options, in order.
    m.add(pad([C3, G3, C4], 6.2, amp=0.044, attack=1.0), 11.4)
    for i, name in enumerate(APP_SOUNDS):
        at = 12.15 + i * 0.44
        m.chime(name, at, gain=0.95, align='peak')
        m.add(tick(amp=0.05), at, pan=0.36)
    m.add(musicbox(C6, 2.0, amp=0.11), 14.60)
    m.add(whoosh(0.7, amp=0.15), 16.95)

    # ---- 17.2-22.8  silent hours: the bird is told to sleep ---------------
    m.add(pad([C2, G2], 6.4, amp=0.050, attack=1.9), 17.0)
    m.add(whoosh(1.1, amp=0.13, lo=160, hi=2400), 17.0)
    tick_tock(m, 17.3, 0.62, 7, amp=0.040)
    m.add(musicbox(C4, 3.2, amp=0.15), 17.6)
    m.add(musicbox(G4, 3.0, amp=0.10), 18.4)
    m.add(musicbox(C5, 2.8, amp=0.09), 21.1)
    m.add(whoosh(0.8, amp=0.15), 22.55)

    # ---- 22.8-27.6  home screen widget -----------------------------------
    m.add(pad([C3, E3, G3], 5.2, amp=0.046, attack=1.0), 22.6)
    for i, f in enumerate(MOTIF):
        m.add(musicbox(f, 1.3, amp=0.13), 23.1 + i * 0.38, pan=0.2 - 0.2 * i)
    m.add(musicbox(C5, 2.0, amp=0.15), 24.70)
    m.add(whoosh(0.7, amp=0.16), 27.35)

    # ---- 27.6-36.0  resolve: the real chime, then the store --------------
    m.add(pad([C2, G2, C3, E3], 8.6, amp=0.052, attack=1.2), 27.4)
    m.add(whoosh(1.4, amp=0.11, lo=180, hi=4200), 27.4)
    m.add(ratchet(amp=0.50), 27.88)
    m.chime("cuckoo", 28.10, gain=1.15)
    m.chime("cuckoo", 28.72, gain=0.95)
    for i, f in enumerate(MOTIF):
        m.add(musicbox(f, 4.2, amp=0.13 - 0.008 * i), 29.3 + i * 0.10,
              pan=-0.32 + 0.16 * i)
    for i, f in enumerate((C5, E5, G5, C6)):
        m.add(musicbox(f, 4.6, amp=0.12), 29.8 + i * 0.09, pan=-0.2 + 0.13 * i)
    # The end card holds for 8 seconds; let the chime ring through it rather
    # than dropping to silence under the store badge and the URL.
    m.add(musicbox(C5, 4.2, amp=0.17), 32.1)
    m.add(musicbox(G4, 4.2, amp=0.12), 32.1)
    m.add(musicbox(E5, 3.8, amp=0.10), 33.6)
    m.chime("cuckoo", 34.6, gain=0.55)
    tick_tock(m, 30.2, 0.66, 9, amp=0.045)

    # ---- master chain -----------------------------------------------------
    L, R = m.L, m.R
    for ch in (L, R):
        ch -= ch.mean()
    MAKEUP_DB = 1.2
    st = np.tanh(np.stack([L, R]) * (10 ** (MAKEUP_DB / 20.0))) * 0.95
    peak = float(np.abs(st).max())
    if peak > 0:
        st *= 0.95 / peak
    return st


def write_wav(path):
    st = build()
    # build() returns (2, N) channel-major, but WAV frames are interleaved
    # L,R,L,R... Writing .tobytes() straight off transposes the file: it plays
    # the left channel's first half, then the right channel's first half. This
    # silently wrecked the second half of every render - the picker scene was
    # fine in memory and broken on disk.
    interleaved = st.T.reshape(-1)
    data = (np.clip(interleaved, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())
    rms = float(np.sqrt((st ** 2).mean()))
    print(f"  wrote {path}  ({DUR:.1f}s, {SR} Hz stereo, peak "
          f"{np.abs(st).max():.3f}, rms {rms:.4f})")
    return st


if __name__ == "__main__":
    os.makedirs(BUILD, exist_ok=True)
    print("  app chimes (res/raw/):")
    report_samples()
    write_wav(os.path.join(BUILD, "soundtrack.wav"))