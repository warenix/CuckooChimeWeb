"""Debug helper: render a spectrogram so the synth output can be eyeballed.

Uses a real framed STFT - np.fft.rfft(x, N) truncates rather than windowing, so
naively passing a long segment just analyses the first N samples.
"""
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw


def load(path):
    w = wave.open(path)
    x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2) / 32768.0
    return x, w.getframerate()


def stft(seg, win=2048, hop=512):
    if len(seg) < win:
        seg = np.pad(seg, (0, win - len(seg)))
    n = 1 + (len(seg) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = seg[idx] * np.hanning(win)[None, :]
    return np.abs(np.fft.rfft(fr, axis=1)).T          # (freq, time)


def spec(x, sr, t0, t1, fmax, out, Wt=1600, Ht=540, db_range=72, win=2048,
         hop=256, labels=True):
    seg = x[int(t0 * sr):int(t1 * sr), 0]
    S = stft(seg, win, hop)
    f = np.fft.rfftfreq(win, 1 / sr)
    sel = f < fmax
    db = 20 * np.log10(S[sel] + 1e-9)
    db = np.clip((db - db.max() + db_range) / db_range, 0, 1)
    im = Image.fromarray((db * 255).astype(np.uint8))
    im = im.resize((Wt, Ht), Image.BILINEAR).convert("RGB")
    if labels:
        d = ImageDraw.Draw(im)
        span = t1 - t0
        for hz in (250, 500, 1000, 2000, 3000):
            if hz > fmax:
                continue
            y = int(Ht - hz / fmax * Ht)
            d.line([(0, y), (Wt, y)], fill=(60, 80, 100))
            d.text((6, max(0, y - 12)), f"{hz}Hz", fill=(140, 180, 215))
        for s in range(int(t0) + 1, int(t1)):
            x0 = int((s - t0) / span * Wt)
            d.line([(x0, 0), (x0, Ht)], fill=(55, 70, 90))
            d.text((x0 + 3, Ht - 15), f"{s}s", fill=(140, 180, 215))
    im.save(out)
    print("wrote", out, im.size)


if __name__ == "__main__":
    x, sr = load(sys.argv[1] if len(sys.argv) > 1 else "build/soundtrack.wav")
    spec(x, sr, 1.20, 3.00, 2400, "/tmp/opencode/ccview/spec_cuckoo.png")
    spec(x, sr, 0.0, 36.0, 4000, "/tmp/opencode/ccview/spec_full.png", Wt=1800, Ht=600)