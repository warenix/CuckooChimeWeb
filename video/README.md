# CuckooChime — promo video

A 36-second promo built for the Google Play listing and YouTube.
Everything is generated from source: no stock footage, no sample libraries, no
network at render time. Dropping in new screenshots and re-running produces a
new cut in one command.

```
video/
  audio.py        synthesises the soundtrack   -> build/soundtrack.wav
  render.py       composes the frames          -> out/cuckoochime-promo.mp4
  spectrogram.py  debug helper (eyeball the mix)
  fonts/          Playfair Display + Poppins (Google Fonts, OFL)
  assets/         logo + the four store screenshots
  build/          intermediate WAV, stills, render log
  out/            the finished MP4
```

## Build

```sh
python3 audio.py          # ~2 s   -> build/soundtrack.wav
python3 render.py         # ~15 min -> out/cuckoochime-promo.mp4
python3 render.py --stills   # key frames as PNGs, for checking layout
```

Requires `pillow`, `numpy`, and `ffmpeg` on PATH. Only ffmpeg is invoked — all
pixel work happens in PIL/NumPy, so it runs headless.

## Output

| | |
|---|---|
| Resolution | 1920x1080 (16:9) |
| Frame rate | 30 fps, constant |
| Duration | 36.0 s |
| Video | H.264 High, CRF 18, yuv420p, faststart |
| Audio | AAC 192 kb/s, 48 kHz stereo |
| Bitrate | ~8–12 Mbps |

Frame rate is constant rather than variable so the audio stays in sync and
Play Store's transcode doesn't produce judder.

## Storyboard

Timings are locked to the soundtrack in `audio.py`. Scene 3's highlight walks
the sound rows on the same 0.44 s grid as the app chimes, and that pairing is
asserted by `check_picker_sync()`. If you retime a scene, move both.

| # | In | Beat | Copy |
|---|----|------|------|
| 0 | 0.0 | **Cold open.** Black, a patient tick-tock, the gear train ratchets, then the bird calls out of nowhere. | *You miss this sound.* |
| 1 | 3.2 | **Title.** Icon drops in on a warm bloom. | CuckooChime — *The soul of the Black Forest, right in your pocket.* |
| 2 | 6.6 | **The clock.** Slow push-in on the main screen. | An old-school cuckoo clock. / Right in your pocket. |
| 3 | 11.6 | **Sounds.** The outline walks the five rows, and each row plays its own recording from `res/raw/`. | Five authentic chimes. / High-fidelity recordings of real mechanical clocks. |
| 4 | 17.2 | **Silent Hours.** Night palette, the night-working card pulses. | Smart Silent Hours. / Let the bird sleep when you do. |
| 5 | 22.8 | **Widget.** | On your home screen. / A carved clock, always one glance away. |
| 6 | 27.6 | **End card.** Full cuckoo call, then the store badge. | CuckooChime — Get it on Google Play — ♥ Luna and Isla |

Scene boundaries live in `SCENES`; adjacent scenes cross-dissolve over
`XFADE` (0.30 s).

## The soundtrack

**The five chimes are your app's actual recordings, not a synthesis of them.**
They come straight from
`CuckooChimeApp/app/src/main/res/raw/` — `cuckoo.mp3`, `cuckoo_clock.mp3`,
`ding.mp3`, `sweet_bird_chirping.mp3`, `bird_singing.mp3` — decoded, trimmed,
level-matched and placed. An earlier version synthesised a plausible cuckoo; it
was tidier, and wrong, because it was advertising a sound the app does not make.

Only the accompaniment is synthesised: a thin pad, a music box, the escapement,
the ratchet. It is deliberately quiet so a real chime is never masked.

```sh
python3 audio.py
# app chimes (res/raw/):
#   cuckoo              0.54s  peak 0.413  rms 0.1050 (-19.6 dBFS)
#   ...
```

### Why the bed is in C major

The real cuckoo is **C6 → G♯5, a falling major third** — the opposite contour
to the rising call that was synthesised before. That fixes the harmony: a C
major bed sits under it without grinding, because C is the cuckoo's own tonic
and G♯ is the leading tone resolving home. So the accompaniment is C major, and
deliberately plain.

### Three things that had to be fixed to use the real files

**1. The chimes are wildly uneven.** `cuckoo.mp3` peaks at −11 dBFS,
`cuckoo_clock.mp3` at −3.5 — a 7.5 dB spread across what are supposed to be
five equivalent options. They are RMS-normalised to a common level, which is
also what the app's own chime-volume slider implies. Peak-matching would be
wrong here: the cuckoo's loudest note is its *second* one, so a peak-normalised
first note is inaudible.

**2. They do not peak at the start.** The cuckoo peaks 73% of the way in and
`bird_singing` at 75%. Timing a row by when its sample *starts* overlaps the
loudest part of one chime with the attack of the next. Every chime is therefore
placed with `align='peak'`, so the audible peak coincides with the gold
highlight.

**3. WAV frames are interleaved.** `build()` returns `(2, N)` channel-major, but
`writeframes` wants L,R,L,R. Writing `.tobytes()` straight off the array
transposes the file — it plays the left channel's first 18 seconds followed by
the right channel's first 18 seconds. This was silently wrong in **all three
previous renders**: the picker scene was correct in memory and broken on disk,
measuring a 31 dB spread across rows where the intended spread is 3.5 dB.

### The sync that matters

Scene 3 walks the five sound rows and plays the five app sounds in the same
order, on the same 0.44 s grid. The row that lights up is the row you hear.

Both files depend on that grid, so it is asserted rather than left as a comment:

```sh
python3 render.py --stills
# picker sync: 5 rows - audio.py and render.py agree
```

The highlight uses `round()`, not `int()`. Truncating put rows 1 and 4 one step
early, so the box arrived before the sound it represents.

Master chain: DC block → makeup → `tanh` soft clip → normalise to 0.95. The
renderer applies a −2 dBFS limiter before AAC, because the encoder overshoots
true peak by ~1.4 dB.

## Tuning the visuals

**Screenshots.** Replace the PNGs in `assets/` keeping the filenames. Row
positions live near the top of `render.py`, authored as fractions of the
**full** screenshot height:

```python
APP3_SOUND_ROWS = [0.2622, 0.3429, 0.4253, 0.5048, 0.5856]  # app-3 sound picker
APP3_ROW_H      = 0.068
APP2_NIGHT_CARD = (0.203, 0.335)                          # app-2 night working mode
CROP_TOP, CROP_BOT = 0.048, 0.045
```

These were **measured**, not eyeballed: the card fills match the page fill, so
brightness edges are useless, but the label text is bright and easy to find.

```sh
python3 - <<'PY'
from PIL import Image; import numpy as np
a = np.array(Image.open('assets/cuckoochime-1.9-app-3.png').convert('RGB')).astype(float).mean(2)
cnt = (a[:, 300:1180] > 150).sum(axis=1)     # bright label pixels per row
# ... find runs of cnt > 12 -> those are the row centres
PY
```

Always draw them through `Phone.frac()`. The plate crops the status bar, which
shifts everything up by ~4.3% of the screen height — more than half a row. That
is exactly the bug this replaced; hand-tuning against the on-screen phone and
forgetting the crop left every highlight sitting between two rows.

**Brand palette.** The greens at the top of `render.py` are lifted from
`CuckooChimeWeb/index.html`, but deliberately brighter: at the literal web
value the background renders as flat black and the green reads as grey.

**Safe areas.** All copy sits inside 8% margins. Keep clear of the extreme
edges if you re-cut for platforms that overlay UI.

## Known constraints

* Play Store listings don't autoplay audio; the film has to read with sound off.
  The cold open is carried visually by the bloom pulse on each chime.
* The `♥` glyph is drawn as a vector (`heart()`) because neither Playfair nor
  Poppins ships U+2665 — as text it renders as tofu.
* A 9:16 cut for Reels/TikTok is not generated here; it would need a separate
  layout pass rather than a crop, since the copy is left/right split.