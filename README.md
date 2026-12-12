# mathreel3

"it was a love song the whole time": a 37 second math reel. Two graphs drift apart, find each other on the chorus, and
climb together.

**Watch and download:** https://thepeeps191.github.io/mathreel3/

## The two graphs

    x <= 0:            y = 0.4x ± sqrt(22^2 - (x + 22)^2)
    0 < x <= 28pi/3:   y = 6x ∓ (7.5/k) sin(kx)        k = 1.5, then 3, then 6 (it doubles every 8pi/3)
    x > 28pi/3:        y = 56pi - (x - 28pi/3)^2 / 15

They meet at the origin. Plotted with square axes, the whole thing is an eighth note.

## Rebuild it

The song is not included. Put your own copy at `assets/stereo_hearts_full.wav`
(Gym Class Heroes feat. Adam Levine, "Stereo Hearts"). `src/timeline.py` expects the chorus drop at 181.095 s;
adjust `D0` if your copy has a different lead-in. Needs macOS (for the caption font), Python 3.12 and ffmpeg.

    python -m venv .venv && .venv/bin/pip install -r requirements.txt
    cd src
    ../.venv/bin/python audio.py
    ../.venv/bin/python reel.py --render

The music in the video belongs to its owners.
