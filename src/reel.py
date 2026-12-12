"""Reel 2, third take: far apart through the bridge, together and fast through the chorus.

  python reel.py --stills 1,8,14.5     frames into out/stills
  python reel.py --render              out/reel.mp4   (add --from/--to for an excerpt)
"""
import argparse, math, os, subprocess
import numpy as np
import skia
from scipy.interpolate import PchipInterpolator

from fx import *
from timeline import *
import geom as g

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = lambda *p: os.path.join(ROOT, *p)
W, H, FPS = 1080, 1920, 30
BX, BY = 66.0, 22.7                 # px per unit at zoom 1 while the tips are being followed
RV_S = 1150.0 / (g.BOX[3] - g.BOX[2])    # px per unit when the whole picture is shown (square axes)
RV_C = (0.5 * (g.BOX[0] + g.BOX[1]), 0.5 * (g.BOX[2] + g.BOX[3]))
RV_A = (540.0, 1010.0)

BG = (4, 5, 13)
PINK, PINK_GLOW = (255, 76, 190), (255, 34, 165)
CYAN, CYAN_GLOW = (72, 214, 255), (28, 156, 255)
GRID = (96, 104, 205)
INK = (212, 220, 255)
GOLD = (255, 214, 150)

# the room: dusk while they part, cold when they cannot find each other, warm from the kick, bright in the chorus
MOOD = [
    (0.0, (150, 60, 130), (210, 95, 95), 1.05),
    (3.5, (120, 60, 150), (190, 80, 120), 1.0),
    (7.0, (50, 55, 150), (90, 45, 130), 0.85),
    (10.6, (24, 36, 108), (38, 28, 92), 0.66),
    (T_KICK, (34, 46, 128), (66, 36, 126), 0.78),
    (T_KICK + 0.75, (110, 65, 185), (215, 80, 150), 1.1),
    (16.5, (150, 70, 195), (250, 110, 150), 1.15),
    (T_DROP - 0.02, (190, 85, 200), (255, 140, 140), 1.28),
    (T_DROP + 0.06, (235, 120, 210), (255, 185, 140), 1.75),
    (T_DROP + 1.5, (185, 85, 215), (255, 125, 150), 1.3),
    (bar(11) + 2 * BEAT, (195, 90, 220), (255, 135, 150), 1.36),
    (T_RADIO - 0.02, (210, 100, 220), (255, 150, 150), 1.45),
    (T_RADIO + 0.05, (240, 130, 220), (255, 190, 150), 1.9),
    (T_RADIO + 1.3, (110, 66, 190), (205, 88, 160), 1.12),
    (DUR, (64, 42, 136), (124, 52, 116), 0.9),
]


def mood(t):
    for (t0, a0, b0, s0), (t1, a1, b1, s1) in zip(MOOD, MOOD[1:]):
        if t <= t1:
            k = smooth(t0, t1, t)
            return mix(a0, a1, k), mix(b0, b1, k), lerp(s0, s1, k)
    return MOOD[-1][1], MOOD[-1][2], MOOD[-1][3]


def build_energy(path, dur):
    import librosa
    y, sr = librosa.load(path, sr=22050, mono=True)
    yp = librosa.effects.percussive(y)
    hop = 256
    pe = librosa.onset.onset_strength(y=yp, sr=sr, hop_length=hop)
    pt = librosa.times_like(pe, sr=sr, hop_length=hop)
    pe = pe / (np.percentile(pe, 99) + 1e-9)
    n = int(dur * FPS) + 3
    raw = np.interp(np.arange(n) / FPS, pt, np.clip(pe, 0, 1.4))
    env = np.zeros(n)
    decay = math.exp(-1 / (0.20 * FPS))
    for i in range(n):
        env[i] = max(raw[i], (env[i - 1] if i else 0) * decay)
    return env


def build_voice(path, dur):
    """How loud the singing is, per output frame (0..1): the lines glow with the voice before the drums are back."""
    import librosa
    import scipy.signal as ss
    y, sr = librosa.load(path, sr=22050, mono=True)
    yh = librosa.effects.harmonic(y, margin=3.0)
    v = ss.sosfilt(ss.butter(4, [350, 3200], btype="band", fs=sr, output="sos"), yh)
    hop = 256
    rms = librosa.feature.rms(y=v, frame_length=1024, hop_length=hop)[0]
    tt = librosa.times_like(rms, sr=sr, hop_length=hop)
    lv = 20 * np.log10(rms + 1e-6)
    lo, hi = np.percentile(lv[tt < 11 / RATE], 35), np.percentile(lv[tt < 11 / RATE], 97)
    n = int(dur * FPS) + 3
    raw = np.clip((np.interp(np.arange(n) / FPS, tt, lv) - lo) / (hi - lo), 0, 1)
    out = np.zeros(n)
    for i in range(n):                                           # quick up, slow down
        out[i] = max(raw[i], (out[i - 1] if i else 0) * 0.86)
    return out


def who_sings(t):
    """1 while the answering voice has the line, else 0 (bars 0-3)."""
    return 1 if (3.85 <= t < 5.0) or (9.0 <= t < 10.7) else 0


# ───────────────────────── the camera ─────────────────────────
def _pchip(keys, log=False):
    ts = [k[0] for k in keys]
    vs = [math.log(k[1]) if log else k[1] for k in keys]
    f = PchipInterpolator(ts, vs)
    return (lambda t: math.exp(float(f(t)))) if log else (lambda t: float(f(t)))


# how close the camera is: it backs away as they part, leans in from the kick, then closes in bar by bar as they climb
ZOOM = _pchip([(-2, 1.5), (0, 1.5), (1.3, 1.28), (3.2, 1.12), (6.0, 1.0), (10.6, 0.92), (T_KICK, 0.92), (T_KICK + 0.45, 1.0),
               (bar(5), 0.98), (bar(6), 1.06), (T_RISE, 1.16), (21.0, 1.32),
               (T_DROP, 1.42), (T_DROP + 0.25, 1.62), (T_DROP + 1.0, 1.36), (bar(9), 1.4), (bar(10), 1.7),
               (bar(11), 2.0), (bar(11) + 2 * BEAT - 0.1, 2.05), (T_TOP, 2.12), (T_TOP + 0.2, 1.7), (T_RADIO, 1.3),
               (T_RADIO + 9, 1.3)], log=True)
ANCH_X = _pchip([(-2, 640), (T_DROP, 640), (T_DROP + 0.7, 580), (bar(9), 590), (bar(10), 610), (bar(11), 620),
                 (bar(11) + 2 * BEAT, 600), (T_TOP, 600), (T_TOP + 0.25, 520), (T_RADIO, 460), (T_RADIO + 9, 460)])
ANCH_Y = _pchip([(-2, 960), (T_DROP, 960), (T_DROP + 0.7, 1090), (bar(9), 1060), (bar(10), 1010), (bar(11), 980),
                 (bar(11) + 2 * BEAT, 900), (T_TOP, 900), (T_TOP + 0.25, 880), (T_RADIO, 940), (T_RADIO + 9, 940)])

_CT = np.arange(-1.5, DUR + 1.0, 1 / 240)
_tx = g.x_tip(_CT)
_ty = g.center(_tx)


def _lag(v, tau=0.055):
    """The camera is a little late: two one-pole filters in a row."""
    out = np.array(v, float)
    a = (1 / 240) / tau
    for _ in range(2):
        for i in range(1, len(out)):
            out[i] = out[i - 1] + a * (out[i] - out[i - 1])
    return out


_CAMX, _CAMY = _lag(_tx), _lag(_ty)


T_PULL, PULL = T_TOP - 0.15, 0.78       # the camera falls back before the last stroke, so the whole picture is
                                        # there, and the stroke stays in frame, when the last crash lands
T_DIS = DUR - 1.9                       # the picture lets go


class View:
    def __init__(self, t):
        tc = min(t, T_RADIO)
        z = ZOOM(tc)
        for o in T_OH:                                           # a small lean-in on each "oh"
            if o <= tc < o + 0.6:
                z *= 1 + 0.035 * math.exp(-(tc - o) / 0.13)
        self.z = z
        sx, sy = BX * z, BY * z
        wx, wy = float(np.interp(tc, _CT, _CAMX)), float(np.interp(tc, _CT, _CAMY))
        ax, ay = ANCH_X(tc), ANCH_Y(tc)
        wk = clamp(0.92 + 0.26 * z, 1.12, 1.42)
        self.rv = 0.0
        if t > T_PULL:
            u = smooth(0.0, 1.0, (t - T_PULL) / PULL)
            end = RV_S * (1 + 0.012 * max(t - T_RADIO, 0.0))
            sx, sy = math.exp(lerp(math.log(sx), math.log(end), u)), math.exp(lerp(math.log(sy), math.log(end), u))
            wx, wy = lerp(wx, RV_C[0], u), lerp(wy, RV_C[1], u)
            ax, ay = lerp(ax, RV_A[0], u), lerp(ay, RV_A[1], u)
            wk = lerp(wk, 0.95, u)
            self.rv = u
        self.sx, self.sy, self.wx, self.wy, self.ax, self.ay, self.wk = sx, sy, wx, wy, ax, ay, wk
        self.reveal = self.rv > 0.6

    def X(self, x):
        return self.ax + (np.asarray(x, float) - self.wx) * self.sx

    def Y(self, y):
        return self.ay - (np.asarray(y, float) - self.wy) * self.sy


# ───────────────────────── small shapes ─────────────────────────
def mini_heart(s):
    p = skia.Path()
    p.moveTo(0, 0.42 * s)
    p.cubicTo(-0.62 * s, 0.02 * s, -0.42 * s, -0.52 * s, 0, -0.18 * s)
    p.cubicTo(0.42 * s, -0.52 * s, 0.62 * s, 0.02 * s, 0, 0.42 * s)
    p.close()
    return p


def mini_note(s):
    p = skia.Path()
    ca, sa = math.cos(-0.38), math.sin(-0.38)
    pts = []
    for i in range(20):
        a = 2 * math.pi * i / 20
        x, y = 0.36 * s * math.cos(a), 0.25 * s * math.sin(a)
        pts.append(skia.Point(x * ca - y * sa, x * sa + y * ca))
    p.addPoly(pts, True)
    p.addRect(skia.Rect.MakeLTRB(0.25 * s, -1.08 * s, 0.335 * s, -0.04 * s))
    p.moveTo(0.335 * s, -1.08 * s)
    p.cubicTo(0.40 * s, -0.82 * s, 0.84 * s, -0.72 * s, 0.68 * s, -0.34 * s)
    p.cubicTo(0.74 * s, -0.60 * s, 0.52 * s, -0.72 * s, 0.335 * s, -0.80 * s)
    p.close()
    return p


# calls along the thread: (leaves, arrives, who sends, how far it gets, size)
CALLS = [
    (0.24, 0.72, "p", 1.0, 0.6), (0.8, 1.32, "c", 1.0, 0.6), (1.4, 2.04, "p", 1.0, 0.65),        # still talking
    (1.72, 2.5, "c", 1.0, 0.65),
    (2.3, bar(1), "p", 1.0, 1.0),               # "... never leave me behind"
    (3.95, 4.85, "c", 1.0, 0.8),                # (never leave me)
    (4.95, bar(2), "p", 1.0, 0.6),
    (6.15, 8.75, "p", 0.66, 1.0),               # "... so hard to find": it does not get there
    (9.15, 10.5, "c", 0.36, 0.85),              # (so hard to find): neither does this one
    (T_KICK + 0.18, bar(5), "p", 1.0, 1.3),     # "I'll take your hand and hold it closer to mine"
    (14.7, 15.45, "c", 1.0, 1.0),               # (yeah)
    (16.6, T_RISE, "p", 1.0, 1.1),              # "... now you're changing my mind"
    (19.45, 19.95, "c", 1.0, 0.9), (20.1, 20.5, "p", 1.0, 0.9), (20.7, 21.0, "c", 1.0, 0.9),
    (21.12, 21.38, "p", 1.0, 0.8), (21.46, 21.68, "c", 1.0, 0.8),
]
THREAD_A = _pchip([(-2, 0.85), (0.5, 0.85), (5.0, 0.7), (7.0, 0.5), (9.0, 0.38), (11.0, 0.28), (T_KICK, 0.3),
                   (T_KICK + 0.25, 1.0), (13.0, 0.85), (T_RISE, 0.9), (T_DROP, 0.95), (T_DROP + 9, 0.95)])


def cyan_life(t):
    """How alive the cyan one is: it fades and flickers while it cannot be found, and is back with the kick."""
    back = smooth(T_KICK - 0.02, T_KICK + 0.12, t)
    fade = 1 - 0.5 * smooth(5.5, 9.6, t) * (1 - back)
    flick = 1 - 0.32 * smooth(8.4, 10.4, t) * (0.5 + 0.5 * math.sin(t * 23.0)) * (1 - back)
    return fade * flick


class Scene:
    def __init__(self):
        self.env = build_energy(A("out", "clip_out.wav"), (DUR - T_START) / RATE)
        self.voice = build_voice(A("out", "clip_out.wav"), (DUR - T_START) / RATE)
        tf_i = skia.Typeface.MakeFromFile(first_font("/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
                                                     mpl_font("DejaVuSerif-Italic.ttf")))
        tf_s = skia.Typeface.MakeFromFile(mpl_font("STIXGeneralItalic.ttf"))
        self.tick_font = skia.Font(tf_s, 29)
        self.tf_i = tf_i
        self.lbl = {
            "p1": tex_image(r"$y=0.4x+\sqrt{22^{2}-(x+22)^{2}}$", 46),
            "c1": tex_image(r"$y=0.4x-\sqrt{22^{2}-(x+22)^{2}}$", 46),
            "p2": tex_image(r"$y=6x-\frac{7.5}{k}\,\sin kx$", 46),
            "c2": tex_image(r"$y=6x+\frac{7.5}{k}\,\sin kx$", 46),
            "k1": tex_image(r"$k=1.5$", 46),
            "k2": tex_image(r"$k=3$", 46),
            "k3": tex_image(r"$k=6$", 46),
            "k4": tex_image(r"$k=4$", 46),
            "e1": tex_image(r"$x\leq 0:\quad y=0.4x\pm\sqrt{22^{2}-(x+22)^{2}}$", 46),
            "e2": tex_image(r"$0<x\leq\frac{37\pi}{4}:\quad y=6x\mp\frac{7.5}{k}\,\sin kx,\quad k=1.5,\ 3,\ 6,\ 4$", 46),
            "e3": tex_image(r"$x>\frac{37\pi}{4}:\quad y=\frac{111\pi}{2}-\frac{1}{15}(x-\frac{37\pi}{4})^{2}$", 46),
        }
        rng = np.random.default_rng(31)
        self.bokeh = [dict(x=rng.uniform(0, W), y=rng.uniform(0, H), r=rng.uniform(14, 80), a=rng.uniform(0.045, 0.14),
                           vx=rng.uniform(-9, 9), vy=rng.uniform(-30, -8), ph=rng.uniform(0, 6.28),
                           z=rng.uniform(0.10, 0.45), warm=rng.uniform()) for _ in range(30)]
        self.stars = [dict(x=rng.uniform(0, W), y=rng.uniform(0, H), r=rng.uniform(0.7, 2.0), a=rng.uniform(0.10, 0.42),
                           w=rng.uniform(0.7, 2.6), ph=rng.uniform(0, 6.28), z=rng.uniform(0.04, 0.16))
                      for _ in range(190)]
        # sparks the tips shed (more of them once they are flying)
        tb = np.concatenate([np.arange(0, T_DROP, 1 / 50), np.arange(T_DROP, T_RADIO, 1 / 110)])
        xb = g.x_tip(tb)
        self.sp_t = np.repeat(tb, 2)
        self.sp_x = np.repeat(xb, 2)
        self.sp_y = np.stack([g.pink(xb), g.cyan(xb)], axis=1).reshape(-1)
        n = len(self.sp_t)
        self.sp_which = np.tile([0, 1], len(tb))
        ang = rng.uniform(0, 2 * math.pi, n)
        spd = rng.uniform(10, 95, n)
        self.sp_vx, self.sp_vy = np.cos(ang) * spd - 22, np.sin(ang) * spd - 14
        self.sp_life = rng.uniform(0.35, 1.3, n)
        self.sp_r = rng.uniform(1.3, 3.8, n)
        r2 = np.random.default_rng(77)                           # everything new draws from its own dice
        t0 = np.concatenate([np.arange(-1.3, 0, 1 / 50), np.full(34, g.T_V)])
        x0 = g.x_tip(t0)
        m = len(t0)
        a2 = r2.uniform(0, 2 * math.pi, 2 * m)
        s2 = np.where(np.repeat(t0, 2) == g.T_V, r2.uniform(60, 300, 2 * m), r2.uniform(10, 95, 2 * m))
        self.sp_t = np.concatenate([np.repeat(t0, 2), self.sp_t])
        self.sp_x = np.concatenate([np.repeat(x0, 2), self.sp_x])
        self.sp_y = np.concatenate([np.stack([g.pink(x0), g.cyan(x0)], axis=1).reshape(-1), self.sp_y])
        self.sp_which = np.concatenate([np.tile([0, 1], m), self.sp_which])
        self.sp_vx = np.concatenate([np.cos(a2) * s2 - 22, self.sp_vx])
        self.sp_vy = np.concatenate([np.sin(a2) * s2 - 14, self.sp_vy])
        self.sp_life = np.concatenate([np.where(np.repeat(t0, 2) == g.T_V, r2.uniform(0.7, 1.3, 2 * m), r2.uniform(0.35, 1.3, 2 * m)), self.sp_life])
        self.sp_r = np.concatenate([r2.uniform(1.3, 3.8, 2 * m), self.sp_r])
        order = np.argsort(self.sp_t, kind="stable")
        for name in ("sp_t", "sp_x", "sp_y", "sp_which", "sp_vx", "sp_vy", "sp_life", "sp_r"):
            setattr(self, name, getattr(self, name)[order])
        # little hearts and little notes: (born, world x, world y, vx, vy px/s, size, life, spin, kind, tint)
        self.float = []
        for _ in range(38):                                   # the drop: "my heart's a stereo"
            ang = rng.uniform(-2.6, -0.4)
            sp = rng.uniform(140, 620)
            self.float.append((T_DROP + rng.uniform(0, 0.12), 0.0, 0.0, math.cos(ang) * sp + 150, math.sin(ang) * sp - 260,
                               rng.uniform(12, 36), rng.uniform(1.0, 2.1), rng.uniform(-35, 35), "h", rng.uniform()))
        for tc, xc, pink_front, on_beat, on_oh in g.CROSS:
            if not on_beat:
                continue
            kind = "h" if tc < T_NOTE - 0.2 else "n"           # hearts, then notes from "... in every note"
            yc = float(g.center(xc))
            for _ in range(2):
                side = rng.choice([-1, 1])
                self.float.append((tc, xc, yc, side * rng.uniform(60, 190) + 60, rng.uniform(-260, -40),
                                   rng.uniform(13, 26) * (1.25 if kind == "n" else 1.0), rng.uniform(0.9, 1.6),
                                   rng.uniform(-30, 30), kind, rng.uniform()))
        for _ in range(14):                                    # "... in every note"
            tb = T_NOTE + rng.uniform(0, 0.9)
            xn = float(g.x_tip(tb))
            self.float.append((tb, xn, float(g.center(xn)), rng.uniform(-150, 240), rng.uniform(-420, -120),
                               rng.uniform(20, 38), rng.uniform(1.0, 1.7), rng.uniform(-30, 30), "n", rng.uniform()))
        for tc, xc, pink_front, on_beat, on_oh in g.CROSS:     # a note off each "oh" that is not on a beat
            if on_oh and not on_beat:
                for _ in range(2):
                    side = r2.choice([-1, 1])
                    self.float.append((tc, xc, float(g.center(xc)), side * r2.uniform(60, 190) + 60, r2.uniform(-260, -40),
                                       r2.uniform(16, 30), r2.uniform(0.9, 1.6), r2.uniform(-30, 30), "n", r2.uniform()))
        # when the picture lets go: (world x, world y, colour, delay, life, vx, vy, size)
        self.dust = []
        idx = np.searchsorted(g.ARC, rng.uniform(0, g.ARC[-1], 760))
        for i in idx:
            i = int(min(i, len(g.SX_ALL) - 1))
            top = rng.uniform() < 0.5
            x = float(g.SX_ALL[i])
            c = (255, 226, 244) if x > g.XS else (PINK if top else CYAN)
            self.dust.append((x, float((g.SP_ALL if top else g.SC_ALL)[i]), c, rng.uniform(0, 0.5), rng.uniform(0.8, 1.4),
                              rng.uniform(-34, 34), rng.uniform(-170, -40), rng.uniform(1.4, 3.8)))
        self.end_float = [dict(x=rng.uniform(130, 950), y=rng.uniform(700, 1650), up=rng.uniform(50, 150),
                               s=rng.uniform(16, 34), d=rng.uniform(0.35, 1.7), life=rng.uniform(1.4, 2.1),
                               rot=rng.uniform(-25, 25), kind="n" if rng.uniform() < 0.7 else "h", c=rng.uniform())
                          for _ in range(26)]

    # ── background ──
    def background(self, cv, t, e, v, tips):
        a, b, s = mood(t)
        cv.drawRect(skia.Rect.MakeWH(W, H), paint(BG, 1.0))
        radial(cv, W * (0.84 + 0.10 * math.sin(t * 0.33)), H * (0.22 + 0.06 * math.cos(t * 0.27)), 900, b,
               (0.17 + 0.05 * e) * s)
        radial(cv, W * (0.12 + 0.09 * math.cos(t * 0.29)), H * (0.76 + 0.05 * math.sin(t * 0.21)), 940, a,
               (0.19 + 0.04 * e) * s)
        radial(cv, W * 0.5 + 120 * math.sin(t * 0.5), 980, 760, mix(a, b, 0.5), (0.08 + 0.06 * e) * s)
        if t < 2.5:                                              # where they parted
            radial(cv, float(v.X(-2 * g.R)), float(v.Y(float(g.center(-2 * g.R)))), 300, (255, 190, 215),
                   0.5 * math.exp(-(t - g.T_V) / 0.55))
        if tips is not None:
            (px, py), (cx_, cy_), vis = tips
            radial(cv, px, py, 360, PINK_GLOW, (0.13 + 0.06 * e) * vis)
            radial(cv, cx_, cy_, 360, CYAN_GLOW, (0.11 + 0.05 * e) * vis * cyan_life(t))
        ox, oy = -v.wx * v.sx * (1 - v.rv), v.wy * v.sy * (1 - v.rv)     # the paper slides the other way
        for o in self.bokeh:
            x = (o["x"] + o["vx"] * t + ox * o["z"]) % (W + 220) - 110
            y = (o["y"] + o["vy"] * t + oy * o["z"]) % (H + 220) - 110
            c = mix(mix(a, b, o["warm"]), (255, 255, 255), 0.25)
            al = o["a"] * (0.7 + 0.3 * math.sin(t * 0.9 + o["ph"])) * (1 + 0.55 * e)
            r = o["r"]
            cv.drawCircle(x, y, r, paint(c, al * 0.75, blur=r * 0.12, add=True))
            cv.drawCircle(x, y, r * 0.94, paint(c, al * 0.8, width=2.0, blur=1.5, add=True))
        for s_ in self.stars:
            al = s_["a"] * (0.5 + 0.5 * math.sin(t * s_["w"] + s_["ph"]))
            cv.drawCircle((s_["x"] - 6 * t + ox * s_["z"]) % W, (s_["y"] - 5 * t + oy * s_["z"]) % H, s_["r"],
                          paint((235, 240, 255), al, add=True))

    # ── graph paper ──
    def grid(self, cv, t, v, alpha):
        if alpha <= 0.01:
            return
        steps = (1, 2, 5, 10, 20, 50, 100)
        mx = next(m for m in steps if m * v.sx >= 190)
        my = next(m for m in steps if m * v.sy >= 190)
        cv.saveLayer()
        x0, x1 = v.wx - v.ax / v.sx, v.wx + (W - v.ax) / v.sx
        y0, y1 = v.wy - (H - v.ay) / v.sy, v.wy + v.ay / v.sy
        label_y = clamp(float(v.Y(0.0)) + 34, 430, 1640)
        for major in (False, True):
            sub = mx if major else mx / 5
            for i in range(math.floor(x0 / sub), math.ceil(x1 / sub) + 1):
                if not major and i % 5 == 0:
                    continue
                x = i * sub
                px = float(v.X(x))
                axis = major and i == 0
                al = (0.62 if axis else 0.32 if major else 0.15) * alpha
                cv.drawLine(px, 0, px, H, paint(INK if axis else GRID, al, width=2.2 if axis else 1.5))
                if major and not axis and 40 < px < W - 40 and not self.near_label(px, label_y):
                    cv.drawString(("%g" % x).replace("-", "−"), px + 8, label_y, self.tick_font,
                                  paint(INK, 0.5 * alpha * (1 - v.rv)))
            sub = my if major else my / 5
            for i in range(math.floor(y0 / sub), math.ceil(y1 / sub) + 1):
                if not major and i % 5 == 0:
                    continue
                y = i * sub
                py = float(v.Y(y))
                axis = major and i == 0
                al = (0.62 if axis else 0.32 if major else 0.15) * alpha
                cv.drawLine(0, py, W, py, paint(INK if axis else GRID, al, width=2.2 if axis else 1.5))
                if major and not axis and 430 < py < 1640:
                    cv.drawString(("%g" % y).replace("-", "−"), 34, py - 9, self.tick_font, paint(INK, 0.5 * alpha * (1 - v.rv)))
        sh = skia.GradientShader.MakeLinear([skia.Point(0, 0), skia.Point(0, H)],
                                            [col((0, 0, 0), 0), col((0, 0, 0), 1), col((0, 0, 0), 1), col((0, 0, 0), 0)],
                                            [0.10, 0.30, 0.76, 0.93])
        cv.drawRect(skia.Rect.MakeWH(W, H), skia.Paint(Shader=sh, BlendMode=skia.BlendMode.kDstIn))
        cv.restore()

    def near_label(self, x, y):
        return any(x0 - 70 < x < x1 + 20 and y0 - 30 < y < y1 + 40 for x0, y0, x1, y1 in self.label_boxes)

    def staff(self, cv, t, v):
        a = smooth(T_RADIO - 0.1, T_RADIO + 0.6, t)
        if a <= 0.01:
            return
        for y in g.STAFF:
            py = float(v.Y(y))
            sh = skia.GradientShader.MakeLinear([skia.Point(0, py), skia.Point(W, py)],
                                                [col(INK, 0), col(INK, 0.42 * a), col(INK, 0.42 * a), col(INK, 0)],
                                                [0.0, 0.14, 0.86, 1.0])
            p = skia.Paint(AntiAlias=True, Shader=sh, Style=skia.Paint.kStroke_Style, StrokeWidth=2.2)
            cv.drawLine(0, py, W, py, p)

    # ── the two graphs ──
    def graphs(self, cv, t, e, v, x_end):
        n_all = int(np.searchsorted(g.SX_ALL, x_end, side="right"))
        xs = np.append(g.SX_ALL[:n_all], x_end)
        P = np.append(g.SP_ALL[:n_all], float(g.pink(x_end)))
        C = np.append(g.SC_ALL[:n_all], float(g.cyan(x_end)))
        X = v.X(xs)
        i0 = max(int(np.searchsorted(X, -140)) - 1, 0)
        i1 = min(int(np.searchsorted(X, W + 140)) + 1, len(xs))
        if i1 - i0 < 2:
            return
        xs, X, YP, YC = xs[i0:i1], X[i0:i1], v.Y(P[i0:i1]), v.Y(C[i0:i1])
        n = len(X)
        wk = v.wk
        cl = cyan_life(t)
        glow = 0.85 + 0.30 * e
        if T_DROP <= t < T_RADIO:
            wk = wk * (1 + 0.10 * e)
        nh = max(int(np.searchsorted(xs, 0.0, side="right")), 1)      # the oval ends here
        nb = max(int(np.searchsorted(xs, g.XS, side="right")), 2)     # the climb ends here

        # the space between them
        band = skia.Path()
        band.setFillType(skia.PathFillType.kEvenOdd)
        band.addPoly([skia.Point(float(a), float(b)) for a, b in zip(X, YP)] +
                     [skia.Point(float(a), float(b)) for a, b in zip(X[::-1], YC[::-1])], True)
        cv.drawPath(band, paint(mix(PINK, CYAN, 0.5), 0.06, add=True))
        warm = 0.17 * (1 - smooth(1.0, 9.0, t)) * (1 + 0.5 * self.vg)
        if warm > 0.004 and nh >= 3:                            # ... and it is warm while they are still near
            top, bot = float(YP[:nh].min()), float(YC[:nh].max())
            sh = skia.GradientShader.MakeLinear([skia.Point(0, top), skia.Point(0, bot)],
                                                [col(PINK, warm), col((190, 80, 240), warm * 0.75), col(CYAN, warm * 0.8)],
                                                [0.0, 0.5, 1.0])
            pw = skia.Paint(AntiAlias=True, Shader=sh, BlendMode=skia.BlendMode.kPlus)
            pw.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 6))
            cv.drawPath(poly(np.concatenate([X[:nh], X[:nh][::-1]]), np.concatenate([YP[:nh], YC[:nh][::-1]]), True), pw)
        if nb - nh > 3:                                         # the pockets between them glow, and swell on the beat
            m = slice(nh - 1, nb)
            pocket = skia.Path()
            pocket.setFillType(skia.PathFillType.kEvenOdd)
            pocket.addPoly([skia.Point(float(a), float(b)) for a, b in zip(X[m], YP[m])] +
                           [skia.Point(float(a), float(b)) for a, b in zip(X[m][::-1], YC[m][::-1])], True)
            a_ = (0.10 + 0.14 * e) * (1 - 0.6 * v.rv)
            cv.drawPath(pocket, paint((225, 110, 230), a_, blur=3, add=True))
        if v.rv > 0.01 and nh > 4:                              # the space between them was the body of the note
            a = smooth(T_RADIO - 0.1, T_RADIO + 0.5, t) * (0.46 + 0.07 * math.sin((t - T_RADIO) * 2.4))
            head = poly(np.concatenate([X[:nh], X[:nh][::-1]]), np.concatenate([YP[:nh], YC[:nh][::-1]]), True)
            top, bot = float(YP[:nh].min()), float(YC[:nh].max())
            sh = skia.GradientShader.MakeLinear([skia.Point(0, top), skia.Point(0, bot)],
                                                [col(PINK, a), col((190, 80, 240), a * 0.8), col(CYAN, a * 0.6)],
                                                [0.0, 0.55, 1.0])
            p = skia.Paint(AntiAlias=True, Shader=sh, BlendMode=skia.BlendMode.kPlus)
            p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 5))
            cv.drawPath(head, p)

        # glow: full while they are apart, tighter once they are close (two wide glows side by side turn to fog)
        sing = (1 + 0.5 * self.vg * (1 - self.singer), 1 + 0.5 * self.vg * self.singer)
        for ys, gc, k in ((YP, PINK_GLOW, sing[0]), (YC, CYAN_GLOW, cl * sing[1])):
            if nh >= 2:
                path = poly(X[:nh], ys[:nh])
                cv.drawPath(path, paint(gc, 0.34 * glow * k, width=27 * wk, blur=19 * wk, add=True))
                cv.drawPath(path, paint(gc, 0.62 * glow * k, width=11 * wk, blur=5 * wk, add=True))
            if nb - nh >= 1:
                path = poly(X[nh - 1:nb], ys[nh - 1:nb])
                cv.drawPath(path, paint(gc, 0.20 * glow * k, width=22 * wk, blur=14 * wk, add=True))
                cv.drawPath(path, paint(gc, 0.50 * glow * k, width=10 * wk, blur=4 * wk, add=True))

        def core(path, c, k, w=6.4):
            cv.drawPath(path, paint(c, 0.55 + 0.45 * k, width=w * wk))
            cv.drawPath(path, paint(mix(c, (255, 255, 255), 0.72), 0.8 * k, width=w * wk * 0.36))

        def seg(a_, b_, ys):
            p = skia.Path()
            p.moveTo(float(X[a_]), float(ys[a_]))
            for k in range(a_ + 1, b_ + 1):
                p.lineTo(float(X[k]), float(ys[k]))
            return p

        core(poly(X[:nb], YP[:nb]), PINK, 1.0)
        core(poly(X[:nb], YC[:nb]), CYAN, cl)
        # the weave: they take turns passing in front; the one in front casts a soft shadow on the other
        d = YP - YC
        far = v.rv > 0.3
        lo = int(np.searchsorted(g.T_CROSS, 0))
        for ci, (tc, xc, pink_front, on_beat, on_oh) in enumerate(g.CROSS):
            if xc >= x_end - 1e-6:
                break
            if xc < xs[0] or xc > xs[-1] or xc >= g.XS - 1e-6:
                continue
            c = int(np.searchsorted(xs, xc))
            if c < 2 or c > nb - 3:
                continue
            ys, colr, k = (YP, PINK, 1.0) if pink_front else (YC, CYAN, cl)
            nxt = g.CROSS[ci + 1][1] if ci + 1 < len(g.CROSS) else g.XS
            half = max(int(0.42 * (np.searchsorted(xs, nxt) - c)), 3)
            if far:                                             # seen from far away: just alternate which one lies on top
                if pink_front:
                    core(seg(c, min(c + int(half / 0.42), nb - 1), YP), PINK, 1.0)
                continue
            slope = (ys[c + 1] - ys[c - 1]) / max(X[c + 1] - X[c - 1], 1e-6)
            reach = 15.0 * wk * math.sqrt(1 + slope * slope)
            a_ = c
            while a_ > 0 and abs(d[a_]) < reach and c - a_ < half:
                a_ -= 1
            b_ = c
            while b_ < nb - 1 and abs(d[b_]) < reach and b_ - c < half:
                b_ += 1
            if b_ - a_ < 2:
                continue
            path = seg(a_, b_, ys)
            cv.drawPath(path, paint(BG, 0.5, width=12.5 * wk, blur=3.2 * wk))
            core(path, colr, k)

        if n - nb >= 1:                                          # the same curve now: drawn side by side
            j0 = max(nb - 1, 0)
            for ys_, colr, gc, off in ((YP, PINK, PINK_GLOW, 1.0), (YC, CYAN, CYAN_GLOW, -1.0)):
                path = poly(X[j0:] + off * 1.9 * wk, ys_[j0:] - off * 2.7 * wk)
                cv.drawPath(path, paint(gc, 0.22 * glow, width=22 * wk, blur=14 * wk, add=True))
                cv.drawPath(path, paint(gc, 0.50 * glow, width=10 * wk, blur=4 * wk, add=True))
            for ys_, colr, gc, off in ((YP, PINK, PINK_GLOW, 1.0), (YC, CYAN, CYAN_GLOW, -1.0)):
                core(poly(X[j0:] + off * 1.9 * wk, ys_[j0:] - off * 2.7 * wk), colr, 1.0, 5.2)

    # ── the pen tips ──
    def tip_state(self, t):
        xt = float(g.x_tip(t))
        return xt, float(g.pink(xt)), float(g.cyan(xt))

    def thread(self, cv, t, e, v, ts):
        if t >= T_DROP + 0.25:
            return
        xt, yp, yc = ts
        px, py, cy_ = float(v.X(xt)), float(v.Y(yp)), float(v.Y(yc))
        gap = cy_ - py
        vis = 1 - smooth(T_DROP - 0.1, T_DROP + 0.2, t)
        if gap < 24 or vis <= 0.01:
            return
        strain = smooth(5.5, 10.5, t) * (1 - smooth(T_KICK, T_KICK + 0.2, t))
        sway = (1 - 0.4 * strain) * min(40.0, gap * 0.05) * math.sin(t * 3.1)
        sway2 = (1 - 0.4 * strain) * min(26.0, gap * 0.03) * math.sin(t * 4.3 + 1.9)

        def pt(u):
            env_ = math.sin(math.pi * u)
            return px + env_ * sway + math.sin(2 * math.pi * u) * sway2, py + gap * u

        path = skia.Path()
        for i in range(81):
            x_, y_ = pt(i / 80)
            path.moveTo(x_, y_) if i == 0 else path.lineTo(x_, y_)
        al = THREAD_A(t) * vis * clamp(gap / 110) * (0.9 + 0.1 * e)
        period = 13.5 + 17.0 * strain
        dot = skia.DashPathEffect.Make([0.5, period - 0.5], (46.0 * t) % period)
        core_c = mix((226, 205, 255), (150, 165, 235), strain)
        g1 = paint(core_c, al * 0.45, width=11, blur=5, add=True)
        g1.setPathEffect(dot)
        c1 = paint(core_c, al, width=4.6 - 1.2 * strain, add=True)
        c1.setPathEffect(dot)
        cv.drawPath(path, g1)
        cv.drawPath(path, c1)
        d = t - T_KICK                                           # the kick: the thread lights up from end to end
        if 0 <= d < 0.5:
            cv.drawPath(path, paint((240, 235, 255), 0.75 * (1 - d / 0.5) ** 1.5, width=5, blur=3, add=True))

        for t0, t1, who, reach, size in CALLS:
            u = (t - t0) / (t1 - t0)
            if not 0 <= u <= 1.0:
                continue
            if reach >= 1:
                uu = u * u * (3 - 2 * u)
                fade = smooth(0, 0.1, u) * (1 - smooth(0.93, 1.0, u))
            else:                                                # runs out of strength on the way
                uu = (1 - (1 - u) ** 2.2) * reach
                fade = smooth(0, 0.1, u) * (1 - smooth(0.5, 1.0, u)) * (0.75 + 0.25 * math.sin(t * 31))
            x_, y_ = pt(uu if who == "p" else 1 - uu)
            c = PINK if who == "p" else CYAN
            if reach < 1 and u > 0.62:                           # it gives out: a few embers fall away
                er = np.random.default_rng(int(t0 * 100))
                for _ in range(9):
                    ea, es, el = er.uniform(0, 6.283), er.uniform(20, 95), er.uniform(0.45, 1.0)
                    age = (u - 0.62) * (t1 - t0) - er.uniform(0, 0.25)
                    if 0 < age < el:
                        q = 1 - age / el
                        cv.drawCircle(x_ + math.cos(ea) * es * age, y_ + math.sin(ea) * es * age + 70 * age * age,
                                      2.6 * q + 0.6, paint(mix(c, (255, 255, 255), 0.4), 0.85 * q * vis, add=True))
            cv.drawCircle(x_, y_, 30 * size, paint(c, 0.66 * fade * vis, blur=13, add=True))
            cv.drawCircle(x_, y_, 7.0 * size, paint((255, 255, 255), 0.95 * fade * vis, add=True))
            tail_dir = 1 if who == "p" else -1
            for j in range(1, 6):                                # a short tail
                xj, yj = pt(clamp((uu if who == "p" else 1 - uu) - tail_dir * 0.012 * j))
                cv.drawCircle(xj, yj, (5.6 - 0.8 * j) * size, paint(c, 0.55 * fade * vis * (1 - j / 6), add=True))

    def arrivals(self, cv, t, v, ts):
        """A tip lights up when a call reaches it."""
        xt, yp, yc = ts
        px = float(v.X(xt))
        for t0, t1, who, reach, size in CALLS:
            d = t - t1
            if reach < 1 or not 0 <= d < 0.9:
                continue
            y = float(v.Y(yc if who == "p" else yp))
            gc = CYAN_GLOW if who == "p" else PINK_GLOW
            f = math.exp(-d / 0.28)
            radial(cv, px, y, 150 * size, gc, 0.45 * f)
            radial(cv, px, y, 56 * size, (255, 255, 255), 0.6 * f)

    def tips(self, cv, t, e, v, ts):
        xt, yp, yc = ts
        vis = 1 - smooth(T_RADIO + 0.15, T_RADIO + 1.1, t)
        if vis <= 0.01:
            return
        px, py, cy_ = float(v.X(xt)), float(v.Y(yp)), float(v.Y(yc))
        flare = math.exp(-max(t - T_KICK, 0) / 0.4) * (t >= T_KICK)
        cl = cyan_life(t)
        soft = 0.7 if t >= T_DROP else 1.0                      # close together now: less glare, so both stay readable
        size = clamp(v.z / 1.1, 0.5, 1.0) * (1 - 0.45 * v.rv)
        both = [(px, py, PINK, PINK_GLOW, vis), (px, cy_, CYAN, CYAN_GLOW, vis * cl)]
        lift = (1 + 0.4 * self.vg * (1 - self.singer), 1 + 0.4 * self.vg * self.singer)
        if t >= T_TOP:                                           # the same point now: side by side
            k = 6.5 * size
            both = [(px + 0.7 * k, py - k, PINK, PINK_GLOW, vis), (px - 0.7 * k, py + k, CYAN, CYAN_GLOW, vis)]
        for (x, y, c, gc, a), up in zip(both, lift):
            r = (13.5 + 3.2 * max(0.0, e - 0.2) + 5 * flare) * (0.82 + 0.18 * v.wk) * size * (1 + 0.22 * (up - 1))
            if up > 1.02:
                radial(cv, x, y, 210, gc, 0.2 * (up - 1) / 0.4)
            if flare > 0.02:
                radial(cv, x, y, 150 * flare + 50, gc, 0.45 * flare)
            cv.drawCircle(x, y, r * 3.2, paint(gc, (0.32 + 0.14 * e) * a * soft, blur=r * 1.5, add=True))
            cv.drawCircle(x, y, r * 1.5, paint(gc, 0.55 * a * soft, blur=r * 0.55, add=True))
            cv.drawCircle(x, y, r, paint(mix(c, (255, 255, 255), 0.25), a))
            cv.drawCircle(x, y, r * 0.6, paint((255, 252, 255), a))
            L = (34 + 28 * e) * size * soft
            for dx, dy in ((L, 0), (0, L * 0.7)):
                sh = skia.GradientShader.MakeLinear([skia.Point(x - dx, y - dy), skia.Point(x + dx, y + dy)],
                                                    [col(c, 0), col((255, 255, 255), 0.75 * a), col(c, 0)], [0, .5, 1])
                p = skia.Paint(AntiAlias=True, Shader=sh, Style=skia.Paint.kStroke_Style, StrokeWidth=2.0,
                               BlendMode=skia.BlendMode.kPlus)
                cv.drawLine(x - dx, y - dy, x + dx, y + dy, p)

    def sparks(self, cv, t, v):
        lo = int(np.searchsorted(self.sp_t, t - 1.35))
        hi = int(np.searchsorted(self.sp_t, t, side="right"))
        if hi <= lo:
            return
        age = t - self.sp_t[lo:hi]
        life = self.sp_life[lo:hi]
        d = (1 - np.exp(-age * 2.0)) / 2.0
        px = v.X(self.sp_x[lo:hi]) + self.sp_vx[lo:hi] * d
        py = v.Y(self.sp_y[lo:hi]) + self.sp_vy[lo:hi] * d
        q = 1 - age / life
        ok = (age < life) & (age > 0.02) & (px > -20) & (px < W + 20) & (py > -20) & (py < H + 20)
        cl = cyan_life(t)
        for k in np.nonzero(ok)[0]:
            which = self.sp_which[lo + k]
            qq = float(q[k]) * (cl if which else 1.0)
            c = CYAN if which else PINK
            r = float(self.sp_r[lo + k])
            cv.drawCircle(float(px[k]), float(py[k]), r * 2.5 * qq, paint(c, 0.3 * qq, blur=4, add=True))
            cv.drawCircle(float(px[k]), float(py[k]), r * 0.78 * qq + 0.4, paint(mix(c, (255, 255, 255), 0.55), 0.92 * qq, add=True))

    def glints(self, cv, t, v):
        """A small star every time they cross; bigger when it lands on a beat."""
        lo = int(np.searchsorted(g.T_CROSS, t - 0.4))
        hi = int(np.searchsorted(g.T_CROSS, t, side="right"))
        for tc, xc, pink_front, on_beat, on_oh in g.CROSS[lo:hi]:
            on_beat = on_beat or on_oh
            d = t - tc
            life = 0.4 if on_beat else 0.24
            if not 0 <= d < life:
                continue
            x, y = float(v.X(xc)), float(v.Y(float(g.center(xc))))
            big = 1.0 if on_beat else 0.4
            f = (1 - d / life) ** 2
            radial(cv, x, y, 110 * big, (255, 240, 250), 0.5 * f * big)
            L = (40 + 60 * big) * (0.5 + 0.5 * f)
            for dx, dy in ((L, 0), (0, L * 0.8)):
                sh = skia.GradientShader.MakeLinear([skia.Point(x - dx, y - dy), skia.Point(x + dx, y + dy)],
                                                    [col((255, 255, 255), 0), col((255, 255, 255), 0.9 * f * (0.5 + 0.5 * big)),
                                                     col((255, 255, 255), 0)], [0, .5, 1])
                p = skia.Paint(AntiAlias=True, Shader=sh, Style=skia.Paint.kStroke_Style, StrokeWidth=2.2,
                               BlendMode=skia.BlendMode.kPlus)
                cv.drawLine(x - dx, y - dy, x + dx, y + dy, p)

    def floaters(self, cv, t, v):
        for born, wx, wy, vx, vy, s, life, rot, kind, tint in self.float:
            q = (t - born) / life
            if not 0 <= q <= 1 or t >= T_RADIO:
                continue
            age = q * life
            dd = (1 - math.exp(-age * 2.2)) / 2.2
            x = float(v.X(wx)) + vx * dd
            y = float(v.Y(wy)) + vy * dd + 60 * age * age
            a = smooth(0, 0.08, q) * (1 - smooth(0.55, 1.0, q))
            c = mix(mix(PINK, (255, 200, 228), tint), (160, 225, 255), 0.5 if tint > 0.72 else 0.0)
            cv.save()
            cv.translate(x, y)
            cv.rotate(rot * (0.4 + q))
            path = (mini_heart if kind == "h" else mini_note)(s * (0.6 + 0.5 * min(1, q * 3)))
            cv.drawPath(path, paint(c, 0.6 * a, blur=8, add=True))
            cv.drawPath(path, paint(c, 0.93 * a))
            cv.restore()
        if t >= T_RADIO:
            for h in self.end_float:
                q = (t - T_RADIO - h["d"]) / h["life"]
                if not 0 <= q <= 1:
                    continue
                a = smooth(0, 0.15, q) * (1 - smooth(0.6, 1.0, q)) * 0.9
                c = mix(mix(PINK, (255, 200, 228), h["c"]), (160, 225, 255), 0.6 if h["c"] > 0.6 else 0.0)
                cv.save()
                cv.translate(h["x"] + 16 * math.sin(q * 5 + h["c"] * 6), h["y"] - h["up"] * ease_out(q, 2))
                cv.rotate(h["rot"] * (0.3 + q))
                path = (mini_heart if h["kind"] == "h" else mini_note)(h["s"])
                cv.drawPath(path, paint(c, 0.55 * a, blur=8, add=True))
                cv.drawPath(path, paint(c, 0.9 * a))
                cv.restore()

    # ── the three big moments ──
    def kick_layer(self, cv, t, v, ts):
        d = t - T_KICK
        if not 0 <= d < 1.2:
            return
        xt, yp, yc = ts
        x, y = float(v.X(xt)), 0.5 * (float(v.Y(yp)) + float(v.Y(yc)))
        radial(cv, x, y, 900, (190, 200, 255), 0.34 * math.exp(-d / 0.3))

    def drop_layer(self, cv, t, v):
        d = t - T_DROP
        if not -0.5 <= d <= 2.2:
            return
        x, y = float(v.X(0.0)), float(v.Y(0.0))
        if d < 0:
            radial(cv, x, y, 300, (255, 210, 235), 0.34 * smooth(-0.5, 0.0, d))
            return
        f = math.exp(-d / 0.4)
        radial(cv, x, y, 360, (255, 238, 250), 0.40 * f)
        radial(cv, x, y, 1000, (255, 170, 225), 0.30 * math.exp(-d / 0.7))
        span = 260 + 620 * ease_out(d / 0.5)
        sh = skia.GradientShader.MakeLinear([skia.Point(x - span, y), skia.Point(x + span, y)],
                                            [col((140, 190, 255), 0), col((255, 238, 250), 0.6 * f), col((140, 190, 255), 0)],
                                            [0, 0.5, 1])
        p = skia.Paint(Shader=sh, BlendMode=skia.BlendMode.kPlus)
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 3))
        cv.drawRect(skia.Rect.MakeLTRB(x - span, y - 3.2, x + span, y + 3.2), p)
        u = clamp(d / 1.2)                                         # the one ring of the reel
        r = 30 + 560 * ease_out(u)
        cv.drawCircle(x, y, r, paint(mix(PINK, (255, 238, 250), 0.5), 0.5 * (1 - u) ** 2, width=10, blur=10, add=True))
        cv.drawCircle(x, y, r, paint((255, 238, 250), 0.85 * (1 - u) ** 2, width=2.0, add=True))
        rng = np.random.default_rng(7)
        for _ in range(56):
            ang, sp = rng.uniform(0, 6.283), rng.uniform(90, 720)
            life = rng.uniform(0.3, 0.8)
            if d < life:
                dd = sp * (1 - math.exp(-d * 3.2)) / 3.2
                q = 1 - d / life
                cv.drawCircle(x + math.cos(ang) * dd, y + math.sin(ang) * dd + 90 * d * d, 3.4 * q + 0.7,
                              paint((255, 222, 240), q, add=True))

    def last_layer(self, cv, t, v):
        d = t - T_RADIO
        if d < 0:
            return
        radial(cv, RV_A[0], RV_A[1], 1150, (255, 226, 244), 0.36 * math.exp(-d / 0.3))
        cv.drawRect(skia.Rect.MakeWH(W, H), paint((255, 230, 244), 0.22 * math.exp(-d / 0.18), add=True))
        q = (d - 0.45) / 1.4                                    # one pass of light along the whole way they came
        if 0 <= q <= 1:
            s_pos = ease_out(q, 1.6) * g.ARC[-1]
            i = int(np.searchsorted(g.ARC, s_pos))
            j = int(np.searchsorted(g.ARC, max(s_pos - 26.0, 0)))
            if i - j >= 2:
                for ys in (g.SP_ALL, g.SC_ALL):
                    path = poly(v.X(g.SX_ALL[j:i]), v.Y(ys[j:i]))
                    cv.drawPath(path, paint((255, 255, 255), 0.5, width=16, blur=9, add=True))
                    cv.drawPath(path, paint((255, 255, 255), 0.9, width=4.5, add=True))

    def let_go(self, cv, t, v):
        """The whole picture turns to light and drifts up."""
        if t < T_DIS:
            return
        for x, y, c, delay, life, vx, vy, r in self.dust:
            q = (t - T_DIS - delay) / life
            if not 0 <= q <= 1:
                continue
            age = q * life
            px = float(v.X(x)) + vx * age + 14 * math.sin(age * 4 + x)
            py = float(v.Y(y)) + vy * age * (0.4 + 0.6 * q)
            a = (1 - q) ** 1.4 * smooth(0, 0.1, q)
            cv.drawCircle(px, py, r * 2.4, paint(c, 0.32 * a, blur=4, add=True))
            cv.drawCircle(px, py, r * (1 - 0.4 * q), paint(mix(c, (255, 255, 255), 0.45), a, add=True))

    def vignette(self, cv, e):
        sh = skia.GradientShader.MakeRadial(skia.Point(W / 2, H * 0.49), H * (0.68 + 0.014 * e),
                                            [col((0, 0, 0), 0), col((0, 0, 0), 0.16), col((0, 0, 0), 0.70)],
                                            [0.42, 0.72, 1.0])
        cv.drawRect(skia.Rect.MakeWH(W, H), skia.Paint(Shader=sh))

    # ── one frame (before bloom) ──
    def frame(self, cv, t, i):
        e = float(self.env[min(i, len(self.env) - 1)])
        self.e = e
        v = View(t)
        self.v = v
        self.vg = float(self.voice[min(i, len(self.voice) - 1)]) * (1 - smooth(T_KICK - 0.4, T_KICK, t))
        self.singer = who_sings(t)
        ts = self.tip_state(min(t, T_RADIO))
        self.ts = ts
        xt, yp, yc = ts
        tips_xy = ((float(v.X(xt)), float(v.Y(yp))), (float(v.X(xt)), float(v.Y(yc))), 1.0)
        self.rows = self.label_rows(t)
        self.label_boxes = [(x, y, x + img.width() * sc, y + img.height() * sc) for img, x, y, c, a, sc in self.rows if a > 0.05]
        self.background(cv, t, e, v, tips_xy)
        cv.save()
        shake = 6.0 * smooth(T_RISE + 0.6, T_DROP - 0.05, t) if t < T_DROP else 9.0 * math.exp(-(t - T_DROP) / 0.22)
        if T_DROP < t < T_RADIO:
            shake += 2.2 * max(0.0, e - 0.5)
        punch = 1 + 0.012 * max(0.0, e - 0.45) + (0.035 * math.exp(-(t - T_DROP) / 0.18) if t >= T_DROP else 0)
        cv.translate(540 + shake * math.sin(t * 73), 960 + 0.6 * shake * math.cos(t * 59))
        cv.scale(punch, punch)
        cv.translate(-540, -960)
        self.grid(cv, t, v, (0.85 + 0.15 * e) * (1 - 0.66 * v.rv))
        ink = 1 - smooth(T_DIS + 0.1, T_DIS + 0.95, t)          # the picture lets go at the very end
        if ink < 0.999:
            cv.saveLayerAlpha(None, int(255 * ink))
        self.staff(cv, t, v)
        self.graphs(cv, t, e, v, xt)
        if ink < 0.999:
            cv.restore()
        if t < T_RADIO:
            self.thread(cv, t, e, v, ts)
            self.kick_layer(cv, t, v, ts)
        self.drop_layer(cv, t, v)
        self.glints(cv, t, v)
        self.sparks(cv, t, v)
        self.floaters(cv, t, v)
        self.tips(cv, t, e, v, ts)
        if t < T_DROP:
            self.arrivals(cv, t, v, ts)
        self.last_layer(cv, t, v)
        self.let_go(cv, t, v)
        cv.restore()
        self.vignette(cv, e)

    # ── text, drawn after bloom so it stays crisp ──
    def label_rows(self, t):
        """[(image, x, y, colour, alpha, scale)] for the equations that ride with the tips."""
        v, (xt, yp, yc) = self.v, self.ts
        if t >= T_TOP:
            return []
        px, py, cy_ = float(v.X(xt)), float(v.Y(yp)), float(v.Y(yc))
        first = 1 - smooth(T_DROP - 0.35, T_DROP - 0.1, t)
        second = smooth(T_DROP + 0.35, T_DROP + 0.85, t) * (1 - smooth(T_TOP - 0.35, T_TOP - 0.05, t))
        s, out = 0.66, []
        if first > 0.01:
            a = first * smooth(80, 200, cy_ - py)
            axis = float(v.Y(0.0))
            for img, yy, c, k in ((self.lbl["p1"], py - self.lbl["p1"].height() * s - 26, PINK, 1.0),
                                  (self.lbl["c1"], cy_ + 30, CYAN, 0.55 + 0.45 * cyan_life(t))):
                h = img.height() * s
                if yy < axis + 8 and yy + h > axis - 8:                 # keep clear of the x-axis
                    yy = axis - h - 12 if img is self.lbl["p1"] else axis + 14
                out.append((img, clamp(px + 76, 24, W - img.width() * s - 44), clamp(yy, 420, 1640), c, a * k, s))
        if second > 0.01:                                         # in the chorus they share one spot: stack the two
            top = clamp(min(py, cy_) - 215, 430, 1500)
            x = clamp(px + 70, 24, W - self.lbl["c2"].width() * s - 44)
            out.append((self.lbl["p2"], x, top - 72, PINK, second, s))
            out.append((self.lbl["c2"], x, top, CYAN, second, s))
            for key, t0, t1 in (("k1", T_DROP, bar(9)), ("k2", bar(9), bar(10)), ("k3", bar(10), bar(11)),
                                ("k4", T_OH[0], T_TOP + 1)):
                # k doubles with each bar, then eases off for the "oh"s
                if t0 <= t < t1:
                    pop = 1 + 0.35 * math.exp(-(t - t0) / 0.12) * (t0 > T_DROP)
                    out.append((self.lbl[key], x, top + 74, (255, 236, 248), second, s * pop))
        return out

    def labels(self, cv, t):
        for img, x, y, c, a, sc in self.rows:
            draw_tex(cv, img, x, y, mix(c, (255, 255, 255), 0.25), a, sc)
        if t >= T_RADIO:
            a = smooth(T_RADIO + 0.8, T_RADIO + 1.4, t) * (1 - smooth(T_DIS - 0.2, T_DIS + 0.5, t))
            for key, y in (("e1", 1660.0), ("e2", 1716.0), ("e3", 1778.0)):
                img = self.lbl[key]
                s = min(0.56, 980.0 / img.width())
                draw_tex(cv, img, (W - img.width() * s) / 2, y, (244, 222, 250), 0.85 * a, s)

    LINES = [
        (0.0, 3.4, "we drifted."),
        (5.9, 8.6, "i kept looking for you."),
        (9.2, 10.95, "you were looking too."),
        (13.2, 16.6, "and then, slowly,"),
        (T_DROP + 0.3, T_DROP + 3.1, "found you."),
        (T_RADIO + 0.3, T_DIS - 0.1, "it was a love song the whole time."),
    ]

    def story(self, cv, t):
        for tin, tout, text in self.LINES:
            fo = 0.5
            if not (tin - 0.01 <= t <= tout + fo):
                continue
            first = tin <= 0.0
            a = ((0.45 + 0.55 * smooth(T_START, T_START + 0.3, t)) if first else smooth(tin, tin + 0.5, t)) * (1 - smooth(tout, tout + fo, t))
            if a <= 0.004:
                continue
            font = skia.Font(self.tf_i, 66)
            font.setSubpixel(True)
            wd = font.measureText(text)
            if wd > 960:
                font = skia.Font(self.tf_i, 66 * 960 / wd)
                font.setSubpixel(True)
                wd = font.measureText(text)
            x = (W - wd) / 2
            y = 322 + (0 if first else 14 * (1 - ease_out((t - tin) / 0.6)))
            cv.drawString(text, x, y, font, paint((0, 0, 0), 0.75 * a, blur=11))
            cv.drawString(text, x, y, font, paint((255, 160, 220), 0.55 * a, blur=14, add=True))
            cv.drawString(text, x, y, font, paint((250, 246, 255), a))

    def overlay(self, cv, t):
        self.labels(cv, t)
        self.story(cv, t)
        f = smooth(DUR - 0.55, DUR - 0.1, t)                     # no fade-in: it starts on the first frame
        if f > 0.001:
            cv.drawRect(skia.Rect.MakeWH(W, H), paint((0, 0, 0), f))


class Renderer:
    def __init__(self):
        self.scene = Scene()
        self.surf = skia.Surface(W, H)
        self.small = skia.Surface(W // 4, H // 4)
        rng = np.random.default_rng(2)
        self.noise = [rng.integers(-1, 2, (H, W, 1)).astype(np.int16) for _ in range(5)]
        m = [1.5, 0, 0, 0, -0.42, 0, 1.5, 0, 0, -0.42, 0, 0, 1.5, 0, -0.42, 0, 0, 0, 1, 0]
        self.bright = skia.ColorFilters.Matrix(m)

    def render(self, t, i=None):
        """t is song time; i is the output frame (the reel plays RATE times faster than the song)."""
        i = max(int(round((t - T_START) / RATE * FPS)), 0) if i is None else i
        cv = self.surf.getCanvas()
        self.scene.frame(cv, t, i)
        img = self.surf.makeImageSnapshot()                       # bloom
        sc = self.small.getCanvas()
        sc.clear(skia.ColorBLACK)
        samp = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
        sc.drawImageRect(img, skia.Rect.MakeWH(W // 4, H // 4), samp, skia.Paint(ColorFilter=self.bright))
        small = self.small.makeImageSnapshot()
        for sigma, alpha in ((5, 0.40), (16, 0.34)):
            p = skia.Paint(ImageFilter=skia.ImageFilters.Blur(sigma, sigma), BlendMode=skia.BlendMode.kPlus)
            p.setAlphaf(alpha)
            cv.save()
            cv.scale(4, 4)
            cv.drawImage(small, 0, 0, samp, p)
            cv.restore()
        self.scene.overlay(cv, t)
        arr = self.surf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)
        rgb = np.clip(arr[..., :3].astype(np.int16) + self.noise[i % 5], 0, 255).astype(np.uint8)
        return np.ascontiguousarray(np.dstack([rgb, np.full((H, W), 255, np.uint8)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--stills", default="")
    ap.add_argument("--out", default=A("out", "reel.mp4"))
    ap.add_argument("--from", dest="t_from", type=float, default=0.0)
    ap.add_argument("--to", dest="t_to", type=float, default=0.0)
    ap.add_argument("--small", action="store_true", help="half-size, faster encode (for review)")
    args = ap.parse_args()
    r = Renderer()
    if args.stills:
        os.makedirs(A("out", "stills"), exist_ok=True)
        for s in args.stills.split(","):
            t = float(s)
            skia.Image.fromarray(r.render(t), colorType=skia.kRGBA_8888_ColorType).save(A("out", "stills", f"t{t:06.2f}.png"))
            print("still", t)
    if args.render:
        t_to = args.t_to or DUR                                  # --from / --to are song times
        i0 = max(int(round((args.t_from - T_START) / RATE * FPS)), 0)
        i1 = int(round((t_to - T_START) / RATE * FPS))
        vf = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
        if args.small:
            vf = "scale=540:960:flags=area," + vf
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-ss", f"{i0 / FPS}", "-i", A("out", "clip_out.wav"), "-map", "0:v", "-map", "1:a", "-vf", vf,
               "-c:v", "libx264", "-preset", "fast" if args.small else "slow", "-crf", "23" if args.small else "16",
               "-maxrate", "20M", "-bufsize", "40M", "-profile:v", "high",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               "-af", "volume=-1.5dB", "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-t", f"{(i1 - i0) / FPS}",
               "-movflags", "+faststart", args.out]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for i in range(i0, i1):
            # each frame is drawn for a moment 20 ms into its own slot, so a hit shows on the frame in which it sounds
            proc.stdin.write(r.render(T_START + (i / FPS + 0.02) * RATE, i).tobytes())
            if (i - i0) % 150 == 0:
                print(f"frame {i}/{i1}", flush=True)
        proc.stdin.close()
        proc.wait()
        print("wrote", args.out)


if __name__ == "__main__":
    main()
