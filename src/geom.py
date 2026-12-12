"""The two graphs, and where their pen tips are at each moment.

  x <= 0 (the bridge):       pink  y = 0.4x + sqrt(22^2 - (x+22)^2)      far apart: the two halves of one oval
                             cyan  y = 0.4x - sqrt(22^2 - (x+22)^2)
  0 < x <= 37pi/4 (chorus):  pink  y = 6x - (7.5/k) sin kx                together: they climb, crossing on every
                             cyan  y = 6x + (7.5/k) sin kx                beat, then twice, then four times a beat
                             (k = 1.5, 3, 6: it doubles with each bar; then k = 4, a quarter slower,
                             while they sing "oh, oh, (oh, oh)": every "oh" lands on a crossing)
  x > 37pi/4 (the end):      both  y = 111pi/2 - (x - 37pi/4)^2 / 15      one curve

They meet at the origin on the chorus drop. Seen whole, with square axes, the picture is an eighth note."""
import math
import numpy as np
from scipy.interpolate import PchipInterpolator

from timeline import *

R = 22.0                          # the oval: a circle of radius 22, sheared
SHEAR = 0.4
STEP = 2 * math.pi / 3            # x per beat while they climb
QUARTER = math.pi / 4
KSEG = [(0.0, 1.5), (4 * STEP, 3.0), (8 * STEP, 6.0),      # (from x, k): the weave doubles at bars 9 and 10 ...
        (12 * STEP, 4.0)]                                  # ... then eases off for "oh, oh, (oh, oh)"
XS = 12 * STEP + 5 * QUARTER      # top of the stem: three bars of climbing, then five more turns for the "oh"s
YS = 6 * XS
FW = 30.0                         # the flag: how far right it goes (it falls FW^2 / 15 = 60)
FEASE = 1.5                       # the last stroke starts gently and whips into the crash
T_V = T_START - 0.10              # the tips leave the left end of the oval just before the reel starts

# after the kick they hurry toward each other, then slow as the gap closes
_BACK = PchipInterpolator([T_KICK, bar(5), bar(6), bar(7), T_DROP], [-R, -10.6, -5.4, -1.9, 0.0])


def _oh_profile():
    """The last bar of the climb, sung "oh, ohhh, (oh, ohhh)". They ease to about three quarters of their speed and
    never stop; they cross on every half-beat, so each "oh" lands on a crossing; they pick up on the answering "(oh)"
    and slow a little into the top. Returns (times, x) from the first "oh" to the top."""
    a, b, c, d = T_OH
    v0 = STEP / BEAT
    parts = [(a, b, lambda u: 0.7 + 0.3 * (1 - u) ** 5, QUARTER),            # ease off as the first "oh" lands
             (b, c, lambda u: 0.75 + 0 * u, 3 * QUARTER),                     # the held "oh": unhurried, steady
             (c, d, lambda u: 0.95 - 0.4 * u, QUARTER)]                       # the answer, slowing into the top
    ts, xs, x0 = [], [], 12 * STEP
    for t0, t1, speed, dist in parts:
        u = np.linspace(0, 1, 401)
        w = np.concatenate([[0], np.cumsum(0.5 * (speed(u[1:]) + speed(u[:-1])))])
        assert abs(w[-1] / 400 * v0 * (t1 - t0) / dist - 1) < 0.02, "each turn ends on its own \"oh\""
        ts.append(t0 + (t1 - t0) * u)
        xs.append(x0 + dist * w / w[-1])
        x0 += dist
    return np.concatenate(ts), np.concatenate(xs)


_OT, _OX = _oh_profile()


def _climb(t):
    """x while they climb: steady for three bars, then the last bar follows the voices."""
    t = np.asarray(t, float)
    return np.where(t > T_OH[0], np.interp(t, _OT, _OX), STEP * (t - T_DROP) / BEAT)


_TT = np.arange(T_DROP, T_TOP + 1e-9, 1 / 2000)
_XT = _climb(_TT)
assert np.all(np.diff(_XT) > 0), "the tips never go back"


def x_tip(t):
    t = np.asarray(t, float)
    u = np.clip((t - T_V) / (T_KICK - T_V), 0, 1)
    a = -2 * R + R * (0.7 * u + 0.3 * (1 - (1 - u) ** 4))      # they part quickly, then drift
    a = np.where(t <= T_KICK, a, _BACK(np.clip(t, T_KICK, T_DROP)))
    s = np.clip((t - T_TOP) / (T_RADIO - T_TOP), 0, 1)
    c = XS + FW * s ** FEASE
    return np.where(t < T_DROP, a, np.where(t < T_TOP, _climb(np.clip(t, T_DROP, T_TOP)), c))


def t_of_x(x):
    """When the tips are at x, on the climb."""
    return float(np.interp(x, _XT, _TT))


def half_gap(x):
    return np.sqrt(np.clip(R * R - (np.asarray(x, float) + R) ** 2, 0, None))


def k_of(x):
    x = np.asarray(x, float)
    idx = np.searchsorted(np.array([a for a, _ in KSEG[1:]]), x, side="right")
    return np.array([k for _, k in KSEG])[idx]


def weave(x):
    """Half the gap between them while they climb (pink is below when this is positive)."""
    k = k_of(x)
    return 7.5 / k * np.sin(k * np.asarray(x, float))


def _flag(x):
    return YS - np.clip(np.asarray(x, float) - XS, 0, None) ** 2 / 15.0


def center(x):
    x = np.asarray(x, float)
    return np.where(x <= 0, SHEAR * x, np.where(x <= XS, 6 * x, _flag(x)))


def pink(x):
    x = np.asarray(x, float)
    return np.where(x <= 0, SHEAR * x + half_gap(x), np.where(x <= XS, 6 * x - weave(x), _flag(x)))


def cyan(x):
    x = np.asarray(x, float)
    return np.where(x <= 0, SHEAR * x - half_gap(x), np.where(x <= XS, 6 * x + weave(x), _flag(x)))


# ── samples of the whole picture ──
_th = np.linspace(math.pi, 0, 720)
_xh = -R + R * np.cos(_th)
_xh[0], _xh[-1] = -2 * R, 0.0
_xs = np.linspace(0, XS, 4204)[1:]
_xf = XS + FW * np.linspace(0, 1, 601)[1:]
SX_ALL = np.concatenate([_xh, _xs, _xf])
SP_ALL = np.concatenate([SHEAR * _xh + R * np.sin(_th), pink(_xs), pink(_xf)])
SC_ALL = np.concatenate([SHEAR * _xh - R * np.sin(_th), cyan(_xs), cyan(_xf)])
_seg = np.hypot(np.diff(SX_ALL), np.diff(0.5 * (SP_ALL + SC_ALL)))
ARC = np.concatenate([[0], np.cumsum(_seg)])                           # arc length along the middle (for the last glint)

# ── where and when they cross: (time, x, pink passes in front, lands on a beat, lands on an "oh") ──
CROSS = []
for x0, k in KSEG:
    x1 = min([a for a, _ in KSEG if a > x0] + [XS])
    m = 1
    while x0 + m * math.pi / k < x1 + 1e-9:
        xc = x0 + m * math.pi / k
        tc = t_of_x(xc)
        beats = (tc - T_DROP) / BEAT
        CROSS.append((tc, xc, bool(math.cos(k * xc) < 0), abs(beats - round(beats)) < 1e-3,
                      any(abs(tc - o) < 1e-3 for o in T_OH)))
        m += 1
T_CROSS = np.array([c[0] for c in CROSS])

# the staff the note sits on (five lines, one oval apart)
_hh = R * math.sqrt(1 + SHEAR ** 2)
STAFF = [SHEAR * -R - _hh + k * 2 * _hh for k in range(5)]
BOX = (-2 * R, XS + FW, STAFF[0], YS)                                  # x0, x1, y0, y1 of the whole note

if __name__ == "__main__":
    print("crossings:", len(CROSS), " on beats:", sum(c[3] for c in CROSS), " top x %.3f at t %.3f (T_TOP %.3f)" % (XS, CROSS[-1][0], T_TOP))
    print("the last bar (beat = beats after bar 11's downbeat):")
    for tc, xc, pf, ob, oh in CROSS:
        if tc >= bar(11) - 1e-6:
            print("  t=%.3f  beat %.2f  x=%.3f  %s%s" % (tc, (tc - bar(11)) / BEAT, xc, "on an oh" if oh else "", "  (top)" if abs(xc - XS) < 1e-6 else ""))
    for t in (bar(11), T_OH[1], T_OH[1] + 0.3, T_OH[1] + 0.6, T_OH[2] - 0.05, T_OH[2], T_OH[3], T_TOP, T_TOP + 0.3, T_RADIO):
        dx = (float(x_tip(t + 0.005)) - float(x_tip(t - 0.005))) / 0.01
        print("  t=%.2f x=%.2f  speed %.2f x-units/s" % (t, float(x_tip(t)), dx))
    xs = np.array([a for a, _ in KSEG[1:]])
    print("weave at the joins:", np.round(weave(xs - 1e-9), 6), np.round(weave(xs + 1e-9), 6))
