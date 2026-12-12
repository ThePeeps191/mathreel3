"""The two graphs, and where their pen tips are at each moment.

  x <= 0 (the bridge):       pink  y = 0.4x + sqrt(22^2 - (x+22)^2)      far apart: the two halves of one oval
                             cyan  y = 0.4x - sqrt(22^2 - (x+22)^2)
  0 < x <= 28pi/3 (chorus):  pink  y = 6x - (7.5/k) sin kx                together: they climb, crossing on every
                             cyan  y = 6x + (7.5/k) sin kx                beat, then twice, then four times a beat
                             (k = 1.5, 3, 6: it doubles with each bar)
  x > 28pi/3 (the end):      both  y = 56pi - (x - 28pi/3)^2 / 15         one curve

They meet at the origin on the chorus drop. Seen whole, with square axes, the picture is an eighth note."""
import math
import numpy as np
from scipy.interpolate import PchipInterpolator

from timeline import *

R = 22.0                          # the oval: a circle of radius 22, sheared
SHEAR = 0.4
STEP = 2 * math.pi / 3            # x per beat while they climb
KSEG = [(0.0, 1.5), (4 * STEP, 3.0), (8 * STEP, 6.0)]     # (from x, k): the weave doubles at bars 9 and 10
XS = 14 * STEP                    # top of the stem (14 beats after the drop)
YS = 6 * XS
FW = 30.0                         # the flag: how far right it goes (it falls FW^2 / 15 = 60)
FEASE = 1.15
T_V = -0.35                       # the tips leave the left end of the oval just before the reel starts

# after the kick they hurry toward each other, then slow as the gap closes
_BACK = PchipInterpolator([T_KICK, bar(5), bar(6), bar(7), T_DROP], [-R, -10.6, -5.4, -1.9, 0.0])


def x_tip(t):
    t = np.asarray(t, float)
    a = np.clip(-2 * R + R * (t - T_V) / (T_KICK - T_V), -2 * R, -R)
    a = np.where(t <= T_KICK, a, _BACK(np.clip(t, T_KICK, T_DROP)))
    b = STEP * (t - T_DROP) / BEAT
    s = np.clip((t - T_TOP) / (T_RADIO - T_TOP), 0, 1)
    c = XS + FW * s ** FEASE
    return np.where(t < T_DROP, a, np.where(t < T_TOP, b, c))


def half_gap(x):
    return np.sqrt(np.clip(R * R - (np.asarray(x, float) + R) ** 2, 0, None))


def k_of(x):
    x = np.asarray(x, float)
    return np.where(x < KSEG[1][0], KSEG[0][1], np.where(x < KSEG[2][0], KSEG[1][1], KSEG[2][1]))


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

# ── where and when they cross: (time, x, pink passes in front, lands on a beat) ──
CROSS = []
for x0, k in KSEG:
    x1 = min([a for a, _ in KSEG if a > x0] + [XS])
    m = 1
    while x0 + m * math.pi / k < x1 + 1e-9:
        xc = x0 + m * math.pi / k
        beats = xc / STEP
        CROSS.append((T_DROP + beats * BEAT, xc, bool(math.cos(k * xc) < 0), abs(beats - round(beats)) < 1e-6))
        m += 1
T_CROSS = np.array([c[0] for c in CROSS])

# the staff the note sits on (five lines, one oval apart)
_hh = R * math.sqrt(1 + SHEAR ** 2)
STAFF = [SHEAR * -R - _hh + k * 2 * _hh for k in range(5)]
BOX = (-2 * R, XS + FW, STAFF[0], YS)                                  # x0, x1, y0, y1 of the whole note

if __name__ == "__main__":
    for t in (0, 3.17, 8.5, 11.17, 13.83, 16.5, 19.17, 21.5):
        x = float(x_tip(t))
        print(f"t={t:6.2f} x={x:7.2f} gap={100 * float(half_gap(x)) / R:3.0f}%")
    print("crossings:", len(CROSS), "last at t=%.3f x=%.3f (top %.3f, T_TOP %.3f)" % (CROSS[-1][0], CROSS[-1][1], XS, T_TOP))
    print("on beats:", sum(c[3] for c in CROSS), " stem top", round(XS, 2), round(YS, 2), " flag tip", round(XS + FW, 2), float(center(XS + FW)))
    xs = np.array([KSEG[1][0], KSEG[2][0], XS])
    print("weave at the joins:", np.round(weave(xs - 1e-9), 6), np.round(weave(xs + 1e-9), 6))
