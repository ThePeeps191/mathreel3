"""Cut the soundtrack: the official audio from S0. The band stops on the last crash and the hit rings out in a hall."""
import subprocess, os
import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt
from timeline import S0, T_RADIO, DUR, RATE, T_START

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 48000
raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{S0:.4f}", "-t", f"{DUR + 0.5:.3f}",
                      "-i", os.path.join(ROOT, "assets", "stereo_hearts_full.wav"),
                      "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
x = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)
n = int(DUR * SR)
x = np.pad(x, ((0, max(0, n - len(x))), (0, 0)))[:n]
t = np.arange(n) / SR
x *= (np.clip(t / 0.12, 0, 1) ** 1.5)[:, None]                  # in at once, without a click

stop = T_RADIO + 0.09                                            # the band stops on the crash, before the next word
dry = x * np.clip((stop - t) / 0.07, 0, 1)[:, None] ** 1.5
rng = np.random.default_rng(5)                                   # a hall: decaying, darkening noise fed by the crash only
m = int(5.4 * SR)
tt = np.arange(m) / SR
ir = np.stack([rng.standard_normal(m) * np.exp(-6.9 * tt / 6.6) for _ in range(2)], axis=1)
ir[: int(0.012 * SR)] = 0
ir = sosfilt(butter(2, 4800, "low", fs=SR, output="sos"), ir, axis=0)
ir[: int(0.35 * SR)] *= np.linspace(0.3, 1, int(0.35 * SR))[:, None]
ir /= np.sqrt((ir ** 2).sum(axis=0, keepdims=True))
a, b = int((T_RADIO - 0.05) * SR), int(stop * SR)
seg = x[a:b] * np.clip((b - np.arange(a, b)) / (0.08 * SR), 0, 1)[:, None]
wet = np.stack([fftconvolve(seg[:, c], ir[:, c]) for c in range(2)], axis=1)
wet *= 1.9 * np.abs(seg).max() / (np.abs(wet).max() + 1e-9)
out = dry.copy()
k = min(len(wet), n - a)
out[a:a + k] += wet[:k]
out *= np.clip((DUR - t) / 0.6, 0, 1)[:, None]
knee = 0.80                                                      # the master is already at 0 dBFS: soft-limit, leave headroom
over = np.abs(out) > knee
out[over] = np.sign(out[over]) * (knee + (1 - knee) * np.tanh((np.abs(out[over]) - knee) / (1 - knee)))
out *= 0.97 / np.abs(out).max()
os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-", "-c:a", "pcm_s16le",
                os.path.join(ROOT, "out", "clip.wav")], input=out.astype(np.float32).tobytes(), check=True)
# the reel plays RATE times faster than the recording: resample, so the pitch rises with it (under a semitone at 5%)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{T_START}", "-i", os.path.join(ROOT, "out", "clip.wav"),
                "-af", f"afade=t=in:d=0.07,asetrate={SR}*{RATE},aresample={SR}", "-c:a", "pcm_s16le",
                os.path.join(ROOT, "out", "clip_out.wav")], check=True)
rms = lambda u, v: 20 * np.log10(np.sqrt((out[int(u * SR):int(v * SR)] ** 2).mean()) + 1e-9)
print("clip.wav %.2f s; tail level (dB) after the crash:" % DUR,
      {d: round(float(rms(T_RADIO + d, T_RADIO + d + 0.25)), 1) for d in (0.0, 0.5, 1.0, 2.0, 3.0, 3.8)})
