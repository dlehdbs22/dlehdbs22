"""
2-D linear acoustic FDTD: a curved phased array focuses ultrasound through a skull layer.

Skull correction by time reversal: a point source at the target is simulated first and
recorded at every element; each element then re-emits its own recording reversed in time,
so all wavefronts meet at the target despite the skull (delays alone miss it by ~5 mm here).

Illustrative geometry only (no patient data).
Usage:  python tfus_focus_fdtd.py OUT.gif
"""
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

# ---------------- grid & medium ----------------
DX = 0.25e-3                      # 0.25 mm  (12 points per wavelength in water at 500 kHz)
LX, LY = 120e-3, 80e-3
NX, NY = int(round(LX / DX)), int(round(LY / DX))
F0 = 500e3
SPONGE = 30                       # absorbing layer thickness [points]

x = (np.arange(NX) + 0.5) * DX
y = (np.arange(NY) + 0.5) * DX
X, Y = np.meshgrid(x, y)          # (NY, NX), y = depth (down)

HEAD_C = np.array([60e-3, 95e-3])
R_OUT, T_SKULL = 70e-3, 6.5e-3
R_IN = R_OUT - T_SKULL
r_head = np.hypot(X - HEAD_C[0], Y - HEAD_C[1])
skull = (r_head <= R_OUT) & (r_head >= R_IN)
brain = r_head < R_IN
diploe = skull & (r_head > R_IN + T_SKULL / 3) & (r_head < R_OUT - T_SKULL / 3)


def smooth_noise(shape, sigma_pts, seed=7):
    rng = np.random.default_rng(seed)
    n = rng.standard_normal(shape)
    ky = np.fft.fftfreq(shape[0])[:, None]
    kx = np.fft.fftfreq(shape[1])[None, :]
    g = np.exp(-2 * (np.pi * sigma_pts) ** 2 * (kx ** 2 + ky ** 2))
    s = np.real(np.fft.ifft2(np.fft.fft2(n) * g))
    return s / s.std()


c = np.full((NY, NX), 1500.0)
rho = np.full((NY, NX), 1000.0)
c[brain], rho[brain] = 1540.0, 1040.0
c[skull], rho[skull] = 2800.0, 1850.0
c[diploe], rho[diploe] = 2300.0, 1700.0
c[skull] *= 1 + 0.05 * smooth_noise((NY, NX), 6)[skull]   # porosity-like heterogeneity

DT = 0.4 * DX / c.max()

# ---------------- array & target ----------------
ARC_C = np.array([60e-3, 68e-3])
ARC_R = 58e-3
N_EL = 64
theta = np.deg2rad(np.linspace(-40, 40, N_EL))
el_xy = np.stack([ARC_C[0] + ARC_R * np.sin(theta), ARC_C[1] - ARC_R * np.cos(theta)], 1)
el_ij = np.round(el_xy[:, ::-1] / DX - 0.5).astype(int)          # (row, col)
TARGET = np.array([72e-3, 55e-3])                                 # steered off-axis
tgt_ij = tuple(np.round(TARGET[::-1] / DX - 0.5).astype(int))


def pulse(t):
    t0, tau = 2.5 / F0, 1.0 / F0
    return np.sin(2 * np.pi * F0 * (t - t0)) * np.exp(-((t - t0) / tau) ** 2)


# ---------------- solver ----------------
def edge_dist(n):
    i = np.arange(n)
    return np.minimum(i, n - 1 - i)


d = np.minimum(edge_dist(NY)[:, None], edge_dist(NX)[None, :]).astype(float)
damp = 1 - 0.10 * np.clip((SPONGE - d) / SPONGE, 0, 1) ** 2
# absorbing backing behind the array (real elements radiate forward only)
dist_arc = np.hypot(X - ARC_C[0], Y - ARC_C[1])
front = dist_arc <= ARC_R + 0.5e-3
damp = np.minimum(damp, 1 - 0.08 * np.clip((dist_arc - ARC_R - 0.5e-3) / 3e-3, 0, 1) ** 2)
K = rho * c ** 2 * DT / DX
bx = DT / (0.5 * (rho[:, 1:] + rho[:, :-1]) * DX)
by = DT / (0.5 * (rho[1:, :] + rho[:-1, :]) * DX)
dmx = 0.5 * (damp[:, 1:] + damp[:, :-1])
dmy = 0.5 * (damp[1:, :] + damp[:-1, :])


class Field:
    def __init__(self):
        self.p = np.zeros((NY, NX))
        self.ux = np.zeros((NY, NX + 1))
        self.uy = np.zeros((NY + 1, NX))

    def step(self):
        p, ux, uy = self.p, self.ux, self.uy
        ux[:, 1:-1] -= bx * (p[:, 1:] - p[:, :-1])
        uy[1:-1, :] -= by * (p[1:, :] - p[:-1, :])
        ux[:, 1:-1] *= dmx
        uy[1:-1, :] *= dmy
        p -= K * (ux[:, 1:] - ux[:, :-1] + uy[1:, :] - uy[:-1, :])
        p *= damp


def envelope(sig):
    n = sig.shape[0]
    h = np.zeros(n)
    h[0] = 1
    if n % 2 == 0:
        h[n // 2] = 1
        h[1:n // 2] = 2
    else:
        h[1:(n + 1) // 2] = 2
    return np.abs(np.fft.ifft(np.fft.fft(sig, axis=0) * h[:, None], axis=0))


# pass 1: point source at the target -> arrival times at the elements
nt1 = int(52e-6 / DT)
f = Field()
rec = np.zeros((nt1, N_EL))
for n in range(nt1):
    f.p[tgt_ij] += pulse(n * DT)
    f.step()
    rec[n] = f.p[el_ij[:, 0], el_ij[:, 1]]
t_arr = envelope(rec).argmax(0) * DT
delays = t_arr.max() - t_arr

# pass 2: every element re-emits its recording reversed in time (full time reversal:
# corrects both the delay and the waveform distortion caused by the skull)
emit = rec[::-1]
n_start = max(0, int(np.argmax(np.abs(emit).max(1) > 0.05 * np.abs(emit).max())) - 40)
nt2 = nt1 + int(16e-6 / DT)
FRAME_EVERY = 28
f = Field()
frames_p, frame_t = [], []
pmax = np.zeros((NY, NX))
for n in range(nt2):
    t = n * DT
    if n < nt1:
        f.p[el_ij[:, 0], el_ij[:, 1]] += emit[n]
    f.step()
    np.maximum(pmax, np.abs(f.p), out=pmax)
    if n >= n_start and (n - n_start) % FRAME_EVERY == 0:
        frames_p.append(f.p.copy())
        frame_t.append(t - n_start * DT)

# ---------------- rendering ----------------
BG = "#0d1117"
cmap_p = LinearSegmentedColormap.from_list(
    "p", [(0, "#a8bbff"), (0.25, "#2E5899"), (0.5, BG), (0.75, "#1f9aa6"), (1, "#e3fdff")])
cmap_m = LinearSegmentedColormap.from_list(
    "m", [(0, BG), (0.3, "#1F3C88"), (0.6, "#2E5899"), (0.85, "#2BB3C0"), (1, "#e3fdff")])

crop = slice(SPONGE, NY - SPONGE), slice(SPONGE, NX - SPONGE)
ext = [x[SPONGE] * 1e3, x[NX - SPONGE - 1] * 1e3, y[NY - SPONGE - 1] * 1e3, y[SPONGE] * 1e3]
P_REF = np.abs(np.array(frames_p))[:, brain].max() * 0.75
iy, ix = np.unravel_index(np.where(brain, pmax, 0).argmax(), pmax.shape)
print(f"target ({TARGET[0] * 1e3:.1f}, {TARGET[1] * 1e3:.1f}) mm, "
      f"peak in brain ({x[ix] * 1e3:.1f}, {y[iy] * 1e3:.1f}) mm")
skull_rgba = np.zeros((NY, NX, 4))
skull_rgba[skull] = (0.79, 0.82, 0.85, 0.20)
skull_rgba[diploe] = (0.79, 0.82, 0.85, 0.12)

fig = plt.figure(figsize=(5.6, 5.6 * (ext[2] - ext[3]) / (ext[1] - ext[0])), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
fig.patch.set_facecolor(BG)


def render(img, cmap, vmin, vmax, label):
    ax.clear()
    ax.set_facecolor(BG)
    ax.imshow(img[crop], cmap=cmap, vmin=vmin, vmax=vmax, extent=ext, interpolation="bilinear")
    ax.imshow(skull_rgba[crop], extent=ext, interpolation="bilinear")
    ax.contour(X[crop] * 1e3, Y[crop] * 1e3, r_head[crop], levels=[R_IN, R_OUT],
               colors="#8b949e", linewidths=0.6)
    hx = ARC_C[0] + (ARC_R + 1.6e-3) * np.sin(theta)
    hy = ARC_C[1] - (ARC_R + 1.6e-3) * np.cos(theta)
    ax.plot(hx * 1e3, hy * 1e3, color="#2E5899", lw=3.2, solid_capstyle="round")
    ax.plot(el_xy[:, 0] * 1e3, el_xy[:, 1] * 1e3, "o", ms=1.5, color="#e6edf3")
    ax.plot(*(TARGET * 1e3), "+", ms=9, mew=0.9, color="white", alpha=0.85)
    ax.text(ext[1] - 2, ext[2] - 2, label, color="#8b949e", fontsize=8,
            family="monospace", ha="right", va="bottom")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.axis("off")
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


wave = [render(np.where(front, np.sign(p) * (np.abs(p) / P_REF) ** 0.65, 0), cmap_p, -1, 1,
               f"t = {t * 1e6:5.1f} µs")
        for p, t in zip(frames_p, frame_t)]
pm = np.where(brain, pmax, 0)
pm = (pm / pm.max()) ** 1.5
focal = render(pm, cmap_m, 0, 1, "peak pressure")

fade = [((1 - a) * wave[-1] + a * focal).astype(np.uint8) for a in np.linspace(0.15, 0.85, 6)]
frames = wave + fade + [focal]
durations = [60] * len(wave) + [70] * len(fade) + [2200]
durations[0] = 400

imgs = [Image.fromarray(fr) for fr in frames]
sample = Image.fromarray(np.concatenate([frames[i] for i in np.linspace(0, len(frames) - 1, 8).astype(int)], 0))
pal = sample.quantize(colors=96, method=Image.Quantize.MEDIANCUT)
# wave frames share one palette; the fade/focal frames get their own (smooth gradients)
q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs[:len(wave)]]
q += [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for im in imgs[len(wave):]]
out = sys.argv[1] if len(sys.argv) > 1 else "tfus_focus.gif"
q[0].save(out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)
print(f"grid {NX}x{NY}, dt {DT * 1e9:.1f} ns, steps {nt1}+{nt2}, frames {len(frames)} -> {out}")
print(f"delay spread {delays.max() * 1e6:.2f} us")
