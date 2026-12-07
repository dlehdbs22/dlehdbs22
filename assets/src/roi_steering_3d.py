"""
3-D ROI coverage by electronic focus steering of a hemispherical-cap phased array.

1) an irregular 3-D ROI is selected inside the brain,
2) focal spots are planned on a hexagonal lattice inside it,
3) the focus is steered spot by spot and the accumulated dose fills the ROI.

Coverage = fraction of ROI voxels whose accumulated (normalised) dose reaches 0.5.
Focal spot: anisotropic Gaussian (FWHM ~3 mm lateral, ~8 mm axial, about 500 kHz).
Illustrative geometry only (no patient data).
Usage:  python roi_steering_3d.py OUT.gif
"""
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

rng = np.random.default_rng(5)

# ---------------- ROI (metaballs) on a voxel grid ----------------
BALLS = np.array([[16, 10, -6, 9.0], [25, 15, 1, 6.5], [10, 3, -12, 6.0], [21, 3, -2, 6.0]])


def roi_field(P):
    return sum(np.exp(-np.sum((P - b[:3]) ** 2, -1) / b[3] ** 2) for b in BALLS)


VX = 0.7
ax_ = np.arange(-6, 40, VX)
ay_ = np.arange(-12, 32, VX)
az_ = np.arange(-26, 16, VX)
GX, GY, GZ = np.meshgrid(ax_, ay_, az_, indexing="ij")
G = np.stack([GX, GY, GZ], -1)
FIELD = roi_field(G)
ROI = FIELD >= 0.5
shell = ROI & ~(np.roll(ROI, 1, 0) & np.roll(ROI, -1, 0) & np.roll(ROI, 1, 1) & np.roll(ROI, -1, 1)
                & np.roll(ROI, 1, 2) & np.roll(ROI, -1, 2))
SHELL = G[shell]
SHELL = SHELL[rng.random(len(SHELL)) < 0.45]
C_ROI = G[ROI].mean(0)
GJ = G + rng.uniform(-VX / 2, VX / 2, G.shape)      # display jitter (hides the voxel lattice)

# ---------------- spot plan: hex lattice inside the ROI, deep layers first ----------------
LAT, AXL = 2.6, 6.0
SIG_LAT, SIG_AX = 1.3, 3.4
cands = []
for kz, z in enumerate(np.arange(-30, 20, AXL)):
    for j, y in enumerate(np.arange(-15, 35, LAT * np.sqrt(3) / 2)):
        xs = np.arange(-10, 45, LAT) + (LAT / 2 if (j + kz) % 2 else 0)
        row = [(x, y, z) for x in xs]
        cands.append(row if j % 2 == 0 else row[::-1])
cands = np.array([p for row in cands for p in row])
SPOTS = cands[roi_field(cands) >= 0.66]
N_SP = len(SPOTS)


def psf(c):
    d = G - c
    return np.exp(-(d[..., 0] ** 2 + d[..., 1] ** 2) / (2 * SIG_LAT ** 2) - d[..., 2] ** 2 / (2 * SIG_AX ** 2))


# ---------------- head & array ----------------
def ellipsoid_pts(a, b, c, n, zmin):
    p = rng.normal(size=(n * 3, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    p *= [a, b, c]
    return p[p[:, 2] > zmin][:n]


SKULL = ellipsoid_pts(72, 92, 78, 2600, -40)
BRAIN = ellipsoid_pts(64, 84, 70, 900, -30)
N_EL, R_ARR, TH_MAX = 256, 100.0, np.deg2rad(55)
i = np.arange(N_EL)
cth = 1 - (1 - np.cos(TH_MAX)) * (i + 0.5) / N_EL
phi = i * np.pi * (3 - np.sqrt(5))
sth = np.sqrt(1 - cth ** 2)
ELEM = R_ARR * np.stack([sth * np.cos(phi), sth * np.sin(phi), cth], 1)
BEAM_EL = ELEM[::13]


# ---------------- view ----------------
def basis(az, el):
    a, e = np.deg2rad([az, el])
    fwd = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    return right, np.cross(right, fwd), fwd


def proj(P, bs, c=np.zeros(3)):
    r, u, f = bs
    Q = np.asarray(P) - c
    return Q @ r, Q @ u, Q @ f


BG = "#0d1117"
cmap = LinearSegmentedColormap.from_list("dose", [(0, "#1F3C88"), (0.45, "#2E5899"), (0.75, "#2BB3C0"), (1, "#e3fdff")])
TEAL = "#2BB3C0"

# ---------------- timeline ----------------
N_SEL, N_PLAN, N_HOLD = 10, 8, 14
TOTAL = N_SEL + N_PLAN + N_SP + N_HOLD
fig = plt.figure(figsize=(5.6, 3.46), dpi=100)
fig.patch.set_facecolor(BG)
axL = fig.add_axes([0, 0, 0.5, 1])
axR = fig.add_axes([0.5, 0, 0.5, 1])
fig.add_artist(plt.Line2D([0.5, 0.5], [0.06, 0.94], color="#30363d", lw=0.8))

dose = np.zeros(G.shape[:3])
frames, durations = [], []
roi_n = ROI.sum()
lo, hi = G[ROI].min(0) - 1, G[ROI].max(0) + 1
BOX = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]

for k in range(TOTAL):
    az = 28 + 55 * k / TOTAL
    bs = basis(az, 22)
    n_done = int(np.clip(k - N_SEL - N_PLAN + 1, 0, N_SP))
    focus = None
    flash = None
    if N_SEL + N_PLAN <= k < N_SEL + N_PLAN + N_SP:
        focus = SPOTS[n_done - 1]
        flash = psf(focus)
        dose += flash
    if k < N_SEL:
        phase, sel_a = "1 · select 3-D ROI", (k + 1) / N_SEL
    elif k < N_SEL + N_PLAN:
        phase, sel_a = "2 · plan focal spots", 1.0
    elif focus is not None:
        phase, sel_a = "3 · steer & fill", 1.0
    else:
        phase, sel_a = "coverage map", 1.0
    n_plan = N_SP if k >= N_SEL + N_PLAN else int(N_SP * max(0, k - N_SEL + 1) / N_PLAN)
    cov = np.count_nonzero(dose[ROI] >= 0.5) / roi_n
    spill = np.count_nonzero((dose >= 0.5) & ~ROI) / roi_n

    # ---- left: overview (skull, array, beams, ROI) ----
    axL.clear()
    axL.set_facecolor(BG)
    x, y, d = proj(SKULL, bs)
    axL.scatter(x, y, s=0.9, c="#8b949e", alpha=0.38, linewidths=0)
    x, y, d = proj(BRAIN, bs)
    axL.scatter(x, y, s=0.5, c="#2E5899", alpha=0.18, linewidths=0)
    x, y, d = proj(ELEM, bs)
    axL.scatter(x, y, s=4, c=np.where(d < 0, "#e6edf3", "#6e7681"), linewidths=0, zorder=3)
    if focus is not None:
        fx, fy, _ = proj(focus, bs)
        for e in BEAM_EL:
            ex, ey, _ = proj(e, bs)
            axL.plot([ex, fx], [ey, fy], color=TEAL, lw=0.5, alpha=0.22)
    x, y, d = proj(SHELL, bs)
    axL.scatter(x, y, s=0.5, c=TEAL, alpha=0.6 * sel_a, linewidths=0, zorder=4)
    filled = dose >= 0.5
    if filled.any():
        x, y, d = proj(GJ[filled][::3], bs)
        axL.scatter(x, y, s=0.8, c="#e3fdff", alpha=0.7, linewidths=0, zorder=5)
    if focus is not None:
        axL.plot(fx, fy, "o", ms=3, color="white", zorder=6)
    axL.set_xlim(-128, 128)
    axL.set_ylim(-118, 198)
    axL.set_aspect("equal")
    axL.axis("off")
    axL.text(-120, 190, "hemispherical array → 3-D ROI", color="#8b949e", fontsize=7.5,
             family="monospace", va="top")

    # ---- right: zoom on the ROI ----
    axR.clear()
    axR.set_facecolor(BG)
    x, y, d = proj(SHELL, bs, C_ROI)
    axR.scatter(x, y, s=1.2, c="white", alpha=0.18 + 0.12 * sel_a, linewidths=0)
    if k < N_SEL + N_PLAN + 2:
        bx, by, _ = proj(BOX, bs, C_ROI)
        for a, b in EDGES:
            axR.plot([bx[a], bx[b]], [by[a], by[b]], color=TEAL, lw=0.8, alpha=0.7 * sel_a, ls=(0, (3, 2)))
    if n_plan:
        x, y, d = proj(SPOTS[n_done:n_plan], bs, C_ROI)
        axR.scatter(x, y, s=2.2, c="#8b949e", alpha=0.8, linewidths=0)
    show = dose >= 0.2
    if show.any():
        x, y, d = proj(GJ[show], bs, C_ROI)
        val = np.clip(dose[show] / 1.3, 0, 1)
        o = np.argsort(-d)
        axR.scatter(x[o], y[o], s=2.6, c=cmap(val[o]), alpha=0.5, linewidths=0)
    if flash is not None:
        hot = flash >= 0.5
        x, y, d = proj(GJ[hot], bs, C_ROI)
        axR.scatter(x, y, s=3.5, c="white", alpha=0.65, linewidths=0)
    axR.set_xlim(-20, 20)
    axR.set_ylim(-24.7, 24.7)
    axR.set_aspect("equal")
    axR.axis("off")
    axR.text(-18.8, 23.3, phase, color="#c9d1d9", fontsize=7.5, family="monospace", va="top")
    stats = f"spots    {n_done:3d} / {N_SP}\ncoverage {100 * cov:5.1f} %"
    if k >= N_SEL + N_PLAN + N_SP:
        stats += f"\nspill    {100 * spill:5.1f} %"
    axR.text(-18.8, -23.3, stats, color="#c9d1d9", fontsize=7, family="monospace", va="bottom")

    fig.canvas.draw()
    frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    durations.append(130 if k < N_SEL + N_PLAN else 85)

durations[-1] = 2200
imgs = [Image.fromarray(f) for f in frames]
sample = Image.fromarray(np.concatenate(frames[::10], 0))
pal = sample.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
out = sys.argv[1] if len(sys.argv) > 1 else "roi_steering.gif"
q[0].save(out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)
print(f"ROI {roi_n * VX ** 3:.0f} mm^3, {N_SP} spots, coverage {100 * cov:.1f} %, spill {100 * spill:.1f} %, "
      f"{len(frames)} frames -> {out}")
