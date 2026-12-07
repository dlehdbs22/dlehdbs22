"""
Synthetic active-stereo head registration: projected IR dots -> SGBM depth -> ICP -> 6-DoF pose.

A procedural head (no real subject) in front of a wall is lit by a random-dot IR projector and
seen by two IR cameras (95 mm baseline, as in common RGB-D sensors). Depth is recovered with
OpenCV semi-global block matching, back-projected to a point cloud, and a head model is
registered to it with joint ICP (surface points + facial landmarks, as in FaceNAV), starting
from a coarse guess. Surface-only ICP slides on a smooth head; the landmark term pins rotation.
Everything shown is computed; the ground-truth pose is known only because the scene is synthetic.

Usage:  python stereo_icp_registration.py OUT.gif
"""
import sys

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy.spatial import cKDTree

rng = np.random.default_rng(7)

# ---------------- procedural head (same model as depth_head_tracking.py; mm) ----------------
A, B, C = 76.0, 118.0, 96.0


def ga(x, y, x0, y0, sx, sy):
    return np.exp(-((x - x0) / sx) ** 2 - ((y - y0) / sy) ** 2)


def face_offset(x, y):
    ax_ = np.abs(x)
    o = 20 * ga(x, y, 0, -80, 40, 40)
    o += 12 * ga(x, y, 0, -12, 9, 16) + 18 * ga(x, y, 0, -30, 11, 11)
    o += 6 * ga(x, y, 0, -38, 7, 6) + 5 * ga(ax_, y, 13, -38, 6, 6)
    o += -10 * ga(ax_, y, 32, 2, 14, 10) + 4 * ga(ax_, y, 32, 2, 8, 5.5)
    o += 5 * ga(ax_, y, 28, 18, 22, 6)
    o += 6 * ga(ax_, y, 46, -18, 14, 14)
    o += 5 * ga(x, y, 0, -58, 18, 4.5) + 5 * ga(x, y, 0, -70, 16, 5)
    o += -2.5 * ga(x, y, 0, -63.5, 20, 1.8)
    o += 15 * ga(x, y, 0, -95, 16, 10)
    return o


def surface(P0):
    x, y, z = P0.T
    n = P0 / np.array([A * A, B * B, C * C])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    o = face_offset(x, y) / (1 + np.exp(-(z - 25) / 8))
    o += 12 * np.exp(-(y / 24) ** 2 - (z / 15) ** 2) * (np.abs(x) / A) ** 6
    return P0 + o[:, None] * n


u, v = np.meshgrid(np.linspace(-np.pi, np.pi, 1500, endpoint=False), np.linspace(-1.45, 1.55, 760))
HEAD = surface(np.stack([A * np.cos(v) * np.sin(u), B * np.sin(v), C * np.cos(v) * np.cos(u)], -1).reshape(-1, 3))
ph, yn = np.meshgrid(np.linspace(-np.pi, np.pi, 700, endpoint=False), np.linspace(-210, -80, 180))
NECK = np.stack([52 * np.sin(ph), yn, -5 + 58 * np.cos(ph)], -1).reshape(-1, 3)
CLOUD = np.concatenate([HEAD, NECK])
MODEL = CLOUD[CLOUD[:, 2] > -15][::40]                    # front-side head + neck model points for ICP


def front_point(x, y):
    z = C * np.sqrt(np.clip(1 - (x / A) ** 2 - (y / B) ** 2, 0, None))
    return surface(np.stack([x, y, z], -1).reshape(-1, 3))


LM2 = np.array([(-47, 2), (-17, 2), (17, 2), (47, 2), (0, -12), (0, -38), (-14, -40), (14, -40),
                (-22, -64), (22, -64), (0, -98)], float)
LM = front_point(LM2[:, 0], LM2[:, 1])                     # eye corners, nose, mouth corners, chin
LM_W = 0.3                                                 # share of total weight on landmark pairs

# ---------------- sensor: left IR (reference), right IR, dot projector ----------------
W, H, F = 420, 360, 470.0
CROP = 120                                                 # SGBM leaves min+num disparity columns empty
CX, CY = CROP + (W - CROP) / 2, H / 2
BASE, PROJ_X = 95.0, 47.5
RF = np.diag([1.0, -1.0, -1.0])
WALL_Z = 900.0
wx, wy = np.meshgrid(np.linspace(-420, 420, 900), np.linspace(-500, 500, 1080))
WALL = np.stack([wx.ravel(), wy.ravel(), np.full(wx.size, WALL_Z)], 1)

PW = 900
pattern = np.zeros((PW, PW), np.float32)
idx = rng.integers(0, PW, (2, 26000))
pattern[idx[0], idx[1]] = 1.0
pattern = cv2.GaussianBlur(pattern, (0, 0), 0.9)
pattern /= pattern.max()


def rot(yaw, pitch, roll):
    a, b, c = np.deg2rad([yaw, pitch, roll])
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return ry @ rx @ rz


def render_depth(P, f=F, w=W, h=H, cx=None, cy=None):
    cx, cy = (CX if w == W else w / 2) if cx is None else cx, (CY if h == H else h / 2) if cy is None else cy
    uv = np.round(np.stack([f * P[:, 0] / P[:, 2] + cx, f * P[:, 1] / P[:, 2] + cy], 1)).astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h) & (P[:, 2] > 0)
    z = np.full(w * h, np.inf)
    np.minimum.at(z, uv[ok, 1] * w + uv[ok, 0], P[ok, 2])
    return z.reshape(h, w)


def backproject(Z):
    vv, uu = np.mgrid[0:H, 0:W]
    return np.stack([(uu - CX) * Z / F, (vv - CY) * Z / F, Z], -1)


PF, PH = 520.0, PW
def ir_image(Z, cam_x, Zp):
    """IR image of one camera at x=cam_x: projector dots on the surface, shadows, shading, noise."""
    P = backproject(Z) + np.array([cam_x, 0, 0])           # -> left/reference frame
    Pp = P - np.array([PROJ_X, 0, 0])                      # -> projector frame
    up = (PF * Pp[..., 0] / Pp[..., 2] + PH / 2).astype(np.float32)
    vp = (PF * Pp[..., 1] / Pp[..., 2] + PH / 2).astype(np.float32)
    dots = cv2.remap(pattern, np.nan_to_num(up, nan=-1), np.nan_to_num(vp, nan=-1), cv2.INTER_LINEAR)
    iu, iv = np.clip(np.round(up).astype(int), 0, PW - 1), np.clip(np.round(vp).astype(int), 0, PW - 1)
    lit = Pp[..., 2] <= Zp[iv, iu] + 4                       # projector shadow
    gy, gx = np.gradient(np.where(np.isfinite(Z), Z, np.nan))
    nrm = np.stack([gx, gy, -Z / F], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    lam = np.clip(np.nan_to_num(-nrm[..., 2]), 0, 1)
    I = (0.08 + 0.92 * dots * lit) * (0.30 + 0.70 * lam) * (700 / np.nan_to_num(Z, nan=1e9)) ** 2
    I = np.where(np.isfinite(Z), I, 0) + rng.normal(0, 0.008, Z.shape)
    return np.clip(I * 255, 0, 255).astype(np.uint8)


sgbm = cv2.StereoSGBM_create(minDisparity=40, numDisparities=80, blockSize=7, P1=8 * 49, P2=32 * 49,
                             uniquenessRatio=8, speckleWindowSize=60, speckleRange=2,
                             mode=cv2.STEREO_SGBM_MODE_HH)


def kabsch(M, O, w=None):
    w = np.full(len(M), 1.0 / len(M)) if w is None else w / w.sum()
    mc, oc = (w[:, None] * M).sum(0), (w[:, None] * O).sum(0)
    U, _, Vt = np.linalg.svd((M - mc).T @ ((O - oc) * w[:, None]))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, oc - R @ mc


def rot_err(Ra, Rb):
    return np.rad2deg(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


# ---------------- look ----------------
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch

BG, CARD, EDGE, GREY, TXT = "#0d1117", "#161b22", "#30363d", "#8b949e", "#c9d1d9"
TEAL, NAVY = "#2BB3C0", "#1F3C88"
cmap = LinearSegmentedColormap.from_list(
    "d", [(0, "#0b1a4a"), (0.3, "#1F3C88"), (0.55, "#2E5899"), (0.78, "#2BB3C0"), (1, "#e3fdff")])
irmap = LinearSegmentedColormap.from_list("ir", [(0, "#05080d"), (0.5, "#3d6f8f"), (1, "#f2fbff")])
AX_COL = ["#ff6b6b", "#51cf66", "#4dabf7"]
RV = rot(70, 0, 0) @ rot(0, -10, 0)

EPISODES = [((-24, 8, -4), (7, -6, 4), (12, -9, 10)),
            ((30, -6, 5), (-6, 7, -4), (-10, 7, 9)),
            ((4, 14, 2), (6, 5, -5), (8, 10, -9))]
N_ICP, HOLD = 20, 10
CW, CH = 236, 290                                          # crop window around the head (px)

fig = plt.figure(figsize=(9.6, 4.3), dpi=100)
fig.patch.set_facecolor(BG)
PANELS = [(0.012, 0.07, 0.318, 0.72), (0.341, 0.07, 0.318, 0.72), (0.670, 0.07, 0.318, 0.72)]
for (x, y, w, h) in PANELS:
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                  transform=fig.transFigure, fc=CARD, ec=EDGE, lw=0.8, zorder=0))
axs = [fig.add_axes([x + 0.006, y + 0.012, w - 0.012, h - 0.075]) for (x, y, w, h) in PANELS[:2]]
x3, y3, w3, h3 = PANELS[2]
axs.append(fig.add_axes([x3 + 0.006, y3 + 0.14, w3 - 0.012, h3 - 0.2]))
spark = fig.add_axes([x3 + 0.15, y3 + 0.03, w3 - 0.17, 0.08])
readout = fig.text(x3 + 0.014, y3 + 0.025, "", color=TXT, fontsize=7.2, family="monospace", va="bottom")
STEPS = ["IR dot projection", "active-stereo depth", "joint ICP registration"]
for i, ((x, y, w, h), name) in enumerate(zip(PANELS, STEPS)):
    fig.text(x + 0.012, y + h - 0.045, f"{i + 1}", color=BG, fontsize=8, fontweight="bold", ha="center",
             va="center", bbox=dict(boxstyle="circle,pad=0.25", fc=TEAL, ec="none"))
    fig.text(x + 0.03, y + h - 0.045, name, color=TXT, fontsize=8.5, va="center", fontweight="bold")
    if i < 2:
        fig.text(x + w + 0.0055, 0.46, "›", color=TEAL, fontsize=15, ha="center", va="center")
fig.text(0.012, 0.925, "Markerless head registration", color="#e6edf3", fontsize=12.5, fontweight="bold")
fig.text(0.012, 0.865, "synthetic head · 95 mm IR stereo · OpenCV SGBM · trimmed joint ICP (surface + landmarks)",
         color=GREY, fontsize=7.8, family="monospace")
fig.text(0.988, 0.025, "github.com/dlehdbs22", color="#484f58", fontsize=7, ha="right", family="monospace")
frames, durations, report = [], [], []


def project_cam(P):
    return np.stack([F * P[:, 0] / P[:, 2] + CX, F * P[:, 1] / P[:, 2] + CY], 1)


for (ypr, dR, dt) in EPISODES:
    R_true = RF @ rot(*ypr)
    t_true = np.array([0.0, -8.0, 560.0])
    scene = np.concatenate([CLOUD @ R_true.T + t_true, WALL])
    ZL = render_depth(scene)
    ZR = render_depth(scene - np.array([BASE, 0, 0]))
    Zp = render_depth(scene - np.array([PROJ_X, 0, 0]), f=PF, w=PW, h=PW)
    irL, irR = ir_image(ZL, 0.0, Zp), ir_image(ZR, BASE, Zp)

    disp = sgbm.compute(irL, irR).astype(np.float32) / 16.0
    okd = disp > 40.5
    Zs = np.where(okd, F * BASE / np.maximum(disp, 1e-3), np.nan)
    head_px = okd & (Zs < 760)
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(head_px.astype(np.uint8), connectivity=8)
    head_px = lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])      # keep the head, drop SGBM specks

    vv, uu = np.nonzero(head_px[::2, ::2])
    vv, uu = vv * 2, uu * 2
    zz = Zs[vv, uu]
    MEAS = np.stack([(uu - CX) * zz / F, (vv - CY) * zz / F, zz], 1)
    near = np.linalg.norm(MEAS - np.median(MEAS, 0), axis=1) < 190    # drop stray stereo blobs
    MEAS, zz = MEAS[near], zz[near]
    mcol = cmap(np.clip(1 - (zz - (t_true[2] - 120)) / 140, 0, 1))[:, :3]

    # facial landmarks: 2-D detections (pixel noise) lifted to 3-D with the stereo depth
    P_lm = LM @ R_true.T + t_true
    uv_lm = project_cam(P_lm) + rng.normal(0, 0.6, (len(LM), 2))
    iu, iv = np.clip(np.round(uv_lm).astype(int), 0, [W - 1, H - 1]).T
    zl = Zs[iv, iu]
    lvis = np.isfinite(zl) & (np.abs(np.nan_to_num(zl) - P_lm[:, 2]) < 6)
    O_lm = np.stack([(uv_lm[:, 0] - CX) * zl / F, (uv_lm[:, 1] - CY) * zl / F, zl], 1)[lvis]

    # coarse initial guess, then trimmed joint ICP (surface + landmark pairs)
    R_est = R_true @ rot(*dR)
    t_est = t_true + np.array(dt, float)
    states = [(R_est.copy(), t_est.copy())]
    for it in range(N_ICP):
        Mt = MODEL @ R_est.T + t_est
        d, j = cKDTree(Mt).query(MEAS)                     # each observed point -> nearest model point
        keep = d < np.percentile(d, 80)
        n_s, n_l = keep.sum(), lvis.sum()
        w = np.r_[np.full(n_s, (1 - LM_W) / n_s), np.full(n_l, LM_W / max(n_l, 1))]
        R_d, t_d = kabsch(np.r_[Mt[j[keep]], LM[lvis] @ R_est.T + t_est], np.r_[MEAS[keep], O_lm], w)
        R_est, t_est = R_d @ R_est, R_d @ t_est + t_d
        states.append((R_est.copy(), t_est.copy()))
    errs = [rot_err(R, R_true) for R, _ in states]
    report.append((errs[0], errs[-1], np.linalg.norm(states[-1][1] - t_true)))

    # stereo depth image: shaded, head coloured, wall dimmed, holes black
    zn = t_true[2] - 120
    Zsm = cv2.medianBlur(np.nan_to_num(Zs, nan=0).astype(np.float32), 5)
    gy, gx = np.gradient(np.where(okd, Zsm, np.nan))
    nrm = np.stack([gx, gy, -Zsm / F], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    shade = 0.30 + 0.70 * np.clip(np.nan_to_num(nrm @ np.array([0.4, 0.5, -0.77])), 0, 1)
    dimg = cmap(np.clip(1 - (np.nan_to_num(Zs, nan=1e4) - zn) / 140, 0, 1))[..., :3] * shade[..., None]
    dimg[~head_px & okd] = np.array([0.13, 0.16, 0.20])
    dimg[~okd] = np.array([13, 17, 23]) / 255

    # crop window centred on the head
    ys, xs = np.nonzero(head_px)
    cx0 = int(np.clip(np.median(xs) - CW / 2, CROP, W - CW))
    cy0 = int(np.clip(ys.min() + (ys.max() - ys.min()) / 2 - CH / 2 - 10, 0, H - CH))
    win = (slice(cy0, cy0 + CH), slice(cx0, cx0 + CW))
    c0 = np.median(MEAS, 0)
    Q = (MEAS - c0) @ RV.T
    o = np.argsort(-Q[:, 2])
    Lo = (O_lm - c0) @ RV.T
    QB = np.r_[Q[:, :2], ((MODEL @ R_true.T + t_true - c0) @ RV.T)[:, :2]]   # frame = cloud + model
    qx, qy = (QB[:, 0].min() + QB[:, 0].max()) / 2, (QB[:, 1].min() + QB[:, 1].max()) / 2
    half = 0.54 * max(np.ptp(QB[:, 0]), np.ptp(QB[:, 1]) * 1.25)
    STROKE = [pe.Stroke(linewidth=3.6, foreground="#0d1117"), pe.Normal()]

    seq = list(range(N_ICP + 1)) + [N_ICP] * HOLD
    for n, k in enumerate(seq):
        R_k, t_k = states[k]
        Mt = MODEL @ R_k.T + t_k
        d, _ = cKDTree(Mt).query(MEAS)
        rms = np.sqrt(np.mean(np.sort(d)[: int(0.80 * len(d))] ** 2))
        err, done = errs[k], k == N_ICP

        a = axs[0]
        a.clear()
        a.imshow(irL[win], cmap=irmap, vmin=0, vmax=190, interpolation="bilinear")
        a.plot(uv_lm[lvis, 0] - cx0, uv_lm[lvis, 1] - cy0, "o", ms=3.4, color=TEAL, mec="white", mew=0.5)
        a.text(6, CH - 8, f"{lvis.sum()} landmarks", color=TEAL, fontsize=7, family="monospace")
        a.axis("off")

        a = axs[1]
        a.clear()
        a.imshow(dimg[win], interpolation="bilinear")
        o3 = R_k @ LM[5] + t_k                             # pose axes at the nose, current estimate
        o2 = project_cam(o3[None])[0] - [cx0, cy0]
        for i in range(3):
            e2 = project_cam((o3 + R_k[:, i] * 55)[None])[0] - [cx0, cy0]
            a.plot([o2[0], e2[0]], [o2[1], e2[1]], color=AX_COL[i], lw=2.2, solid_capstyle="round",
                   path_effects=STROKE)
        a.text(6, CH - 8, "depth from disparity", color=GREY, fontsize=7, family="monospace")
        a.set_xlim(0, CW)
        a.set_ylim(CH, 0)
        a.axis("off")

        a = axs[2]
        a.clear()
        a.set_facecolor(CARD)
        Qm = (Mt[::3] - c0) @ RV.T
        a.scatter(Qm[:, 0], Qm[:, 1], s=0.5, c="#ffffff", alpha=0.22 if not done else 0.12, linewidths=0)
        a.scatter(Q[o, 0], Q[o, 1], s=1.5, c=mcol[o], linewidths=0)
        Lm = (LM[lvis] @ R_k.T + t_k - c0) @ RV.T
        for (p, q_) in zip(Lm, Lo):
            a.plot([p[0], q_[0]], [p[1], q_[1]], color=TEAL, lw=0.7, alpha=0.7)
        a.plot(Lo[:, 0], Lo[:, 1], "o", ms=3.2, color=TEAL, mec="white", mew=0.4)
        a.plot(Lm[:, 0], Lm[:, 1], "o", ms=4.4, mfc="none", mec="white", mew=0.8)
        oB = (t_k - c0) @ RV.T
        for i in range(3):
            e = (t_k + R_k[:, i] * 95 - c0) @ RV.T
            a.plot([oB[0], e[0]], [oB[1], e[1]], color=AX_COL[i], lw=1.8, solid_capstyle="round",
                   path_effects=STROKE)
        a.set_xlim(qx - half, qx + half)
        a.set_ylim(qy + half / 1.25 * 1.05, qy - half / 1.25 * 1.05)
        a.set_aspect("equal", adjustable="datalim")
        a.axis("off")
        readout.set_text(f"iter {k:02d}\nrms  {rms:4.2f} mm\nerr  {err:4.2f}°")
        if done:
            a.text(0.02, 0.98, "✓ registered", transform=a.transAxes, color=BG, fontsize=7.8, fontweight="bold", va="top",
                   bbox=dict(boxstyle="round,pad=0.3", fc=TEAL, ec="none"))

        spark.clear()
        spark.set_facecolor(CARD)
        spark.plot(range(N_ICP + 1), errs, color="#30363d", lw=1.0)
        spark.plot(range(k + 1), errs[: k + 1], color=TEAL, lw=1.6)
        spark.plot([k], [errs[k]], "o", ms=3, color="white")
        spark.set_ylim(0, max(errs) * 1.1)
        spark.set_xlim(-0.5, N_ICP + 0.5)
        spark.axis("off")
        spark.text(N_ICP, max(errs) * 1.0, "rotation error", color=GREY, fontsize=6, family="monospace",
                   va="top", ha="right")

        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        durations.append(900 if n == 0 else 1100 if n == len(seq) - 1 else 110)

imgs = [Image.fromarray(f) for f in frames]
pal = Image.fromarray(np.concatenate(frames[::5], 0)).quantize(colors=192, method=Image.Quantize.MEDIANCUT)
q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
out = sys.argv[1] if len(sys.argv) > 1 else "stereo_icp.gif"
q[0].save(out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)
for i, (e0, e1, te) in enumerate(report):
    print(f"episode {i}: rotation error {e0:.1f} -> {e1:.2f} deg, translation error {te:.2f} mm")
print(f"{len(frames)} frames -> {out}")
