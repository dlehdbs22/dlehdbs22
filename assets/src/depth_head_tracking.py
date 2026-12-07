"""
Synthetic RGB-D head tracking: depth rendering -> face mesh & landmarks -> 6-DoF head pose.

A procedural head (no real subject) is rendered as the depth image an RGB-D camera would
produce. Facial landmarks are back-projected with the measured (noisy) depth, and the head
pose is recovered by rigid registration (Kabsch / SVD) to the model landmarks.

Usage:  python depth_head_tracking.py OUT.gif
"""
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

rng = np.random.default_rng(3)

# ---------------- procedural head (mm; head frame: x right, y up, z toward viewer) -------
A, B, C = 76.0, 118.0, 96.0


def ga(x, y, x0, y0, sx, sy):
    return np.exp(-((x - x0) / sx) ** 2 - ((y - y0) / sy) ** 2)


def face_offset(x, y):
    ax_ = np.abs(x)
    o = 20 * ga(x, y, 0, -80, 40, 40)                                    # lower face / jaw
    o += 12 * ga(x, y, 0, -12, 9, 16) + 18 * ga(x, y, 0, -30, 11, 11)    # nose bridge, body
    o += 6 * ga(x, y, 0, -38, 7, 6) + 5 * ga(ax_, y, 13, -38, 6, 6)      # tip, alae
    o += -10 * ga(ax_, y, 32, 2, 14, 10) + 4 * ga(ax_, y, 32, 2, 8, 5.5)  # sockets, eyeballs
    o += 5 * ga(ax_, y, 28, 18, 22, 6)                                   # brow ridge
    o += 6 * ga(ax_, y, 46, -18, 14, 14)                                 # cheekbones
    o += 5 * ga(x, y, 0, -58, 18, 4.5) + 5 * ga(x, y, 0, -70, 16, 5)     # lips
    o += -2.5 * ga(x, y, 0, -63.5, 20, 1.8)                              # mouth line
    o += 15 * ga(x, y, 0, -95, 16, 10)                                   # chin
    return o


def surface(P0):
    """Displace ellipsoid points along their normals by the face / ear relief."""
    x, y, z = P0.T
    n = P0 / np.array([A * A, B * B, C * C])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    o = face_offset(x, y) / (1 + np.exp(-(z - 25) / 8))
    o += 12 * np.exp(-(y / 24) ** 2 - (z / 15) ** 2) * (np.abs(x) / A) ** 6   # ears
    return P0 + o[:, None] * n


def front_point(x, y):
    z = C * np.sqrt(np.clip(1 - (x / A) ** 2 - (y / B) ** 2, 0, None))
    return surface(np.stack([x, y, z], -1).reshape(-1, 3))


u, v = np.meshgrid(np.linspace(-np.pi, np.pi, 900, endpoint=False), np.linspace(-1.45, 1.55, 480))
head = surface(np.stack([A * np.cos(v) * np.sin(u), B * np.sin(v), C * np.cos(v) * np.cos(u)], -1).reshape(-1, 3))
ph, yn = np.meshgrid(np.linspace(-np.pi, np.pi, 520, endpoint=False), np.linspace(-210, -80, 140))
neck = np.stack([52 * np.sin(ph), yn, -5 + 58 * np.cos(ph)], -1).reshape(-1, 3)
CLOUD = np.concatenate([head, neck])

# face mesh nodes (grid over the face) and key landmarks
gx_, gy_ = np.meshgrid(np.arange(-60, 61, 8.0), np.arange(-104, 41, 8.0))
inside = (gx_ / 60) ** 2 + ((gy_ + 30) / 75) ** 2 < 1
MESH = front_point(gx_, gy_).reshape(gx_.shape + (3,))
LM2 = np.array([(-47, 2), (-17, 2), (17, 2), (47, 2), (0, -12), (0, -38), (-14, -40), (14, -40),
                (-22, -64), (22, -64), (0, -98)], float)
LM = front_point(LM2[:, 0], LM2[:, 1])
NOSE = 5

# ---------------- camera ----------------
W, H, F = 280, 346, 470.0
CX, CY = W / 2, H / 2
RF = np.diag([1.0, -1.0, -1.0])          # head frame -> camera frame (y down, z forward)


def rot(yaw, pitch, roll):
    a, b, c = np.deg2rad([yaw, pitch, roll])
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return ry @ rx @ rz


def angles(R):
    return np.rad2deg([np.arctan2(R[0, 2], R[2, 2]), np.arcsin(-R[1, 2]), np.arctan2(R[1, 0], R[1, 1])])


def project(P):
    return np.stack([F * P[:, 0] / P[:, 2] + CX, F * P[:, 1] / P[:, 2] + CY], 1)


def render_depth(P):
    uv = np.round(project(P)).astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    z = np.full(W * H, np.inf)
    np.minimum.at(z, uv[ok, 1] * W + uv[ok, 0], P[ok, 2])
    return z.reshape(H, W)


def kabsch(M, O):
    mc, oc = M.mean(0), O.mean(0)
    U, _, Vt = np.linalg.svd((M - mc).T @ (O - oc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, oc - R @ mc


# ---------------- look ----------------
BG = "#0d1117"
cmap = LinearSegmentedColormap.from_list(
    "d", [(0, "#0b1a4a"), (0.3, "#1F3C88"), (0.55, "#2E5899"), (0.78, "#2BB3C0"), (1, "#e3fdff")])
AX_COL = ["#ff6b6b", "#51cf66", "#4dabf7"]
L = np.array([-0.45, -0.55, -1.0])
L /= np.linalg.norm(L)
RV = rot(62, 0, 0) @ rot(0, -12, 0)       # virtual side view for the point cloud

N_FR = 64
fig = plt.figure(figsize=(5.6, 3.46), dpi=100)
fig.patch.set_facecolor(BG)
axA = fig.add_axes([0, 0, 0.5, 1])
axB = fig.add_axes([0.5, 0, 0.5, 1])
fig.add_artist(plt.Line2D([0.5, 0.5], [0.06, 0.94], color="#30363d", lw=0.8))
frames, errs = [], []

for k in range(N_FR):
    s = 2 * np.pi * k / N_FR
    yaw, pitch, roll = 38 * np.sin(s), 11 * np.sin(2 * s + 0.6), 6 * np.sin(s + 1.2)
    R_true = RF @ rot(yaw, pitch, roll)
    t_true = np.array([14 * np.sin(s + 0.7), -12, 560 + 20 * np.sin(s)])
    Z = render_depth(CLOUD @ R_true.T + t_true)
    valid = np.isfinite(Z)

    # shading from depth gradients, sensor-like dropouts at grazing angles
    Zf = np.where(valid, Z, np.nan)
    gy, gx = np.gradient(Zf)
    nrm = np.stack([gx, gy, -Zf / F], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    lam = np.clip(nrm @ L, 0, 1)
    edge = ~np.isfinite(lam)
    graze = np.abs(nrm[..., 2]) < 0.28
    drop = valid & ((graze & (rng.random(Z.shape) < 0.55)) | (rng.random(Z.shape) < 0.002))
    meas = valid & ~drop & ~edge
    Z_noisy = np.where(meas, Z + rng.normal(0, 0.8, Z.shape), np.nan)

    zn, zf = t_true[2] - 120, t_true[2] + 20
    dnorm = np.clip(1 - (np.nan_to_num(Zf, nan=zf) - zn) / (zf - zn), 0, 1)
    rgb = cmap(dnorm)[..., :3] * (0.22 + 0.78 * np.nan_to_num(lam))[..., None]
    rgb[~meas] = np.array([13, 17, 23]) / 255

    # landmarks: project, check visibility, back-project with measured depth, register
    P_lm = LM @ R_true.T + t_true
    uv_lm = project(P_lm) + rng.normal(0, 0.6, (len(LM), 2))
    iu, iv = np.round(uv_lm).astype(int).T
    inb = (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
    zl = np.full(len(LM), np.nan)
    zl[inb] = Z_noisy[iv[inb], iu[inb]]
    vis = inb & np.isfinite(zl) & (np.abs(zl - P_lm[:, 2]) < 4)
    O = np.stack([(uv_lm[:, 0] - CX) * zl / F, (uv_lm[:, 1] - CY) * zl / F, zl], 1)
    R_est, t_est = kabsch(LM[vis], O[vis])
    rms = np.sqrt(np.mean(np.sum((LM[vis] @ R_est.T + t_est - O[vis]) ** 2, 1)))
    err = np.rad2deg(np.arccos(np.clip((np.trace(R_est.T @ R_true) - 1) / 2, -1, 1)))
    errs.append(err)
    ypr = angles(RF @ R_est)

    # face mesh visibility
    Pm = MESH.reshape(-1, 3) @ R_true.T + t_true
    uvm = project(Pm)
    mu, mv = np.clip(np.round(uvm).astype(int).T, 0, [[W - 1], [H - 1]])
    vis_m = (inside.ravel() & valid[mv, mu] & (Pm[:, 2] <= Z[mv, mu] + 3)).reshape(inside.shape)
    uvm = uvm.reshape(inside.shape + (2,))
    segs = [[uvm[i, j], uvm[i, j + 1]] for i in range(inside.shape[0]) for j in range(inside.shape[1] - 1)
            if vis_m[i, j] and vis_m[i, j + 1]]
    segs += [[uvm[i, j], uvm[i + 1, j]] for i in range(inside.shape[0] - 1) for j in range(inside.shape[1])
             if vis_m[i, j] and vis_m[i + 1, j]]

    # ---- panel A: depth image + face mesh + landmarks + pose axes ----
    axA.clear()
    axA.imshow(rgb, extent=[0, W, H, 0], interpolation="bilinear")
    axA.add_collection(LineCollection(segs, colors="white", linewidths=0.4, alpha=0.32))
    pts = uvm[vis_m]
    axA.plot(pts[:, 0], pts[:, 1], "o", ms=0.9, color="white", alpha=0.55)
    axA.plot(uv_lm[vis, 0], uv_lm[vis, 1], "o", ms=2.6, color="#2BB3C0", mec="white", mew=0.4)
    x0, y0 = pts.min(0) - 8
    x1, y1 = pts.max(0) + 8
    br = 12
    for (cx_, cy_, dx_, dy_) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        axA.plot([cx_, cx_ + dx_ * br], [cy_, cy_], color="#2BB3C0", lw=1.2)
        axA.plot([cx_, cx_], [cy_, cy_ + dy_ * br], color="#2BB3C0", lw=1.2)
    axA.text(x0, y0 - 4, "face", color="#2BB3C0", fontsize=7, family="monospace", va="bottom")
    o3 = R_est @ LM[NOSE] + t_est
    o2 = project(o3[None])[0]
    for i in range(3):
        e2 = project((o3 + R_est[:, i] * 45)[None])[0]
        axA.plot([o2[0], e2[0]], [o2[1], e2[1]], color=AX_COL[i], lw=1.6, solid_capstyle="round")
    axA.text(8, 14, "depth · face mesh", color="#8b949e", fontsize=7.5, family="monospace")
    axA.set_xlim(0, W)
    axA.set_ylim(H, 0)
    axA.axis("off")

    # ---- panel B: back-projected point cloud from a side view + registered landmarks ----
    axB.clear()
    axB.set_facecolor(BG)
    vv, uu = np.nonzero(meas[::2, ::2])
    vv, uu = vv * 2, uu * 2
    zz = Z_noisy[vv, uu]
    P = np.stack([(uu - CX) * zz / F, (vv - CY) * zz / F, zz], 1)
    Q = (P - np.array([0, 0, t_true[2]])) @ RV.T
    order = np.argsort(-Q[:, 2])
    axB.scatter(Q[order, 0], Q[order, 1], s=0.9, c=rgb[vv, uu][order], linewidths=0)
    Lr = (LM @ R_est.T + t_est - np.array([0, 0, t_true[2]])) @ RV.T
    axB.plot(Lr[:, 0], Lr[:, 1], "o", ms=2.4, mfc="none", mec="white", mew=0.6)
    oB = (t_est - np.array([0, 0, t_true[2]])) @ RV.T
    for i in range(3):
        e = (t_est + R_est[:, i] * 110 - np.array([0, 0, t_true[2]])) @ RV.T
        axB.plot([oB[0], e[0]], [oB[1], e[1]], color=AX_COL[i], lw=1.6, solid_capstyle="round")
    axB.set_xlim(-136, 136)
    axB.set_ylim(190, -146)
    axB.set_aspect("equal")
    axB.axis("off")
    axB.text(-128, -137, "point cloud · 6-DoF pose", color="#8b949e", fontsize=7.5,
             family="monospace", va="top")
    axB.text(-128, 182, f"yaw   {ypr[0]:+6.1f}°\npitch {ypr[1]:+6.1f}°\nroll  {ypr[2]:+6.1f}°\n"
             f"err   {err:5.2f}°", color="#c9d1d9", fontsize=7, family="monospace", va="bottom")

    fig.canvas.draw()
    frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

imgs = [Image.fromarray(f) for f in frames]
sample = Image.fromarray(np.concatenate(frames[::8], 0))
pal = sample.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
out = sys.argv[1] if len(sys.argv) > 1 else "depth_tracking.gif"
q[0].save(out, save_all=True, append_images=q[1:], duration=70, loop=0, optimize=True)
print(f"{len(frames)} frames -> {out}; pose error mean {np.mean(errs):.2f} deg, max {np.max(errs):.2f} deg")
