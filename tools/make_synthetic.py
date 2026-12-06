"""SOFTWARE TEST ONLY: renders a fake room, video and Sensor-Logger-style CSVs.
Never report these numbers as experimental results.   python tools/make_synthetic.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vimap import data, motion  # noqa: E402

W, H, FPS, FX = 960, 540, 15, 720.0
ROOM, HEIGHT, CAMH, PPM, SIZE = (5.0, 4.0), 2.6, 1.4, 300, 0.18
rng = np.random.default_rng(3)
# id: x, y, facing_deg (direction the printed face looks)
MARKERS = {0: (1.2, 0, 90), 1: (3.5, 0, 90), 2: (5, 1.0, 180), 3: (5, 2.9, 180),
           4: (3.8, 4, 270), 5: (1.4, 4, 270), 6: (0, 3.0, 0), 7: (0, 1.1, 0)}
# wall: origin (top-left seen from inside), right direction, width
WALLS = [((0, 0), (1, 0), 5), ((5, 0), (0, 1), 4), ((5, 4), (-1, 0), 5), ((0, 4), (0, -1), 4)]


def texture(w, h):
    t = cv2.resize(rng.integers(60, 230, (int(h * 12), int(w * 12)), np.uint8), (int(w * PPM), int(h * PPM)),
                   interpolation=cv2.INTER_NEAREST)
    return t


def build():
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    tex = []
    for (o, r, w) in WALLS:
        t = texture(w, HEIGHT)
        for i, (x, y, _) in MARKERS.items():
            rel = np.array([x - o[0], y - o[1]])
            s = float(rel @ r)
            if abs(rel @ np.array([-r[1], r[0]])) < 1e-6 and 0 <= s <= w:
                n, q = int(SIZE * PPM), int(SIZE * PPM * 0.25)
                card = np.full((n + 2 * q, n + 2 * q), 255, np.uint8)
                card[q:-q, q:-q] = cv2.aruco.generateImageMarker(d, i, n)
                col, row = int((w - s) * PPM) - card.shape[1] // 2, int((HEIGHT - 1.4) * PPM) - card.shape[0] // 2
                t[row:row + card.shape[0], col:col + card.shape[1]] = card
        tex.append(t)
    return tex, texture(*ROOM)


def render(pos, R_wc, tex, floor):
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(u - (W - 1) / 2) / FX, (v - (H - 1) / 2) / FX, np.ones_like(u, float)], -1) @ R_wc.T
    best = np.full((H, W), np.inf)
    img = np.full((H, W), 200, np.uint8)
    C = np.array([pos[0], pos[1], CAMH])
    for (o, r, w), t in zip(WALLS, tex):
        r3 = np.array([r[0], r[1], 0.0])
        n = np.array([-r[1], r[0], 0.0])  # inward normal
        den = rays @ n
        lam = np.where(den < -1e-9, ((np.array([o[0], o[1], 0]) - C) @ n) / np.where(den < -1e-9, den, -1), np.inf)
        P = C + rays * np.where(np.isfinite(lam), lam, 0)[..., None]
        s = (P - [o[0], o[1], 0]) @ r3
        z = P[..., 2]
        m = np.isfinite(lam) & (lam > 0) & (lam < best) & (s >= 0) & (s < w) & (z >= 0) & (z < HEIGHT)
        # seen from inside, s increases to the viewer's left, so texture columns are w - s
        img[m] = t[((HEIGHT - z[m]) * PPM).astype(int).clip(0, t.shape[0] - 1), ((w - s[m]) * PPM).astype(int).clip(0, t.shape[1] - 1)]
        best[m] = lam[m]
    den = rays[..., 2]
    lam = np.where(den < -1e-9, -CAMH / np.where(den < -1e-9, den, -1), np.inf)
    P = C + rays * np.where(np.isfinite(lam), lam, 0)[..., None]
    m = np.isfinite(lam) & (lam < best) & (P[..., 0] >= 0) & (P[..., 0] < 5) & (P[..., 1] >= 0) & (P[..., 1] < 4)
    img[m] = floor[(P[..., 1][m] * PPM).astype(int), (P[..., 0][m] * PPM).astype(int)]
    return cv2.GaussianBlur(img, (3, 3), 0.7)


def trajectory(laps):
    """Piecewise script at 100 Hz: x, y, yaw, pitch_wiggle, walking flag."""
    dt = 0.01
    x, y, yaw = 1.0, 1.0, 0.0
    S, wps = [], []

    def hold(sec):
        for _ in range(int(sec / dt)):
            S.append((x, y, yaw, 0, 0, False))

    def wiggle():
        t = np.arange(0, 2.4, dt)
        env = np.sin(np.pi * t / 2.4)
        for a, e in zip(t, env):
            S.append((x, y, yaw + 0.22 * e * np.sin(2 * np.pi * (1.5 * a + 0.35 * a * a)), 0.08 * e * np.sin(2 * np.pi * 2.3 * a), 0, False))

    def turn(angle, sec=2.0):
        nonlocal yaw
        y0, n = yaw, int(sec / dt)
        for k in range(1, n + 1):
            yaw = y0 + angle * (1 - np.cos(np.pi * k / n)) / 2
            S.append((x, y, yaw, 0, 0, False))

    def walk(dist, speed=0.55 * 1.5):
        nonlocal x, y
        steps = round(dist / 0.55)
        dist *= 1.08  # true stride is 8% longer than config.yaml says
        n = int(steps / 1.5 / dt)
        x0, y0 = x, y
        for k in range(1, n + 1):
            x, y = x0 + dist * k / n * np.cos(yaw), y0 + dist * k / n * np.sin(yaw)
            S.append((x, y, yaw, 0, 2.2 * np.sin(2 * np.pi * 1.5 * k * dt - np.pi / 2 + 0.3), True))

    def mark(name):
        wps.append((name, x, y, (len(S) - 75) * dt))

    hold(2); wiggle(); hold(2); mark("A")
    names = ["B", "C", "D", "A"]
    for _ in range(laps):
        for side, dist in enumerate([2.75, 1.65, 2.75, 1.65]):
            walk(dist); hold(1.8); mark(names[side]); turn(np.pi / 2)
    wiggle(); hold(2)
    return np.array(S, float), wps


def main(out="data_synthetic"):
    out = Path(out)
    out.mkdir(exist_ok=True)
    (out / "camera.json").write_text(json.dumps({"K": [[FX, 0, (W - 1) / 2], [0, FX, (H - 1) / 2], [0, 0, 1]],
                                                 "dist": [0] * 5, "size": [W, H], "rms_px": 0}))
    pd.DataFrame([(i, *v) for i, v in MARKERS.items()], columns=["id", "x", "y", "facing_deg"]).to_csv(out / "markers.csv", index=False)
    tex, floor = build()
    C = motion.ORIENT["landscape_top_left"]
    video_start = 1.37  # IMU starts this much before the video: the sync must recover it
    for name, laps in [("synthetic_run1", 2), ("synthetic_run2", 1)]:
        S, wps = trajectory(laps)
        n = len(S)
        t = np.arange(n) * 0.01
        pose = []
        for x, y, yaw, pitch, _, _ in S:
            fwd = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
            right = np.array([np.sin(yaw), -np.cos(yaw), 0])
            pose.append(np.column_stack([right, np.cross(fwd, right), fwd]))  # camera -> world
        pose = np.array(pose)
        R_wd = pose @ C  # device -> world
        gyro = np.zeros((n, 3))
        for k in range(n - 1):
            gyro[k] = cv2.Rodrigues(R_wd[k].T @ R_wd[k + 1])[0].ravel() / 0.01
        gyro += [0.004, -0.003, 0.006] + rng.normal(0, 0.004, (n, 3))
        acc_w = np.column_stack([np.zeros(n), np.zeros(n), 9.81 + S[:, 4]])
        acc = np.einsum("nij,ni->nj", R_wd, acc_w) + rng.normal(0, 0.06, (n, 3))
        tmp = out / "_raw" / name
        tmp.mkdir(parents=True, exist_ok=True)
        ns = (1_700_000_000_000_000_000 + (t * 1e9).astype(np.int64))
        for fname, arr in [("Gyroscope.csv", gyro), ("TotalAcceleration.csv", acc)]:
            pd.DataFrame({"time": ns, "seconds_elapsed": t, "z": arr[:, 2], "y": arr[:, 1], "x": arr[:, 0]}).to_csv(tmp / fname, index=False)
        vpath = tmp / "video.mp4"
        wr = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for tv in np.arange(0, t[-1] - video_start, 1 / FPS):
            k = int(round((tv + video_start) * 100))
            wr.write(cv2.cvtColor(render(S[k, :2], pose[k], tex, floor), cv2.COLOR_GRAY2BGR))
        wr.release()
        run = data.import_run(tmp, vpath, name, out / "runs")
        pd.DataFrame([(a, round(x, 3), round(y, 3), round(tt - video_start, 2)) for a, x, y, tt in wps],
                     columns=["name", "x", "y", "t"]).to_csv(run / "waypoints.csv", index=False)
        print("made", run)


if __name__ == "__main__":
    main()
