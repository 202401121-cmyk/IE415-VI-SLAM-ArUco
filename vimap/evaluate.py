"""Metrics and plots. Ground truth: waypoints.csv (name,x,y,t) and data/markers.csv."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data
from .estimator import rot, wrap

COLORS = {"baseline": "#9e9e9e", "slam": "#1f6fd0", "anchored": "#d2701f"}


def fit_se2(src, dst):
    """Rotation angle and translation (no scale) that best map src points onto dst."""
    cs, cd = src.mean(0), dst.mean(0)
    s, d = src - cs, dst - cd
    th = np.arctan2(np.sum(s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]), np.sum(s * d))
    return th, cd - rot(th) @ cs


def fit_sim2(src, dst):
    """Like fit_se2 but also one scale factor (best case for the step-length based baseline)."""
    th, _ = fit_se2(src, dst)
    cs, cd = src.mean(0), dst.mean(0)
    a = (src - cs) @ rot(th).T
    k = float(np.sum(a * (dst - cd)) / max(np.sum(a * a), 1e-9))
    return k, th, cd - k * rot(th) @ cs


def draw_markers(ax, markers, color):
    """Square at each marker with an arrow showing which way its printed face looks."""
    for i, m in markers.items():
        ax.plot(*m[:2], "s", color=color, ms=10, zorder=4)
        ax.annotate("", xy=m[:2] + 0.38 * np.array([np.cos(m[2]), np.sin(m[2])]), xytext=m[:2],
                    arrowprops=dict(arrowstyle="-|>", color=color), zorder=3)
        ax.annotate(str(i), m[:2], xytext=(6, 6), textcoords="offset points")


def still_times(p, offset, min_s=1.2):
    """Mid-times (video clock) of stationary periods - candidate waypoint times."""
    s = np.concatenate([[False], p["still"], [False]]).astype(int)
    a, b = np.where(np.diff(s) == 1)[0], np.where(np.diff(s) == -1)[0] - 1
    return [round(float((p["t"][i] + p["t"][j]) / 2 - offset), 2) for i, j in zip(a, b) if p["t"][j] - p["t"][i] >= min_s]


def marker_spread(odo, X, M_ids):
    """How far apart the same marker lands when re-projected from different poses (no ground truth needed)."""
    pts = {}
    for k, obs in enumerate(odo["obs"]):
        for o in obs:
            pts.setdefault(o["id"], []).append(X[k, :2] + rot(X[k, 2]) @ o["z"][:2])
    v = [np.sqrt(np.mean(np.sum((np.array(q) - np.mean(q, 0)) ** 2, 1))) for q in pts.values() if len(q) > 3]
    return float(np.mean(v)) if v else np.nan


def evaluate(run, data_dir, odo, results):
    run = Path(run)
    out = run / "results"
    wp = pd.read_csv(run / "waypoints.csv") if (run / "waypoints.csv").exists() else None
    if wp is not None:
        wp = wp.dropna(subset=["x", "y", "t"])
    survey = data.load_survey(data_dir)
    path = float(odo["ds"].sum())
    seen = np.array([bool(o) for o in odo["obs"]])
    gap = longest = 0.0
    for k in range(1, len(seen)):
        gap = 0 if seen[k] else gap + odo["t"][k] - odo["t"][k - 1]
        longest = max(longest, gap)
    rows, plots = [], {}
    has_wp = wp is not None and len(wp) >= 2
    gt = wp[["x", "y"]].to_numpy(float) if has_wp else None
    slam_start = None  # SLAM's first pose after alignment, used to place the baseline
    for mode in sorted(results, key=lambda m: m != "slam"):  # slam first
        X, M, _ = results[mode]
        row = {"mode": mode, "path_m": round(path, 2), "marker_spread_m": marker_spread(odo, X, M),
               "marker_free_max_s": round(float(longest), 1)}
        k, th, tr = 1.0, 0.0, np.zeros(2)
        est = np.stack([np.interp(wp["t"], odo["t"], X[:, c]) for c in (0, 1)], 1) if has_wp else None
        common = [i for i in M if survey and i in survey]
        if mode == "anchored":
            aligned = "none (map in room frame)"
        elif mode == "slam" and len(common) >= 2:
            th, tr = fit_se2(np.array([M[i][:2] for i in common]), np.array([survey[i][:2] for i in common]))
            aligned = f"SE(2) on {len(common)} surveyed markers"
        elif mode == "baseline" and has_wp and len(wp) >= 3:
            k, th, tr = fit_sim2(est, gt)
            aligned = f"Sim(2) on waypoints, best case, scale x{k:.2f}"
            row["scale"] = k
        elif has_wp:
            th, tr = fit_se2(est, gt)
            aligned = "SE(2) on waypoints"
        elif mode == "baseline" and slam_start is not None:
            th = wrap(slam_start[2] - X[0, 2])
            tr = slam_start[:2] - rot(th) @ X[0, :2]
            aligned = "same start pose as SLAM"
        else:
            aligned = "start frame (no ground truth)"
        XY = k * X[:, :2] @ rot(th).T + tr
        Ma = {i: np.array([*(k * rot(th) @ m[:2] + tr), wrap(m[2] + th)]) for i, m in M.items()}
        if mode == "slam":
            slam_start = np.array([*XY[0], wrap(X[0, 2] + th)])
            (out / "map_room.json").write_text(json.dumps({i: np.round(m, 4).tolist() for i, m in Ma.items()}))
        if has_wp:
            est = k * est @ rot(th).T + tr
            e = np.linalg.norm(est - gt, axis=1)
            row.update(rmse_m=np.sqrt(np.mean(e ** 2)), max_err_m=e.max(), endpoint_err_m=e[-1],
                       drift_per_m=e[-1] / max(path, 1e-6))
            rep = [np.linalg.norm(est[i] - est[j]) for i in range(len(wp)) for j in range(i + 1, len(wp))
                   if np.allclose(gt[i], gt[j])]
            if rep:
                row["loop_closure_m"] = float(np.mean(rep))
        if mode == "slam" and len(common) >= 2:
            row["marker_map_err_m"] = np.mean([np.linalg.norm(Ma[i][:2] - survey[i][:2]) for i in common])
        row["alignment"] = aligned
        plots[mode] = (XY, Ma, aligned)
        rows.append(row)
    rows.sort(key=lambda r: list(COLORS).index(r["mode"]))
    table = pd.DataFrame(rows).round(3)
    table.to_csv(out / "metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 8.5))
    for mode in COLORS:
        if mode in plots:
            XY, _, aligned = plots[mode]
            ax.plot(*XY.T, color=COLORS[mode], lw=2, label=f"{mode} ({aligned})")
    if survey:
        draw_markers(ax, survey, "black")
        ax.plot([], [], "ks", ms=10, label="markers (survey)")
    elif "slam" in plots:
        draw_markers(ax, plots["slam"][1], COLORS["slam"])
        ax.plot([], [], "s", color=COLORS["slam"], ms=10, label="markers (estimated by SLAM)")
    if wp is not None and len(wp):
        ax.plot(wp.x, wp.y, "x", color="crimson", ms=11, mew=2, ls="none", label="waypoints (tape)")
    ax.set_title(f"{run.name}: trajectory, top view")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=9)
    ax.grid(alpha=0.3)
    fig.savefig(out / "trajectory.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3))
    pts = [(odo["t"][k], o["id"]) for k, obs in enumerate(odo["obs"]) for o in obs]
    if pts:
        ax.plot(*zip(*pts), ".")
    ax.set_xlabel("video time (s)")
    ax.set_ylabel("marker id")
    fig.savefig(out / "marker_timeline.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return table
