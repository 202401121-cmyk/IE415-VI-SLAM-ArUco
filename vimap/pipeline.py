"""Run everything on one recording and write results/ ."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, estimator, motion, vision
from .evaluate import evaluate

MODES = ("baseline", "slam", "anchored")
ORDERS = ([0, 1, 2], [1, 2, 0])  # possible browser gyro axis orders


def check_gyro_axes(run, meta, frames, imu, fx):
    """Browser recordings only: pick the gyro axis order whose turning agrees with the video."""
    old = list(meta["gyro_axis_order"])
    raw = np.zeros((len(imu), 3))
    raw[:, old] = imu[["gx", "gy", "gz"]].to_numpy()
    trials = []
    for order in ORDERS:
        cand = imu.copy()
        cand[["gx", "gy", "gz"]] = raw[:, order]
        coarse, _ = motion.estimate_offset(frames, cand, fx)
        _, corr = motion.refine_offset(frames, motion.prepare_imu(cand, False), coarse, fx)
        trials.append((abs(corr), order, cand))
    _, order, best = max(trials, key=lambda x: x[0])
    best.to_csv(run / "imu.csv", index=False)
    meta.update(gyro_axis_order=list(order), axes_checked_with_video=True, time_offset_s=None,
                axis_video_correlation=[round(float(c), 3) for c, _, _ in trials])
    data.save_meta(run, meta)
    return best


def prepare(run, data_dir, cfg, progress=None):
    run = Path(run)
    K, dist, size, _ = data.load_camera(data_dir)
    meta = data.load_meta(run)
    vis = vision.process_video(run / meta["video"], K, dist, size, cfg, run / "vision.pkl", progress)
    imu = pd.read_csv(run / "imu.csv")
    if "gyro_axis_order" in meta and not meta.get("axes_checked_with_video"):
        imu = check_gyro_axes(run, meta, vis["frames"], imu, K[0, 0])
    p = motion.prepare_imu(imu, remove_bias=meta.get("source") != "browser recorder")
    offset, score = meta.get("time_offset_s"), meta.get("sync_score")
    if offset is None:
        coarse, score = motion.estimate_offset(vis["frames"], imu, K[0, 0])
        offset, sign_corr = motion.refine_offset(vis["frames"], p, coarse, K[0, 0])
        meta.update(time_offset_s=round(offset, 3), sync_score=round(score, 3),
                    up_sign=1 if sign_corr > 0 else -1)
        data.save_meta(run, meta)
    if meta.get("up_sign", 1) < 0:
        p["up"] = -p["up"]
    orient = meta.get("orientation") or motion.choose_orientation(p["up"])
    valid = cfg["marker"].get("valid_ids")
    if valid:  # drop false detections of ids that were never printed
        for f in vis["frames"]:
            f["markers"] = [m for m in f["markers"] if m["id"] in valid]
    odo = motion.odometry(vis["frames"], p, offset, K, orient, cfg)
    info = {"time_offset_s": offset, "sync_score": score, "up_sign": meta.get("up_sign", 1), "orientation": orient,
            "imu_rate_hz": round(float(p["fs"]), 1), "gyro_bias": np.round(p["bias"], 5).tolist(),
            "steps": odo["steps"], "walked_m": round(float(odo["ds"].sum()), 2),
            "vision_yaw_intervals": odo["vision_yaw_intervals"],
            "distance_method": odo["distance_method"], "walking_s": round(odo["walking_s"], 1), "frames": len(vis["frames"]),
            "frames_with_marker": sum(bool(f["markers"]) for f in vis["frames"])}
    return odo, info, vis, p


def run_all(run, data_dir="data", cfg=None, map_file=None, progress=None):
    run, cfg = Path(run), cfg or data.load_config()
    t0 = time.perf_counter()
    odo, info, vis, _ = prepare(run, data_dir, cfg, progress)
    if info["distance_method"] == "time":
        info["walk_warning"] = (f"Steps were too weak to count ({info['steps']} in {info['walking_s']} s of walking), "
                                f"so distance = walking time x speed_mps ({cfg['walk']['speed_mps']} m/s). "
                                "Measure your speed and set it in config.yaml.")
    out = run / "results"
    out.mkdir(exist_ok=True)
    known = data.load_survey(data_dir)
    map_source = "survey"
    if map_file:
        known = {int(k): np.array(v) for k, v in json.loads(Path(map_file).read_text()).items()}
        map_source = str(map_file)

    results = {}
    results["baseline"] = (estimator.dead_reckon(odo), {}, {})
    # SLAM: a recursive (EKF) pass gives the starting guess, then the factor graph optimises everything
    Xe, Me, de = estimator.ekf(odo, cfg)
    Xs, Ms, ds = estimator.graph(odo, cfg, Xe, Me)
    results["slam"] = (Xs, Ms, {**de, **ds})
    if known:
        try:
            Xr, _, dr = estimator.ekf(odo, cfg, known)
            Xa, _, da = estimator.graph(odo, cfg, Xr, known, fixed=True)
            results["anchored"] = (Xa, known, {**dr, **da, "map": map_source})
        except ValueError as e:
            info["anchored_error"] = str(e)
    for old in MODES + ("ekf", "graph", "relocal"):
        (out / f"{old}.csv").unlink(missing_ok=True)
        (out / f"{old}_markers.json").unlink(missing_ok=True)
    for mode, (X, M, d) in results.items():
        pd.DataFrame({"t": odo["t"], "x": X[:, 0], "y": X[:, 1], "yaw": X[:, 2]}).to_csv(out / f"{mode}.csv", index=False)
        (out / f"{mode}_markers.json").write_text(json.dumps({i: np.round(m, 4).tolist() for i, m in M.items()}))
        info[mode] = d
    yaw = np.degrees(np.unwrap(results["baseline"][0][:, 2]))
    info["heading_net_deg"] = round(float(yaw[-1] - yaw[0]))
    info["runtime_s"] = round(time.perf_counter() - t0, 1)
    (out / "info.json").write_text(json.dumps(info, indent=2))
    table = evaluate(run, data_dir, odo, results)
    return info, table


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--data", default="data")
    ap.add_argument("--map", help="map_room.json from an earlier run (relocalisation)")
    a = ap.parse_args()
    info, table = run_all(a.run, a.data, map_file=a.map)
    print(json.dumps(info, indent=2))
    print(table.to_string(index=False))
