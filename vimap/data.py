"""Dataset handling: Sensor Logger (iPhone) import, run folders, calibration, survey."""
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    return yaml.safe_load(Path(path or ROOT / "config.yaml").read_text())


def _find(folder, name):
    hits = [p for p in Path(folder).rglob("*.csv") if p.name.lower() == name.lower()]
    return pd.read_csv(hits[0]) if hits else None


def read_sensor_logger(src):
    """Return DataFrame t,gx,gy,gz,ax,ay,az (t seconds, rad/s, m/s^2 including gravity)."""
    src = Path(src)
    with tempfile.TemporaryDirectory() as tmp:
        if src.suffix.lower() == ".zip":
            zipfile.ZipFile(src).extractall(tmp)
            src = Path(tmp)
        gyro = _find(src, "Gyroscope.csv")
        total = _find(src, "TotalAcceleration.csv")
        if total is None:
            lin, grav = _find(src, "Accelerometer.csv"), _find(src, "Gravity.csv")
            if lin is None or grav is None:
                raise ValueError("Need TotalAcceleration.csv, or Accelerometer.csv + Gravity.csv. "
                                 "Enable Accelerometer, Gravity and Gyroscope in Sensor Logger.")
            lin, grav = lin.sort_values("time"), grav.sort_values("time")
            total = lin.copy()
            for c in "xyz":
                total[c] = lin[c] + np.interp(lin["time"], grav["time"], grav[c])
        if gyro is None:
            raise ValueError("Gyroscope.csv not found")
    gyro, total = gyro.sort_values("time"), total.sort_values("time")
    t0 = gyro["time"].iloc[0]
    t = (gyro["time"] - t0).to_numpy() * 1e-9
    ta = (total["time"] - t0).to_numpy() * 1e-9
    out = {"t": t}
    for c in "xyz":
        out["g" + c] = gyro[c].to_numpy()
    for c in "xyz":
        out["a" + c] = np.interp(t, ta, total[c].to_numpy())
    df = pd.DataFrame(out)
    if not 7 < np.median(np.linalg.norm(df[["ax", "ay", "az"]], axis=1)) < 13:
        raise ValueError("Acceleration magnitude is not near 9.8 m/s^2 - wrong files or units")
    return df


def import_run(sensor_src, video_src, name, runs_dir="data/runs"):
    run = Path(runs_dir) / name
    imu = read_sensor_logger(sensor_src)
    run.mkdir(parents=True, exist_ok=True)
    imu.to_csv(run / "imu.csv", index=False)
    video = "video" + Path(video_src).suffix.lower()
    shutil.copy(video_src, run / video)
    (run / "meta.yaml").write_text(yaml.safe_dump({"video": video, "time_offset_s": None}))
    (run / "vision.pkl").unlink(missing_ok=True)
    return run


def load_meta(run):
    return yaml.safe_load((Path(run) / "meta.yaml").read_text())


def save_meta(run, meta):
    (Path(run) / "meta.yaml").write_text(yaml.safe_dump(meta))


def load_camera(data_dir):
    c = json.loads((Path(data_dir) / "camera.json").read_text())
    return np.array(c["K"], float), np.array(c["dist"], float), tuple(c["size"]), c.get("rms_px")


def load_survey(data_dir):
    p = Path(data_dir) / "markers.csv"
    if not p.exists():
        return None
    return {int(r.id): np.array([r.x, r.y, np.radians(r.facing_deg)]) for r in pd.read_csv(p).itertuples()}
