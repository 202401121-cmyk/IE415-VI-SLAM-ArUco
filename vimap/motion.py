"""Time sync, phone orientation, step detection and visual-inertial odometry increments."""
import cv2
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from scipy.spatial.transform import Rotation

# device axes -> OpenCV camera axes (back camera), for the four ways of holding an iPhone.
ORIENT = {
    "landscape_top_left": np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float),
    "landscape_top_right": np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float),
    "portrait": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float),
    "portrait_upside_down": np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], float),
}


def estimate_offset(frames, imu, fx):
    """t_imu = t_video + offset, by correlating image rotation speed with gyro rotation speed."""
    tv = np.array([f["t"] for f in frames])
    vis = np.array([np.arctan(np.linalg.norm(f["flow"]) / fx) for f in frames])
    vis[1:] /= np.maximum(np.diff(tv), 1e-3)
    dt = 0.01
    grid_v = np.arange(0, tv[-1], dt)
    v = np.minimum(np.interp(grid_v, tv, vis), 6.0)
    ti = imu["t"].to_numpy()
    grid_i = np.arange(ti[0], ti[-1], dt)
    # rotation about the optical axis (device z) barely moves the median flow, so leave it out
    w = np.interp(grid_i, ti, np.hypot(imu["gx"], imu["gy"]))
    k = np.ones(7) / 7
    v, w = np.convolve(v, k, "same"), np.convolve(w, k, "same")
    need = int(0.7 * min(len(v), len(w)))
    lags = np.arange(-(len(v) - need), len(w) - need + 1)
    score = np.full(len(lags), -1.0)
    for j, lag in enumerate(lags):
        a, b = max(0, -lag), min(len(v), len(w) - lag)
        if b - a < need:
            continue
        x, y = v[a:b] - v[a:b].mean(), w[a + lag:b + lag] - w[a + lag:b + lag].mean()
        score[j] = x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)
    best = int(np.argmax(score))
    return float(lags[best] * dt + grid_i[0]), float(score[best])


def refine_offset(frames, p, coarse, fx):
    """Fine search with signed signals: horizontal flow vs gyro yaw integrated over each frame interval.

    Turning left (CCW, positive yaw) moves the picture right (positive u). A negative correlation
    therefore means gravity has the wrong sign (Sensor Logger standardisation switched off).
    """
    tv = np.array([f["t"] for f in frames])
    u = np.array([np.arctan(f["flow"][0] / fx) for f in frames])[1:]
    rate = np.einsum("ij,ij->i", p["gyro"], p["up"])
    t = p["t"]
    yaw = np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))])
    best = (0.0, coarse)
    for off in coarse + np.arange(-0.3, 0.3001, 0.005):
        dy = np.interp(tv[1:] + off, t, yaw) - np.interp(tv[:-1] + off, t, yaw)
        use = np.abs(u) < 0.2  # very fast frames are where optical flow fails
        c = np.corrcoef(u[use], dy[use])[0, 1]
        if abs(c) > abs(best[0]):
            best = (c, off)
    return float(best[1]), float(best[0])


def lowpass(x, fs, hz):
    b, a = butter(2, hz / (fs / 2))
    return filtfilt(b, a, x, axis=0)


def prepare_imu(imu, remove_bias=True):
    t = imu["t"].to_numpy()
    fs = 1 / np.median(np.diff(t))
    acc = imu[["ax", "ay", "az"]].to_numpy()
    gyro = imu[["gx", "gy", "gz"]].to_numpy()
    up = lowpass(acc, fs, 0.3)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    # still = low rotation and steady acceleration
    mag = np.linalg.norm(acc, axis=1)
    wmag = np.linalg.norm(gyro, axis=1)
    n = max(int(0.5 * fs), 3)
    k = np.ones(n) / n
    var = np.convolve((mag - np.convolve(mag, k, "same")) ** 2, k, "same")
    still = (np.convolve(wmag, k, "same") < 0.12) & (var < 0.15)
    # iPhone browsers already deliver bias-corrected rotation rates; removing a "bias" again adds drift
    bias = gyro[still].mean(axis=0) if remove_bias and still.sum() > fs else np.zeros(3)
    return {"t": t, "fs": fs, "acc": acc, "gyro": gyro - bias, "up": up, "still": still, "bias": bias}


def choose_orientation(up):
    mean_up = up.mean(axis=0)
    return max(ORIENT, key=lambda n: -(ORIENT[n] @ mean_up)[1])


def detect_steps(p, cfg):
    mag = np.linalg.norm(p["acc"], axis=1)
    b, a = butter(2, [0.8 / (p["fs"] / 2), 3.0 / (p["fs"] / 2)], "bandpass")
    s = filtfilt(b, a, mag - mag.mean())
    peaks, _ = find_peaks(s, height=cfg["walk"]["min_peak_mps2"], distance=int(0.35 * p["fs"]))
    gyro_w = np.linalg.norm(p["gyro"], axis=1)
    # ignore the sync wiggle: fast rotation, or shaking far stronger than walking
    n = int(2 * p["fs"])
    shaking = np.convolve((np.abs(mag - np.median(mag)) > 3.5).astype(float), np.ones(n), "same") > 0
    peaks = np.array([i for i in peaks if gyro_w[i] < 2.0 and not shaking[i]], int)
    # a real walk is rhythmic: drop isolated peaks
    tp = p["t"][peaks]
    keep = [i for i in range(len(tp)) if np.sum(np.abs(tp - tp[i]) < 1.5) >= 3]
    return tp[keep]


def walking_mask(p):
    """True where the up-down shaking says the person is walking (works for gentle steps too)."""
    fs = p["fs"]
    mag = np.linalg.norm(p["acc"], axis=1)
    b, a = butter(2, [0.8 / (fs / 2), 3.0 / (fs / 2)], "bandpass")
    s = filtfilt(b, a, mag - mag.mean())
    n = int(2 * fs)
    window = np.ones(n) / n
    energy = np.sqrt(np.convolve(s ** 2, window, "same"))
    shaking = np.convolve((np.abs(mag - np.median(mag)) > 3.5).astype(float), window, "same") > 0
    return (energy > 0.15) & ~shaking & (np.linalg.norm(p["gyro"], axis=1) < 2.0)


def distance_curve(t, step_times, length):
    """Cumulative walked distance at times t; each step spreads over the interval before it."""
    knots_t, knots_d, d, prev = [t[0]], [0.0], 0.0, -1e9
    for s in step_times:
        start = max(prev, s - 0.6)
        if start > knots_t[-1]:
            knots_t.append(start)
            knots_d.append(d)
        d += length
        knots_t.append(s)
        knots_d.append(d)
        prev = s
    return np.interp(t, knots_t, knots_d)


def visual_yaw(pairs, K, up_cam):
    """Yaw change (CCW, rad) between two frames from the essential matrix, or None."""
    a, b = pairs
    if len(a) < 40 or np.median(np.linalg.norm(b - a, axis=1)) < 2:
        return None
    E, mask = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3):
        return None
    n, R, _, _ = cv2.recoverPose(E, a, b, K, mask=mask)
    if n < 30:
        return None
    return float(Rotation.from_matrix(R.T).as_rotvec() @ up_cam)


def odometry(frames, p, offset, K, orient, cfg):
    """Keyframes with motion increments (ds, dyaw) and the marker observations at each."""
    C = ORIENT[orient]
    tf = np.array([f["t"] for f in frames]) + offset  # IMU clock
    ok = np.where((tf >= p["t"][0]) & (tf <= p["t"][-1]))[0]
    if len(ok) < 10:
        raise ValueError("video and IMU recordings do not overlap - check the sync offset")
    kf = [ok[0]]
    for i in ok[1:]:
        if tf[i] - tf[kf[-1]] >= cfg["keyframe_dt_s"] - 1e-3:
            kf.append(i)
    rate = np.einsum("ij,ij->i", p["gyro"], p["up"])
    yaw = np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(p["t"]))])
    steps = detect_steps(p, cfg)
    walking = walking_mask(p)
    walking_s = float(walking.sum() / p["fs"])
    method = cfg["walk"].get("method", "auto")
    if method == "auto":  # normal walking gives 1.5-2 steps per second; far fewer means steps are being missed
        method = "time" if len(steps) < walking_s else "steps"
    if method == "time":
        dist = np.concatenate([[0], np.cumsum(walking[1:] * np.diff(p["t"]))]) * cfg["walk"]["speed_mps"]
    else:
        dist = distance_curve(p["t"], steps, cfg["walk"]["step_length_m"])
    ds = np.diff(np.interp(tf[kf], p["t"], dist))
    dyaw = np.diff(np.interp(tf[kf], p["t"], yaw))
    ups = np.array([C @ [np.interp(tf[i], p["t"], p["up"][:, c]) for c in range(3)] for i in kf])
    ups /= np.linalg.norm(ups, axis=1, keepdims=True)
    used = 0
    for k in range(len(kf) - 1):
        total, valid = 0.0, True
        for i in range(kf[k] + 1, kf[k + 1] + 1):
            dv = None if frames[i]["pairs"] is None else visual_yaw(frames[i]["pairs"], K, ups[k])
            gyro_di = np.interp(tf[i], p["t"], yaw) - np.interp(tf[i - 1], p["t"], yaw)
            if dv is None or abs(dv - gyro_di) > np.radians(1.5):  # gate against the gyro
                valid = False
                break
            total += dv
        if valid:
            dyaw[k] += cfg["vision_yaw_weight"] * (total - dyaw[k])
            used += 1
    obs = [[] for _ in kf]
    kf_arr = np.array(kf)
    for i in ok:
        for m in frames[i]["markers"]:
            k = int(np.argmin(np.abs(tf[kf_arr] - tf[i])))
            if abs(tf[kf_arr[k]] - tf[i]) > 0.5 / 30 + 1e-3:
                continue  # only frames at keyframe instants, so no motion error
            u = ups[k]
            fwd = np.array([0, 0, 1.0]) - u[2] * u
            fwd /= np.linalg.norm(fwd)
            left = np.cross(u, fwd)
            n = m["R"][:, 2]
            obs[k].append({"id": m["id"], "ambiguous": m["ambiguous"],
                           "z": np.array([fwd @ m["t"], left @ m["t"], np.arctan2(left @ n, fwd @ n)]),
                           "height": float(u @ m["t"] + cfg["camera_height_m"])})
    return {"t": tf[kf] - offset, "ds": ds, "dyaw": dyaw, "obs": obs, "steps": len(steps),
            "vision_yaw_intervals": used, "distance_method": method, "walking_s": walking_s}
