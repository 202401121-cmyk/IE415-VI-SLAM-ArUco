"""One pass over the video: ArUco detection + pose, and KLT tracks for visual rotation."""
import pickle
from pathlib import Path

import cv2
import numpy as np


def detector(cfg):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["marker"]["dictionary"]))
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(d, p)


def detect_markers(gray, det, K, dist, cfg):
    """List of dicts: id, corners, R, t (marker -> camera), ambiguous."""
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return []
    h = cfg["marker"]["size_m"] / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
    out = []
    for c, i in zip(corners, ids.ravel()):
        c = c.reshape(4, 2)
        if np.mean(np.linalg.norm(c - np.roll(c, 1, 0), axis=1)) < cfg["marker"]["min_side_px"]:
            continue
        n, rv, tv, err = cv2.solvePnPGeneric(obj, c, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not n:
            continue
        if not (np.isfinite(rv[0]).all() and np.isfinite(tv[0]).all()) or tv[0][2] <= 0:
            continue
        err = np.ravel(err)
        amb = n > 1 and err[1] / max(err[0], 1e-9) < cfg["marker"]["ambiguity_ratio"]
        out.append({"id": int(i), "corners": c, "R": cv2.Rodrigues(rv[0])[0], "t": tv[0].ravel(),
                    "ambiguous": bool(amb)})
    return out


def process_video(video, K, dist, size, cfg, cache=None, progress=None):
    """Per frame: time, median optical flow (px), tracked point pairs, markers."""
    key = (Path(video).stat().st_size, K.tobytes(), str(cfg["marker"]))
    if cache and Path(cache).exists():
        saved = pickle.loads(Path(cache).read_bytes())
        if saved["key"] == key:
            return saved
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"cannot open video {video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    det = detector(cfg)
    frames, prev, i = [], None, 0
    scale = 640 / max(size)
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if (img.shape[1], img.shape[0]) != size:
            raise ValueError(f"video is {img.shape[1]}x{img.shape[0]} but calibration is {size[0]}x{size[1]}. "
                             "Record calibration and runs with the same settings and phone orientation.")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=scale, fy=scale)
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if i and t <= frames[-1]["t"]:
            t = frames[-1]["t"] + 1 / fps
        flow, pairs = np.zeros(2), None
        if prev is not None:
            p0 = cv2.goodFeaturesToTrack(prev, 250, 0.01, 8)
            if p0 is not None:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, small, p0, None, winSize=(31, 31), maxLevel=4)
                good = st.ravel() == 1
                if good.sum() >= 12:
                    a, b = p0[good, 0] / scale, p1[good, 0] / scale
                    flow = np.median(b - a, axis=0)
                    pairs = (a.astype(np.float32), b.astype(np.float32))
        frames.append({"t": t, "flow": flow, "pairs": pairs,
                       "markers": detect_markers(gray, det, K, dist, cfg)})
        prev, i = small, i + 1
        if progress and i % 30 == 0:
            progress(min(i / max(n, 1), 1.0))
    result = {"key": key, "frames": frames}
    if cache:
        Path(cache).write_bytes(pickle.dumps(result))
    return result
