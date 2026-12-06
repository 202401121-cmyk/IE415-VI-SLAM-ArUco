"""Camera calibration from a video of the ChArUco board.
python tools/calibrate.py calib.mov --square-mm 36
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from make_print import board  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--square-mm", type=float, required=True, help="measured side of one chessboard square")
    ap.add_argument("--out", default="data/camera.json")
    a = ap.parse_args()
    b = board()
    det = cv2.aruco.CharucoDetector(b)
    cap = cv2.VideoCapture(a.video)
    objs, imgs, size, i = [], [], None, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % 10 == 0:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            size = (g.shape[1], g.shape[0])
            c, ids, _, _ = det.detectBoard(g)
            if ids is not None and len(ids) >= 10:
                o, p = b.matchImagePoints(c, ids)
                objs.append(o * (a.square_mm / 36.0))
                imgs.append(p)
        i += 1
    if len(objs) < 12:
        sys.exit(f"only {len(objs)} usable views - record again, slower, board closer")
    step = max(1, len(objs) // 50)
    objs, imgs = objs[::step], imgs[::step]
    rms, K, dist, _, _ = cv2.calibrateCamera(objs, imgs, size, None, None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"K": K.tolist(), "dist": np.ravel(dist).tolist(), "size": size,
                                       "rms_px": rms, "views": len(objs)}, indent=2))
    print(f"RMS {rms:.3f} px from {len(objs)} views ({'good' if rms < 0.8 else 'HIGH - record again'}) -> {a.out}")


if __name__ == "__main__":
    main()
