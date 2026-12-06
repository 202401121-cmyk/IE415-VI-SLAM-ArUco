"""Make printable A4 PNGs: ArUco markers and the ChArUco calibration board (print at 100% scale)."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DPI = 300
px = lambda mm: int(round(mm / 25.4 * DPI))


def board():
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    return cv2.aruco.CharucoBoard((7, 5), 0.036, 0.027, d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="print")
    ap.add_argument("--ids", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--size-mm", type=float, default=180)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    pages = []
    for i in a.ids:
        page = np.full((px(297), px(210)), 255, np.uint8)
        s = px(a.size_mm)
        y, x = (page.shape[0] - s) // 2, (page.shape[1] - s) // 2
        page[y:y + s, x:x + s] = cv2.aruco.generateImageMarker(d, i, s)
        cv2.putText(page, f"ID {i}  (top)", (x, y - px(8)), 0, 2, 0, 4)
        pages.append(Image.fromarray(page))
    pages[0].save(out / "markers_A4.pdf", save_all=True, append_images=pages[1:], resolution=DPI)
    page = np.full((px(210), px(297)), 255, np.uint8)
    img = board().generateImage((px(252), px(180)))
    y, x = (page.shape[0] - img.shape[0]) // 2, (page.shape[1] - img.shape[1]) // 2
    page[y:y + img.shape[0], x:x + img.shape[1]] = img
    Image.fromarray(page).save(out / "calibration_board_A4_landscape.pdf", resolution=DPI)
    print("written to", out.resolve())
