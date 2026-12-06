"""streamlit run app.py   (recordings arrive from the phone through capture.py)"""
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from vimap import data, evaluate, pipeline

st.set_page_config(page_title="VI-SLAM with ArUco", layout="wide")
st.title("Visual-Inertial SLAM with ArUco anchors")

root = Path(st.sidebar.text_input("Data folder", "data"))
(root / "runs").mkdir(parents=True, exist_ok=True)
runs = sorted(p.name for p in (root / "runs").iterdir() if (p / "meta.yaml").exists())
name = st.sidebar.selectbox("Recording", runs) if runs else None
st.sidebar.button("Refresh list")
if (root / "camera.json").exists():
    st.sidebar.write(f"Calibration: OK (RMS {data.load_camera(root)[3] or 0:.3f} px)")
else:
    st.sidebar.write("Calibration: MISSING - record the board with the phone recorder")
st.sidebar.write("Marker survey: " + ("OK" if (root / "markers.csv").exists() else "not saved"))
if str(root).endswith("synthetic"):
    st.warning("SYNTHETIC software-test data. Never report these numbers.")
cfg = data.load_config()

survey_tab, sensors, process, results, summary = st.tabs(
    ["1 Marker survey", "2 Sensors & markers", "3 Process", "4 Results", "5 All experiments"])

with survey_tab:
    st.caption("Tape measured, metres. facing_deg = direction the printed face looks.")
    path = root / "markers.csv"
    cols = ["id", "x", "y", "facing_deg"]
    table = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=cols, dtype=float)
    edited = st.data_editor(table, num_rows="dynamic", key="survey")
    if st.button("Save survey"):
        clean = edited.dropna()
        if clean.empty or clean["id"].duplicated().any():
            st.error("Fill every cell; each marker id only once.")
        else:
            clean.to_csv(path, index=False)
            st.success("Saved")

if not name:
    st.info("No recordings yet: run capture.py, record on the phone, then press Refresh list.")
    st.stop()
run = root / "runs" / name
meta = data.load_meta(run)
out = run / "results"

with sensors:
    imu = pd.read_csv(run / "imu.csv")
    c1, c2 = st.columns(2)
    c1.markdown("**Gyroscope (rad/s)**")
    c1.line_chart(imu.set_index("t")[["gx", "gy", "gz"]])
    c2.markdown("**Acceleration with gravity (m/s²)**")
    c2.line_chart(imu.set_index("t")[["ax", "ay", "az"]])
    st.write(f"IMU rate {1 / np.median(np.diff(imu.t)):.0f} Hz, duration {imu.t.iloc[-1]:.1f} s")
    cap = cv2.VideoCapture(str(run / meta["video"]))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f = st.slider("Video frame", 0, max(n - 1, 1), 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    cap.release()
    if ok:
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["marker"]["dictionary"]))
        corners, ids, _ = cv2.aruco.ArucoDetector(d).detectMarkers(img)
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(img, corners, ids)
        st.image(img[:, :, ::-1], caption=f"markers found: {[] if ids is None else ids.ravel().tolist()}")

with process:
    st.subheader("Ground truth waypoints (needed for error numbers)")
    st.caption("Floor points in the order you stood on them. t = video time in seconds.")
    wpath = run / "waypoints.csv"
    wp = pd.read_csv(wpath) if wpath.exists() else pd.DataFrame(
        {c: pd.Series(dtype=str if c == "name" else float) for c in ["name", "x", "y", "t"]})
    wp = st.data_editor(wp.astype({"name": str}), num_rows="dynamic", key=f"wp_{name}")
    a, b = st.columns(2)
    if a.button("Save waypoints"):
        wp.dropna().to_csv(wpath, index=False)
        st.success("Saved")
    if b.button("Suggest times (when you stood still)", disabled=not (root / "camera.json").exists()):
        try:
            with st.spinner("reading video..."):
                _, info, _, p = pipeline.prepare(run, root, cfg)
            st.write("Still moments (video seconds):", evaluate.still_times(p, info["time_offset_s"]))
        except Exception as e:
            st.error(str(e))
    st.subheader("Run SLAM")
    maps = ["tape survey"] + [str(p) for p in (root / "runs").glob("*/results/map_room.json")
                              if p.parent.parent.name != name]
    pick = st.selectbox("Map for anchored mode (repeat run: choose the earlier run's map)", maps)
    if st.button("Process", type="primary"):
        bar = st.progress(0.0)
        try:
            pipeline.run_all(run, root, cfg, None if pick == "tape survey" else pick, bar.progress)
            bar.progress(1.0)
            st.success("Done - open the Results tab")
        except Exception as e:
            st.error(str(e))

with results:
    if not (out / "metrics.csv").exists():
        st.info("Process the recording first.")
    else:
        info = json.loads((out / "info.json").read_text())
        c = st.columns(5)
        c[0].metric("Walked", f"{info['walked_m']} m")
        c[1].metric("Steps", info["steps"])
        c[2].metric("Heading change", f"{info.get('heading_net_deg', 0)}°")
        c[3].metric("Frames with marker", f"{100 * info['frames_with_marker'] / info['frames']:.0f} %")
        c[4].metric("Sync score", f"{info['sync_score'] or 0:.2f}")
        if (info["sync_score"] or 0) < 0.4:
            st.error("Weak time sync - wiggle the phone more clearly at the start and end.")
        if info.get("walk_warning"):
            st.warning(info["walk_warning"])
        st.image(str(out / "trajectory.png"))
        metrics = pd.read_csv(out / "metrics.csv")
        st.dataframe(metrics)
        if "marker_map_err_m" in metrics and metrics["marker_map_err_m"].max() > 0.5:
            st.error("SLAM map and your survey differ by more than 0.5 m: check marker ids, x, y in the survey "
                     "(x to one wall, y 90 degrees to the LEFT of x).")
        if not (root / "markers.csv").exists():
            st.info("No marker survey: the anchored line and the black survey markers need tab 1.")
        if not (run / "waypoints.csv").exists():
            st.info("No waypoints: red crosses and error numbers need them (tab 3).")
        st.image(str(out / "marker_timeline.png"))
        with st.expander("Diagnostics"):
            st.json(info)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for p in out.iterdir():
                z.write(p, p.name)
        st.download_button("Download results", buf.getvalue(), f"{name}_results.zip")

with summary:
    rows = []
    for f in sorted((root / "runs").glob("*/results/metrics.csv")):
        t = pd.read_csv(f)
        t.insert(0, "run", f.parent.parent.name)
        rows.append(t)
    if rows:
        allruns = pd.concat(rows, ignore_index=True).drop(columns=["alignment"], errors="ignore")
        st.dataframe(allruns)
        st.download_button("Download table (CSV)", allruns.to_csv(index=False), "results_summary.csv")
    else:
        st.info("No processed runs yet.")
