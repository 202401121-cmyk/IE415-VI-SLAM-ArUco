# Visual-Inertial SLAM with ArUco Landmark Anchors (IE415)

iPhone records (browser), Windows laptop processes offline. Handout architecture 4.3 + 4.5.

## Install (PowerShell, in this folder)
    py -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements.txt

## Run (two terminals)
    .\.venv\Scripts\python -m streamlit run app.py     # main website
    .\.venv\Scripts\python capture.py                  # phone recorder, open the printed https URL on the iPhone

Phone and laptop on the same hotspot. Allow TCP 8443 through Windows Firewall if the page does not open.

## Steps
1. `python tools\make_print.py`; print at 100 %. Put the measured marker side in `config.yaml` (`size_m`).
2. Phone: "Calibration board" mode, 40 s, RMS below 0.8 px.
3. Stick markers flat; measure and enter them in "Marker survey".
   Right-handed floor frame; facing +x = 0, +y = 90, -x = 180, -y = 270 degrees.
4. Walk a known distance, set `step_length_m` = distance / steps.
5. Record: Start, hold 2 s, wiggle and tilt 3 s, walk with the camera pointing where you walk,
   stop 2 s on each floor point, wiggle, Stop.
6. Website: choose run, enter waypoints, Process, Results.

| Run | Content |
|---|---|
| E1_simple_run1 | one loop |
| E2_markerloss_run1 | long marker-free segment |
| E3_loop_run1 | two loops |
| E4_repeat_run1 | repeat, anchored mode with E3's map_room.json |
| E5_difficult_run1 | low light |

## Modes
* `baseline` - visual-inertial odometry only (steps for distance, gyro + visual yaw for heading).
* `slam` - markers unknown; EKF pass for the initial guess, then factor-graph optimisation (loop closure).
* `anchored` - markers fixed from the tape survey or an earlier map (relocalisation).

## Reused versus written for this project
Reused: OpenCV (ArUco, PnP, KLT, essential matrix, calibration), SciPy, Streamlit, cryptography.
Project code: phone recorder, time sync, axis check, odometry, EKF, graph residuals, evaluation, interface.

## Limitations
Planar floor motion; walk the way the camera points; distance depends on step length; offline.

## Software test without a phone (synthetic, never report these numbers)
    .\.venv\Scripts\python tools\make_synthetic.py
