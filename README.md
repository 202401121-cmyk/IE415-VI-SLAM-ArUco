# Visual-Inertial SLAM with ArUco Landmark Anchors

IE415 Control of Autonomous Systems, semester project.

An iPhone records video and motion sensors (gyroscope and accelerometer) from a web page. A Windows laptop
processes the recording offline. ArUco markers on the walls give absolute position fixes, so the walking drift
of inertial-only estimation is corrected, and the markers are mapped at the same time (SLAM).

## Links
* **Dataset and demo videos (Google Drive):** https://drive.google.com/drive/folders/1ct3Im7cInbN3sJlWNLGAvnk9-T2VBdVV?usp=sharing
* **Code (GitHub):** https://github.com/202401121-cmyk/IE415-VI-SLAM-ArUco

The raw videos are large, so they are on Drive and not in this repository. Download the run folders from Drive and
put them in `data/runs/` (each folder has `video.mp4`, `imu.csv`, `meta.yaml`).

## What it does
| Mode | Meaning |
|---|---|
| `baseline` | Visual-inertial odometry only: step detection for distance, gyroscope + visual yaw for heading. No markers. |
| `slam` | Marker positions unknown. EKF pass for an initial guess, then factor-graph optimisation (loop closure). |
| `anchored` | Marker positions fixed from the tape survey or an earlier map (relocalisation). |

Pipeline: phone recording, video/IMU time sync, camera calibration, ArUco detection and pose (PnP), odometry,
EKF and factor graph, evaluation (RMSE, drift, loop closure, marker map error), Streamlit interface.

## Requirements
* Windows laptop with Python 3.10 or newer
* iPhone (Safari) on the same Wi-Fi or hotspot as the laptop

## Install (PowerShell, in the project folder)
    py -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements.txt

## Run (two terminals)
    .\.venv\Scripts\python -m streamlit run app.py     # main website (processing and results)
    .\.venv\Scripts\python capture.py                  # phone recorder; open the printed https link on the iPhone

On the iPhone accept the certificate warning (Show Details, then visit this website). If the page does not open,
allow TCP port 8443 through Windows Firewall.

## How to use
1. `python tools\make_print.py` prints the calibration board and markers. Print at 100 %. Measure the printed black
   square and put it in `config.yaml` as `marker.size_m`.
2. Phone recorder, "Calibration board" mode, about 40 s. Aim for RMS below 0.8 px.
3. Stick the markers flat on the walls. Measure them and enter them in the "Marker survey" tab.
   Floor frame: facing +x = 0, +y = 90, -x = 180, -y = 270 degrees.
4. Record a run: Start, hold still 2 s, shake and tilt the phone 3 s, walk with firm normal steps and the camera
   pointing where you walk (stay 1 m from walls), stand still 2 s on each floor point, shake again, Stop.
5. Website: Refresh list, choose the run, enter waypoints (optional), Process, open Results.

## Experiments
| Run | Content |
|---|---|
| E1_simple_run1 | one loop |
| E2_markerloss_run1 | long marker-free segment |
| E3_loop_run1 | closed loop |
| E4_repeat_run1 | repeat run, anchored mode with the earlier run's `map_room.json` |
| E5_difficult_run1 | difficult conditions (low light) |

## Outputs
Each processed run writes to `data/runs/<run>/results/`: `trajectory.png`, `metrics.csv`, `baseline.csv`,
`slam.csv`, `anchored.csv`, marker maps and `marker_timeline.png`.

## Project structure
    app.py            Streamlit website
    capture.py        phone recorder server (HTTPS)
    config.yaml       all tunable numbers
    vimap/            pipeline, motion, vision, estimator, evaluate, data
    tools/            print sheets, calibration, synthetic test data

## Reused versus written for this project
Reused libraries: OpenCV (ArUco, PnP, KLT, essential matrix, calibration), NumPy, SciPy, Streamlit, cryptography.
Written for this project: phone recorder, time sync, gyroscope axis check, odometry, EKF, graph residuals,
evaluation, interface.

## Limitations
Planar floor motion; walk the way the camera points; distance depends on step length (or walking speed when steps
are too weak to count); processing is offline.

## Software test without a phone
    .\.venv\Scripts\python tools\make_synthetic.py
Synthetic data is only for testing the code. Do not report its numbers.
