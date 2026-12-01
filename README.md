# AI-Powered Online Exam Proctoring System (Phase 1)

A real-time computer vision proctoring tool built with Python, OpenCV, and MediaPipe. It monitors a candidate's webcam feed to track facial landmarks, estimate head pose, measure eye closure, and log suspicious behavior for human review.

## Features

* **Real-Time Face Tracking:** Uses MediaPipe Face Mesh to detect and track 468 facial landmarks.
* **Head Pose Estimation:** Calculates pitch, yaw, and roll using OpenCV's `solvePnP` to detect when a user looks away or looks down.
* **Eye Aspect Ratio (EAR):** Monitors eye landmarks to detect prolonged eye closure.
* **Auto-Calibration:** Automatically establishes a 3-second neutral head-pose baseline at the start of every session.
* **Automated Warning & Logging:** Triggers on-screen alerts when a condition persists beyond the threshold and saves timestamped CSV logs plus a session summary in the `logs/` folder.

## Tech Stack

* **Python 3.12**
* **OpenCV** (`opencv-python==4.10.0.84`)
* **MediaPipe** (`mediapipe==0.10.14`)
* **NumPy** (`numpy<2`)

## Installation

1. Clone the repository:
   ```bash
   git clone [https://github.com/thakuranukalp096-design/python-project.git](https://github.com/thakuranukalp096-design/python-project.git)
   cd python-project
   ```

2. Install the required dependencies:
   ```bash
   py -3.12 -m pip install opencv-python==4.10.0.84 mediapipe==0.10.14 "numpy<2"
   ```

## Usage

Run the script from your terminal:

```bash
py -3.12 project.py
```

Look straight at the screen for 3 seconds while the system calibrates your baseline posture.

### Keyboard Controls

| Key | Action |
| :--- | :--- |
| `C` | Re-calibrate neutral head pose |
| `M` | Toggle Face Mesh overlay on/off |
| `Q` or `Esc` | Quit and save session summary |

## Configurable Thresholds

You can adjust sensitivity at the top of `project.py`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `EAR_THRESHOLD` | `0.21` | Values below this count as eyes closed |
| `YAW_LIMIT` | `25` | Degrees left/right before triggering `LOOKING_AWAY` |
| `PITCH_DOWN_LIMIT` | `20` | Degrees downward before triggering `LOOKING_DOWN` |
| `WARNING_SECONDS` | `2.0` |
