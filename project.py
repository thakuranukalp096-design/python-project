"""
AI-Powered Online Exam Proctoring System - PHASE 1 (Months 1-6)
Month 1: Setup (OpenCV + MediaPipe)        Month 2: Webcam connection
Month 3: Face tracking (landmarks)         Month 4: Head pose (pitch/yaw)
Month 5: Attention + Eye Aspect Ratio      Month 6: Warning logic + logging

Keys:  C = re-calibrate   M = show/hide face mesh   Q / Esc = quit
"""
import csv
import os
import sys
import time
from collections import deque
from datetime import datetime

# ---------------------------------------------------------------
# MONTH 1 - SETUP: check libraries
# ---------------------------------------------------------------
try:
    import cv2
    import numpy as np
    import mediapipe as mp
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles
except ImportError as e:
    print("Missing library:", e)
    print('Run: py -3.12 -m pip install opencv-python==4.10.0.84 mediapipe==0.10.14 "numpy<2"')
    sys.exit(1)
except AttributeError:
    print("MediaPipe version problem. Run:")
    print("py -3.12 -m pip install mediapipe==0.10.14 --force-reinstall")
    sys.exit(1)

# ---------------------------------------------------------------
# CONFIGURABLE THRESHOLDS (change these to experiment)
# ---------------------------------------------------------------
EAR_THRESHOLD = 0.21        # below this = eyes closed
YAW_LIMIT = 25              # degrees left/right
PITCH_DOWN_LIMIT = 20       # degrees downward
PITCH_DOWN_SIGN = 1         # if "looking down" is detected when you look UP, change to -1
WARNING_SECONDS = 2.0       # condition must last this long before warning
CALIBRATION_SECONDS = 3.0   # auto-calibration time at start

# ---- window / camera size ----
WINDOW_NAME = "AI Exam Proctoring - Phase 1"
CAM_WIDTH, CAM_HEIGHT = 1280, 720

# ---- every session gets its own log files inside the "logs" folder ----
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)
_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = os.path.join(LOG_DIR, f"warnings_log_{_stamp}.csv")
SUMMARY_FILE = os.path.join(LOG_DIR, f"session_summary_{_stamp}.txt")


# ---------------------------------------------------------------
# MONTH 2 - WEBCAM CONNECTION
# ---------------------------------------------------------------
def open_camera():
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    for index in (0, 1, 2):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    return None


# ---------------------------------------------------------------
# MONTH 3 - FACE TRACKING (MediaPipe Face Mesh)
# ---------------------------------------------------------------
def create_face_mesh():
    return mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                 min_detection_confidence=0.5,
                                 min_tracking_confidence=0.5)


def landmarks_to_points(face_landmarks, w, h):
    return np.array([(lm.x * w, lm.y * h) for lm in face_landmarks.landmark])


# ---------------------------------------------------------------
# MONTH 4 - HEAD POSE (pitch / yaw / roll using solvePnP)
# ---------------------------------------------------------------
POSE_IDS = [1, 152, 33, 263, 61, 291]   # nose, chin, eye corners, mouth corners
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # nose tip
    (0.0, 330.0, 65.0),       # chin
    (-225.0, -170.0, 135.0),  # eye corner (image left)
    (225.0, -170.0, 135.0),   # eye corner (image right)
    (-150.0, 150.0, 125.0),   # mouth corner (image left)
    (150.0, 150.0, 125.0),    # mouth corner (image right)
], dtype=np.float64)


def get_head_pose(points, w, h):
    image_points = np.array([points[i] for i in POSE_IDS], dtype=np.float64)
    cam_matrix = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(MODEL_POINTS, image_points, cam_matrix,
                               np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    rmat, _ = cv2.Rodrigues(rvec)
    angles, *_ = cv2.RQDecomp3x3(rmat)
    return np.array([(a + 180) % 360 - 180 for a in angles])   # pitch, yaw, roll


# ---------------------------------------------------------------
# MONTH 5 - EYE ASPECT RATIO (EAR)
# ---------------------------------------------------------------
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]


def eye_aspect_ratio(points, idx):
    p1, p2, p3, p4, p5, p6 = [points[i] for i in idx]
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    return vertical / (2.0 * np.linalg.norm(p1 - p4))


def average_ear(points):
    return (eye_aspect_ratio(points, RIGHT_EYE) + eye_aspect_ratio(points, LEFT_EYE)) / 2.0


# ---------------------------------------------------------------
# MONTH 6 - WARNING LOGIC + LOGGING
# ---------------------------------------------------------------
class ConditionTimer:
    """How long has a condition been continuously True?"""
    def __init__(self):
        self.start = None

    def update(self, active):
        if active:
            if self.start is None:
                self.start = time.time()
            return time.time() - self.start
        self.start = None
        return 0.0


def init_log_file():
    """Create this session's CSV with its header row right at the start."""
    with open(LOG_FILE, "w", newline="") as f:
        csv.writer(f).writerow(["timestamp", "warning_type"])


def log_warning(kind):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a", newline="") as f:
        csv.writer(f).writerow([now, kind])
    print(f"[WARNING LOGGED] {now}  {kind}")
    return now


def put_text(frame, text, y, color=(0, 255, 0), scale=0.65):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def save_summary(start_time, counts, frames):
    duration = time.time() - start_time
    lines = [
        "=== EXAM SESSION SUMMARY ===",
        f"Date/Time      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Duration       : {duration:.0f} seconds",
        f"Frames checked : {frames}",
        "Warnings:",
    ] + [f"  {k:<14}: {v}" for k, v in counts.items()] + [
        f"  TOTAL         : {sum(counts.values())}",
        "Note: warnings are indicators for human review, not proof of cheating.",
    ]
    text = "\n".join(lines)
    print("\n" + text)
    with open(SUMMARY_FILE, "w") as f:
        f.write(text)
    print("\nLog file     :", os.path.abspath(LOG_FILE))
    print("Summary file :", os.path.abspath(SUMMARY_FILE))


# ---------------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------------
def main():
    cap = open_camera()
    if cap is None:
        print("Could not open webcam. Close Zoom/Teams/Chrome tabs using it,")
        print("and allow camera access in Windows Settings > Privacy > Camera.")
        return

    # ask the camera for a bigger picture (falls back to its own size if unsupported)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    face_mesh = create_face_mesh()
    smooth = deque(maxlen=5)                  # smooths jittery angles
    baseline = np.zeros(3)
    calibrated, calib_start, calib_samples = False, None, []
    show_mesh = False

    timers = {k: ConditionTimer() for k in
              ("EYES_CLOSED", "LOOKING_DOWN", "LOOKING_AWAY", "NO_FACE")}
    logged = {k: False for k in timers}
    counts = {k: 0 for k in timers}
    last_warning = ""                         # shown on screen after a warning is logged
    start_time, frames = time.time(), 0

    init_log_file()
    print("Exam session started. Look straight at the screen for calibration...")
    print("Logging to:", os.path.abspath(LOG_FILE))
    print("Press Q or Esc on the video window to stop.\n")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, CAM_WIDTH, CAM_HEIGHT)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            frames += 1
            result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            conditions = {k: False for k in timers}
            pitch = yaw = ear = None
            pose = None

            if result.multi_face_landmarks:
                fl = result.multi_face_landmarks[0]
                pts = landmarks_to_points(fl, w, h)
                ear = average_ear(pts)
                pose = get_head_pose(pts, w, h)

                if show_mesh:
                    mp_drawing.draw_landmarks(
                        frame, fl, mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style())
                for i in RIGHT_EYE + LEFT_EYE:
                    cv2.circle(frame, tuple(pts[i].astype(int)), 2, (0, 255, 255), -1)

                if pose is not None:
                    smooth.append(pose)
                    avg = np.mean(smooth, axis=0)

                    # ---- calibration phase ----
                    if not calibrated:
                        if calib_start is None:
                            calib_start = time.time()
                        calib_samples.append(avg)
                        left = CALIBRATION_SECONDS - (time.time() - calib_start)
                        if left <= 0 and len(calib_samples) >= 10:
                            baseline = np.mean(calib_samples, axis=0)
                            calibrated = True
                            print("Calibration done. Monitoring started.")
                    else:
                        pitch, yaw, _ = avg - baseline
                        conditions["EYES_CLOSED"] = ear < EAR_THRESHOLD
                        conditions["LOOKING_DOWN"] = PITCH_DOWN_SIGN * pitch > PITCH_DOWN_LIMIT
                        conditions["LOOKING_AWAY"] = abs(yaw) > YAW_LIMIT

                        nose = tuple(pts[1].astype(int))
                        end = (int(nose[0] + yaw * 4), int(nose[1] + pitch * 4))
                        cv2.line(frame, nose, end, (255, 0, 0), 3)
            else:
                if calibrated:
                    conditions["NO_FACE"] = True

            # ---- show info ----
            if not calibrated:
                put_text(frame, "CALIBRATING - look straight at the screen...", 30, (0, 255, 255))
            else:
                if pitch is not None:
                    put_text(frame, f"Pitch {pitch:5.1f}  Yaw {yaw:5.1f}  EAR {ear:.2f}", 30)
                else:
                    put_text(frame, "No face detected", 30, (0, 0, 255))

                # ---- warning logic ----
                y, warning_active = 65, False
                for name, timer in timers.items():
                    elapsed = timer.update(conditions[name])
                    if elapsed >= WARNING_SECONDS:
                        warning_active = True
                        put_text(frame, f"WARNING: {name} ({elapsed:.1f}s)", y, (0, 0, 255), 0.75)
                        y += 32
                        if not logged[name]:
                            when = log_warning(name)
                            counts[name] += 1
                            logged[name] = True
                            last_warning = f"{when}  {name}"
                    elif elapsed == 0:
                        logged[name] = False
                if warning_active:
                    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
                else:
                    put_text(frame, "Status: OK", 65)

            if last_warning:
                put_text(frame, "Last logged: " + last_warning, h - 65, (0, 200, 255), 0.55)
            put_text(frame, "Warnings: " + " | ".join(f"{k}:{v}" for k, v in counts.items()),
                     h - 40, (255, 255, 255), 0.45)
            put_text(frame, "C = recalibrate | M = mesh | Q / Esc = quit",
                     h - 15, (255, 255, 255), 0.5)
            cv2.imshow(WINDOW_NAME, frame)

            # ---- close with the X button ----
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

            # ---- keys (work with Caps Lock too) ----
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("m"), ord("M")):
                show_mesh = not show_mesh
            if key in (ord("c"), ord("C")):
                calibrated, calib_start, calib_samples = False, None, []
                smooth.clear()
                print("Re-calibrating...")
    except KeyboardInterrupt:
        print("\nStopped with Ctrl + C.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        save_summary(start_time, counts, frames)


if __name__ == "__main__":
    main()