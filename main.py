import cv2
import mediapipe as mp
import math
import time
import os
from datetime import datetime
import subprocess

# =========================
# Helper functions
# =========================

def euclidean(p1, p2):
    return math.dist(p1, p2)

def eye_aspect_ratio(eye):
    A = euclidean(eye[1], eye[5])
    B = euclidean(eye[2], eye[4])
    C = euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(top, bottom):
    return euclidean(top, bottom)

# =========================
# Config / Thresholds
# =========================

EYE_THRESH = 0.25
EYE_TIME_THRESH = 5
MOUTH_THRESH = 25
YAWN_TIME_THRESH = 2

# =========================
# MediaPipe Setup
# =========================

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils

# =========================
# Timers
# =========================

eye_close_start = None
yawn_start = None

# =========================
# Camera (STABILIZED)
# =========================

cap = cv2.VideoCapture(0)

time.sleep(2)  # Allow camera warm-up

if not cap.isOpened():
    print("[ERROR] Camera failed to open")
    exit()

print("[INFO] Drowsiness detection started...")

# =========================
# Recording Setup
# =========================

if not os.path.exists("recordings"):
    os.makedirs("recordings")

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
recording = False
record_start_time = None
RECORD_DURATION = 20
out = None
filename = None

# =========================
# Main Loop
# =========================

while True:
    ret, frame = cap.read()

    if not ret:
        print("[WARNING] Frame not received, retrying...")
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    h, w, _ = frame.shape

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            left_eye_ids = [33, 160, 158, 133, 153, 144]
            left_eye = []
            for i in left_eye_ids:
                lm = face_landmarks.landmark[i]
                x, y = int(lm.x * w), int(lm.y * h)
                left_eye.append((x, y))
                cv2.circle(frame, (x, y), 2, (0,255,0), -1)

            right_eye_ids = [362, 385, 387, 263, 373, 380]
            right_eye = []
            for i in right_eye_ids:
                lm = face_landmarks.landmark[i]
                x, y = int(lm.x * w), int(lm.y * h)
                right_eye.append((x, y))
                cv2.circle(frame, (x, y), 2, (0,255,0), -1)

            top_lip_lm = face_landmarks.landmark[13]
            bottom_lip_lm = face_landmarks.landmark[14]

            top_lip = (int(top_lip_lm.x * w), int(top_lip_lm.y * h))
            bottom_lip = (int(bottom_lip_lm.x * w), int(bottom_lip_lm.y * h))

            cv2.circle(frame, top_lip, 3, (255,0,0), -1)
            cv2.circle(frame, bottom_lip, 3, (255,0,0), -1)

            left_EAR = eye_aspect_ratio(left_eye)
            right_EAR = eye_aspect_ratio(right_eye)
            EAR = (left_EAR + right_EAR) / 2.0

            MAR = mouth_aspect_ratio(top_lip, bottom_lip)

            if EAR < EYE_THRESH:
                if eye_close_start is None:
                    eye_close_start = time.time()
                eye_close_time = time.time() - eye_close_start
            else:
                eye_close_start = None
                eye_close_time = 0

            if MAR > MOUTH_THRESH:
                if yawn_start is None:
                    yawn_start = time.time()
                yawn_time = time.time() - yawn_start
            else:
                yawn_start = None
                yawn_time = 0

            if eye_close_time >= EYE_TIME_THRESH:
                cv2.putText(frame, "ALERT: EYES CLOSED!", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

                if not recording:
                    recording = True
                    record_start_time = time.time()
                    filename = f"recordings/alert_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
                    out = cv2.VideoWriter(filename, fourcc, 20.0, (w, h))
                    print("[INFO] Recording started:", filename)

            if yawn_time >= YAWN_TIME_THRESH:
                cv2.putText(frame, "YAWNING!", (30, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 3)

            cv2.putText(frame, f"EAR: {EAR:.2f}", (30, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            cv2.putText(frame, f"MAR: {MAR:.1f}", (30, 190),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            cv2.putText(frame, f"Eye Closed Time: {eye_close_time:.1f}s", (30, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            cv2.putText(frame, f"Yawn Time: {yawn_time:.1f}s", (30, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    if recording:
        out.write(frame)

        if time.time() - record_start_time >= RECORD_DURATION:
            recording = False
            out.release()
            print("[INFO] Recording stopped")

            print("[INFO] Uploading to cloud...")
            subprocess.run([
                "bash",
                "-c",
                "source upload_env/bin/activate && python upload.py " + filename
            ])

    cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
