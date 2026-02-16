import cv2
import mediapipe as mp
import numpy as np
import math

# ----------------------------
# Setup
# ----------------------------
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(refine_landmarks=True)

cap = cv2.VideoCapture(0)

# Smoothing factor
ALPHA = 0.6

prev_mouth = 0
prev_left_eye = 0
prev_right_eye = 0
prev_yaw = 0


def distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def smooth(current, previous):
    return ALPHA * current + (1 - ALPHA) * previous


def normalize(value, min_val, max_val):
    return np.clip((value - min_val) / (max_val - min_val), 0, 1)


# 3D model points for head pose estimation
model_points = np.array([
    (0.0, 0.0, 0.0),          # Nose tip
    (0.0, -63.6, -12.5),      # Chin
    (-43.3, 32.7, -26.0),     # Left eye corner
    (43.3, 32.7, -26.0),      # Right eye corner
    (-28.9, -28.9, -24.1),    # Left mouth corner
    (28.9, -28.9, -24.1)      # Right mouth corner
])

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        face = result.multi_face_landmarks[0]

        # Convert landmarks to pixel coords
        coords = [(int(lm.x * w), int(lm.y * h)) for lm in face.landmark]

        # ----------------------------
        # 1️⃣ Mouth Open
        # ----------------------------
        mouth_open_raw = distance(coords[13], coords[14])
        mouth_open = normalize(mouth_open_raw, 5, 25)
        mouth_open = smooth(mouth_open, prev_mouth)
        prev_mouth = mouth_open

        # ----------------------------
        # 2️⃣ Blink (Eye Aspect Ratio)
        # ----------------------------

        # Left eye landmarks
        left_eye_top = coords[159]
        left_eye_bottom = coords[145]
        left_eye_left = coords[33]
        left_eye_right = coords[133]

        left_vertical = distance(left_eye_top, left_eye_bottom)
        left_horizontal = distance(left_eye_left, left_eye_right)
        left_ear = left_vertical / left_horizontal

        left_eye = normalize(left_ear, 0.15, 0.3)
        left_eye = smooth(left_eye, prev_left_eye)
        prev_left_eye = left_eye

        # Right eye landmarks
        right_eye_top = coords[386]
        right_eye_bottom = coords[374]
        right_eye_left = coords[362]
        right_eye_right = coords[263]

        right_vertical = distance(right_eye_top, right_eye_bottom)
        right_horizontal = distance(right_eye_left, right_eye_right)
        right_ear = right_vertical / right_horizontal

        right_eye = normalize(right_ear, 0.15, 0.3)
        right_eye = smooth(right_eye, prev_right_eye)
        prev_right_eye = right_eye

        # ----------------------------
        # 3️⃣ Head Yaw (solvePnP)
        # ----------------------------

        image_points = np.array([
            coords[1],    # Nose tip
            coords[152],  # Chin
            coords[33],   # Left eye corner
            coords[263],  # Right eye corner
            coords[61],   # Left mouth
            coords[291]   # Right mouth
        ], dtype="double")

        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array(
            [[focal_length, 0, center[0]],
             [0, focal_length, center[1]],
             [0, 0, 1]],
            dtype="double"
        )

        dist_coeffs = np.zeros((4, 1))

        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        rmat, _ = cv2.Rodrigues(rotation_vector)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        yaw_raw = angles[1]  # Y-axis rotation
        yaw = normalize(yaw_raw, -30, 30)
        yaw = smooth(yaw, prev_yaw)
        prev_yaw = yaw

        # ----------------------------
        # Display Values
        # ----------------------------

        cv2.putText(frame, f"Mouth: {mouth_open:.2f}", (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(frame, f"Left Eye: {left_eye:.2f}", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        cv2.putText(frame, f"Right Eye: {right_eye:.2f}", (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        cv2.putText(frame, f"Yaw: {yaw:.2f}", (30, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("VTuber Tracker", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
