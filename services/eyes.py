# services/eyes.py

from typing import Dict
import numpy as np
import cv2
import logging
from config import settings
from .mediapipe_models import face_mesh
from .utils import ensure_uint8_image

logger = logging.getLogger(__name__)

# Index landmark mata dari MediaPipe FaceMesh (468 points)
# Urutan: p1 (horizontal outer), p2 (top inner), p3 (top outer),
#         p4 (horizontal inner), p5 (bottom outer), p6 (bottom inner)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]


def _euclidean_dist(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p1 - p2))


def _eye_aspect_ratio(pts: np.ndarray) -> float:
    """
    pts: array shape (6, 2) -> [p1..p6] (x,y)

    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    p1, p2, p3, p4, p5, p6 = pts

    vertical_1 = _euclidean_dist(p2, p6)
    vertical_2 = _euclidean_dist(p3, p5)
    horizontal = _euclidean_dist(p1, p4)

    # Avoid division by (near) zero
    EPS = 1e-6
    if horizontal <= EPS:
        return 0.0

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

    # Clamp to reasonable range [0.0, 1.0] to avoid pathological values from noisy landmarks
    if ear < 0.0:
        ear = 0.0
    if ear > 1.0:
        ear = 1.0

    return float(ear)


def analyze_eyes(frame: np.ndarray) -> Dict:
    """
    Deteksi mata terbuka/tutup menggunakan EAR dari MediaPipe FaceMesh.

    frame: BGR image (OpenCV)

    Return:
    {
        "left_open": bool,
        "right_open": bool,
        "both_open": bool,
        "ear_left": float,
        "ear_right": float,
        "error": Optional[str]
    }
    """
    h, w = frame.shape[:2]

    # BGR -> RGB untuk MediaPipe
    frame = ensure_uint8_image(frame)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return {
            "left_open": False,
            "right_open": False,
            "both_open": False,
            "ear_left": 0.0,
            "ear_right": 0.0,
            "error": "no_face_detected"
        }

    face_landmarks = results.multi_face_landmarks[0]

    # Ambil koordinat 2D untuk mata kiri
    try:
        left_pts = []
        for idx in LEFT_EYE_IDX:
            lm = face_landmarks.landmark[idx]
            x = lm.x * w
            y = lm.y * h
            left_pts.append([x, y])
        left_pts = np.array(left_pts, dtype=np.float32)

        ear_left = _eye_aspect_ratio(left_pts)
    except Exception:
        return {
            "left_open": False,
            "right_open": False,
            "both_open": False,
            "ear_left": 0.0,
            "ear_right": 0.0,
            "error": "left_eye_landmark_error"
        }

    # Ambil koordinat 2D untuk mata kanan
    try:
        right_pts = []
        for idx in RIGHT_EYE_IDX:
            lm = face_landmarks.landmark[idx]
            x = lm.x * w
            y = lm.y * h
            right_pts.append([x, y])
        right_pts = np.array(right_pts, dtype=np.float32)

        ear_right = _eye_aspect_ratio(right_pts)
    except Exception:
        return {
            "left_open": False,
            "right_open": False,
            "both_open": False,
            "ear_left": float(ear_left),
            "ear_right": 0.0,
            "error": "right_eye_landmark_error"
        }

    # Threshold EAR dari config
    EAR_THRESHOLD = settings.EAR_THRESHOLD

    left_open = ear_left > EAR_THRESHOLD
    right_open = ear_right > EAR_THRESHOLD
    both_open = left_open and right_open

    return {
        "left_open": bool(left_open),
        "right_open": bool(right_open),
        "both_open": bool(both_open),
        "ear_left": float(ear_left),
        "ear_right": float(ear_right),
        "error": None
    }
