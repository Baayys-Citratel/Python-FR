# services/pose.py

from typing import Dict
import numpy as np
import cv2
import math
import mediapipe as mp

# Inisialisasi FaceMesh sekali di level module (lebih efisien)
_mp_face_mesh = mp.solutions.face_mesh
_FACE_MESH = _mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.5
)


def _rotation_matrix_to_euler_angles(R: np.ndarray):
    """
    Konversi rotation matrix ke euler angles (rad).
    Urutan yang dipakai: x(pitch), y(yaw), z(roll).
    """
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6

    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0

    return x, y, z  # pitch, yaw, roll (rad)


def analyze_pose(frame: np.ndarray) -> Dict:
    """
    Analisa pose kepala (yaw, pitch, roll) menggunakan:
    - MediaPipe FaceMesh untuk landmark 2D
    - OpenCV solvePnP untuk estimasi pose 3D

    frame: BGR image (OpenCV)

    Return (satuan derajat):
    {
        "yaw": float,
        "pitch": float,
        "roll": float,
        "frontal": bool,
        "error": Optional[str]
    }
    """
    h, w = frame.shape[:2]

    # BGR -> RGB untuk MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = _FACE_MESH.process(rgb)

    if not results.multi_face_landmarks:
        # Tidak ada wajah
        return {
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "frontal": False,
            "error": "no_face_detected"
        }

    # Ambil wajah pertama
    face_landmarks = results.multi_face_landmarks[0]

    # Index landmark FaceMesh yang umum dipakai (468 points):
    # - 1 / 4 / 197 ~ nose tip (di sini pakai 1)
    # - 152         ~ chin
    # - 33          ~ left eye outer corner
    # - 263         ~ right eye outer corner
    # - 61          ~ left mouth corner
    # - 291         ~ right mouth corner
    idx_nose_tip = 1
    idx_chin = 152
    idx_left_eye = 33
    idx_right_eye = 263
    idx_left_mouth = 61
    idx_right_mouth = 291

    image_points = []
    for idx in [idx_nose_tip, idx_chin, idx_left_eye, idx_right_eye, idx_left_mouth, idx_right_mouth]:
        lm = face_landmarks.landmark[idx]
        x = lm.x * w
        y = lm.y * h
        image_points.append((x, y))

    image_points = np.array(image_points, dtype=np.float64)

    # 3D model points (approx) dalam satuan mm (relative)
    # Angka-angka ini diambil dari model kepala umum (bisa disesuaikan)
    model_points = np.array([
        (0.0, 0.0, 0.0),            # Nose tip
        (0.0, -63.6, -12.5),        # Chin
        (-43.3, 32.7, -26.0),       # Left eye left corner
        (43.3, 32.7, -26.0),        # Right eye right corner
        (-28.9, -28.9, -24.1),      # Left mouth corner
        (28.9, -28.9, -24.1)        # Right mouth corner
    ], dtype=np.float64)

    # Kamera matrix (asumsi focal length ≈ lebar gambar)
    focal_length = w
    center = (w / 2.0, h / 2.0)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    # Asumsi tanpa distorsi lensa
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    try:
        success, rotation_vec, translation_vec = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
    except cv2.error:
        return {
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "frontal": False,
            "error": "solvePnP_failed"
        }

    if not success:
        return {
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "frontal": False,
            "error": "solvePnP_not_success"
        }

    # Konversi rotation vector -> rotation matrix
    R, _ = cv2.Rodrigues(rotation_vec)

    # Dapatkan euler angles (rad)
    pitch_rad, yaw_rad, roll_rad = _rotation_matrix_to_euler_angles(R)

    # Konversi ke derajat
    pitch = math.degrees(pitch_rad)
    yaw = math.degrees(yaw_rad)
    roll = math.degrees(roll_rad)

    # Definisikan batas frontal (bisa Anda tuning)
    YAW_THRESHOLD = 15.0    # kiri-kanan
    PITCH_THRESHOLD = 15.0  # atas-bawah
    ROLL_THRESHOLD = 10.0   # miring kiri/kanan (tilt)

    is_frontal = (
        abs(yaw) <= YAW_THRESHOLD and
        abs(pitch) <= PITCH_THRESHOLD and
        abs(roll) <= ROLL_THRESHOLD
    )

    return {
        "yaw": float(yaw),
        "pitch": float(pitch),
        "roll": float(roll),
        "frontal": bool(is_frontal),
        # optional, bisa diabaikan kalau tidak perlu
        "error": None
    }
