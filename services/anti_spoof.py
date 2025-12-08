# services/anti_spoof.py

from typing import Dict
import numpy as np
import cv2
import mediapipe as mp
import onnxruntime as ort
import os

# =========================
# 1. FACE DETECTION (MediaPipe)
# =========================

_mp_face_detection = mp.solutions.face_detection
_FACE_DET = _mp_face_detection.FaceDetection(
    model_selection=0,               # 0: jarak dekat, 1: jarak jauh
    min_detection_confidence=0.5
)

# =========================
# 2. LOAD ONNX MODEL (AMAN)
# =========================

_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),  # ke root project python
    "models",
    "anti_spoof_model.onnx"
)

_ORT_SESSION = None
_MODEL_LOAD_ERROR = None

if os.path.exists(_MODEL_PATH):
    try:
        _ORT_SESSION = ort.InferenceSession(
            _MODEL_PATH,
            providers=["CPUExecutionProvider"]
        )
    except Exception as e:
        # Simpan error, tapi jangan bikin import gagal
        _MODEL_LOAD_ERROR = str(e)
else:
    _MODEL_LOAD_ERROR = "model_file_not_found"


def _get_face_crop(frame_bgr: np.ndarray, target_size: int = 128) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    results = _FACE_DET.process(rgb)
    if not results.detections:
        raise ValueError("no_face_detected")

    detection = results.detections[0]
    bbox = detection.location_data.relative_bounding_box

    x_min = int(bbox.xmin * w)
    y_min = int(bbox.ymin * h)
    width = int(bbox.width * w)
    height = int(bbox.height * h)

    pad = int(0.1 * max(width, height))
    x_min = max(x_min - pad, 0)
    y_min = max(y_min - pad, 0)
    x_max = min(x_min + width + 2 * pad, w)
    y_max = min(y_min + height + 2 * pad, h)

    if x_max <= x_min or y_max <= y_min:
        raise ValueError("invalid_bbox")

    face_crop = frame_bgr[y_min:y_max, x_min:x_max]

    if face_crop.size == 0:
        raise ValueError("empty_face_crop")

    face_resized = cv2.resize(face_crop, (target_size, target_size))

    return face_resized


def _preprocess_for_onnx(face_bgr: np.ndarray) -> np.ndarray:
    img = face_bgr.astype("float32")          # 0–255
    img_chw = np.transpose(img, (2, 0, 1))
    return np.expand_dims(img_chw, axis=0)


def check_liveness(frame: np.ndarray) -> Dict:
    """
    Jika model ONNX belum tersedia / error:
      - DEV MODE: anggap always real (is_spoof=False) supaya pipeline tetap bisa dites.
      - Production: sebaiknya anggap spoof (is_spoof=True).
    Di sini saya set DEV MODE (aman untuk development, TIDAK aman untuk produksi).
    """

    # === DEV MODE: kalau model tidak bisa diload, jangan crash ===
    if _ORT_SESSION is None:
        # Anda bisa ganti ini ke is_spoof=True kalau mau super strict.
        return {
            "liveness_score": 1.0,      # seolah-olah sangat real
            "is_spoof": False,          # tidak dianggap spoof
            "error": _MODEL_LOAD_ERROR  # info kenapa model tidak dipakai
        }

    try:
        face_crop = _get_face_crop(frame)
    except ValueError as e:
        return {
            "liveness_score": 0.0,
            "is_spoof": True,
            "error": str(e)
        }

    input_tensor = _preprocess_for_onnx(face_crop)

    input_name = _ORT_SESSION.get_inputs()[0].name
    outputs = _ORT_SESSION.run(None, {input_name: input_tensor})

    raw_output = outputs[0]

    # contoh handling output (1,1) atau (1,2)
    if raw_output.ndim == 2 and raw_output.shape[1] == 1:
        real_score = float(raw_output[0, 0])
    elif raw_output.ndim == 2 and raw_output.shape[1] == 2:
        logits = raw_output[0]
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        real_score = float(probs[1])  # index 1 = real
    else:
        return {
            "liveness_score": 0.0,
            "is_spoof": True,
            "error": f"unexpected_output_shape_{raw_output.shape}"
        }

    THRESHOLD_REAL = 0.5
    is_spoof = real_score < THRESHOLD_REAL

    return {
        "liveness_score": real_score,
        "is_spoof": bool(is_spoof),
        "error": None
    }
