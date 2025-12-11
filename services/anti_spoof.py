# services/anti_spoof.py

from typing import Dict
import numpy as np
import cv2
import mediapipe as mp
import onnxruntime as ort
import os
import logging
from config import settings
from services.gpu_support import should_use_gpu, ONNXRuntimeGPUConfig

logger = logging.getLogger(__name__)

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
PROD_MODE = os.getenv("PROD_MODE", "false").lower() == "true"

if os.path.exists(_MODEL_PATH):
    try:
        # Determine if GPU should be used
        use_gpu = should_use_gpu(settings.USE_GPU)
        
        # Configure ONNX Runtime with GPU support if available
        gpu_config = ONNXRuntimeGPUConfig(use_gpu=use_gpu, device_id=settings.GPU_DEVICE_ID)
        session_options = gpu_config.get_session_options()
        providers = gpu_config.get_providers()
        
        if session_options:
            _ORT_SESSION = ort.InferenceSession(
                _MODEL_PATH,
                sess_options=session_options,
                providers=providers
            )
        else:
            _ORT_SESSION = ort.InferenceSession(
                _MODEL_PATH,
                providers=["CPUExecutionProvider"]
            )
        
        gpu_status = " (GPU accelerated)" if use_gpu and gpu_config.detector.is_gpu_available() else ""
        logger.info(f"[OK] ONNX anti-spoof model loaded successfully{gpu_status}")
    except Exception as e:
        _MODEL_LOAD_ERROR = str(e)
        logger.error(f"Failed to load ONNX model: {e}")
else:
    _MODEL_LOAD_ERROR = "model_file_not_found"
    logger.warning(f"ONNX model not found at: {_MODEL_PATH}")


from services.utils import ensure_uint8_image


def _get_face_crop(frame_bgr: np.ndarray, target_size: int = 128) -> np.ndarray:
    h, w = frame_bgr.shape[:2]

    # Normalize image dtype and range for MediaPipe
    frame_bgr = ensure_uint8_image(frame_bgr)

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
    Anti-spoofing check using ONNX model.
    
    Production mode: FAIL-SAFE (rejects if model unavailable)
    Development mode: FAIL-OPEN (accepts if model unavailable) with warning
    """

    # === FAIL-SAFE LOGIC ===
    if _ORT_SESSION is None:
        logger.warning(f"ONNX model not available: {_MODEL_LOAD_ERROR}")
        
        if PROD_MODE:
            # FAIL-SAFE: Reject in production if model unavailable
            logger.critical("[CRITICAL] PRODUCTION MODE: Anti-spoofing model unavailable - rejecting image")
            return {
                "liveness_score": 0.0,
                "is_spoof": True,
                "error": f"Model unavailable (production mode): {_MODEL_LOAD_ERROR}",
                "warning": "CRITICAL: Anti-spoofing unavailable"
            }
        else:
            # DEV MODE: Allow but warn
            logger.warning("[WARN] DEVELOPMENT MODE: Liveness check disabled (accepting all images)")
            return {
                "liveness_score": 1.0,
                "is_spoof": False,
                "error": _MODEL_LOAD_ERROR,
                "dev_warning": "Model not loaded - development mode only"
            }

    try:
        face_crop = _get_face_crop(frame)
    except ValueError as e:
        logger.warning(f"Face crop failed: {e}")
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
        logger.error(f"Unexpected ONNX output shape: {raw_output.shape}")
        return {
            "liveness_score": 0.0,
            "is_spoof": True,
            "error": f"unexpected_output_shape_{raw_output.shape}"
        }

    THRESHOLD_REAL = float(os.getenv("THRESHOLD_REAL", 0.5))
    is_spoof = real_score < THRESHOLD_REAL
    
    logger.info(f"Liveness check: score={real_score:.3f}, is_spoof={is_spoof}")

    return {
        "liveness_score": real_score,
        "is_spoof": bool(is_spoof),
        "error": None
    }
