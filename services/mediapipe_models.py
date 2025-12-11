"""
Consolidated MediaPipe models for shared use
Initializes face mesh and face detection once to save memory
"""

import mediapipe as mp
import logging

logger = logging.getLogger(__name__)

logger.info("Initializing shared MediaPipe models...")

# Shared face mesh instance (used by eyes.py and pose.py)
_mp_face_mesh = mp.solutions.face_mesh
face_mesh = _mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.5
)
logger.info("[OK] Face mesh model loaded (shared instance)")

# Shared face detection instance (used by anti_spoof.py)
_mp_face_detection = mp.solutions.face_detection
face_detection = _mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)
logger.info("[OK] Face detection model loaded (shared instance)")

logger.info("[OK] MediaPipe initialization complete - Memory optimized!")
