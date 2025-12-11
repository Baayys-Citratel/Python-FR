from typing import Dict
import numpy as np
import cv2
import logging
import face_recognition
from config import settings

logger = logging.getLogger(__name__)


def _get_face_embedding(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Ambil 1 embedding wajah dari sebuah frame BGR (OpenCV).
    Jika tidak ada wajah / lebih dari satu, akan raise ValueError.
    """
    # OpenCV -> BGR, face_recognition butuh RGB
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # Deteksi lokasi wajah (bisa ganti model='cnn' kalau ada GPU)
    boxes = face_recognition.face_locations(frame_rgb, model="hog")
    if len(boxes) == 0:
        raise ValueError("Tidak ditemukan wajah pada gambar.")
    if len(boxes) > 1:
        raise ValueError("Ditemukan lebih dari satu wajah pada gambar.")

    # Ambil embedding (128-dim vector)
    encodings = face_recognition.face_encodings(frame_rgb, boxes)

    if len(encodings) == 0:
        raise ValueError("Gagal mengekstrak embedding wajah.")

    return encodings[0]  # numpy.ndarray shape (128,)


def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Hitung cosine similarity antara dua vector.
    Nilai antara -1 s/d 1 (semakin mendekati 1 = semakin mirip).
    """
    v1 = vec1.astype("float32")
    v2 = vec2.astype("float32")

    # Normalisasi dulu supaya lebih stabil
    norm1 = float(np.linalg.norm(v1))
    norm2 = float(np.linalg.norm(v2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0

    v1 /= norm1
    v2 /= norm2

    dot = float(np.dot(v1, v2))
    return dot


def _euclidean_distance(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Hitung Euclidean distance antara dua embedding.
    Nilai >= 0 (semakin kecil = semakin mirip).
    """
    v1 = vec1.astype("float32")
    v2 = vec2.astype("float32")
    return float(np.linalg.norm(v1 - v2))


def recognize_face_pair(live_frame: np.ndarray, ref_frame: np.ndarray) -> Dict:
    """
    Bandingkan live_frame dengan ref_frame menggunakan face_recognition:
    - Ambil embedding dari live_frame dan ref_frame
    - Hitung Euclidean distance (utama) dan cosine similarity (info)
    - Tentukan matched berdasarkan threshold distance
    """

    try:
        live_emb = _get_face_embedding(live_frame)
    except ValueError as e:
        return {
            "matched": False,
            "similarity": 0.0,
            "distance": None,
            "error": f"Live image: {str(e)}"
        }

    try:
        ref_emb = _get_face_embedding(ref_frame)
    except ValueError as e:
        return {
            "matched": False,
            "similarity": 0.0,
            "distance": None,
            "error": f"Reference image: {str(e)}"
        }

    # Euclidean distance (utama)
    distance = _euclidean_distance(live_emb, ref_emb)

    # Cosine hanya info tambahan (bukan dasar keputusan)
    cosine_sim = _cosine_similarity(live_emb, ref_emb)

    # Threshold distance dari config
    THRESHOLD_DIST = settings.THRESHOLD_DIST
    matched = distance <= THRESHOLD_DIST

    logger.debug(f"Face recognition - distance: {distance:.4f}, threshold: {THRESHOLD_DIST}, matched: {matched}")

    return {
        "matched": matched,
        "similarity": float(cosine_sim),    # info saja
        "distance": float(distance),        # ini yang dipakai untuk decision
        "threshold_distance": THRESHOLD_DIST
    }
