# services/anti_spoof_rule.py

from typing import Dict, List
import numpy as np
import cv2
import logging
from config import settings
from .eyes import analyze_eyes  # pakai EAR yang sudah kamu buat

logger = logging.getLogger(__name__)


def _frame_diff_score(frames_gray: List[np.ndarray]) -> float:
    """
    Hitung rata-rata perbedaan antar frame (L1).
    Semakin besar -> semakin banyak gerakan.
    """
    if len(frames_gray) < 2:
        return 0.0

    diffs = []
    for i in range(1, len(frames_gray)):
        diff = cv2.absdiff(frames_gray[i], frames_gray[i - 1])
        diffs.append(np.mean(diff))

    return float(np.mean(diffs)) if diffs else 0.0


def _laplacian_variance(frame_gray: np.ndarray) -> float:
    """
    Ukur ketajaman (sharpness). Bisa bantu bedakan layar vs wajah.
    """
    return float(cv2.Laplacian(frame_gray, cv2.CV_64F).var())


def _blink_score(frames: List[np.ndarray]) -> Dict:
    """
    Cek pola EAR dari beberapa frame: open -> closed -> open (blink).
    """
    ears = []
    for f in frames:
        eyes = analyze_eyes(f)
        if eyes["error"] is not None:
            ears.append(None)
        else:
            ears.append((eyes["ear_left"] + eyes["ear_right"]) / 2.0)

    # bersihkan None
    valid_ears = [e for e in ears if e is not None]
    if not valid_ears:
        return {
            "has_blink": False,
            "avg_ear": 0.0,
            "min_ear": 0.0,
            "max_ear": 0.0,
        }

    avg_ear = float(np.mean(valid_ears))
    min_ear = float(np.min(valid_ears))
    max_ear = float(np.max(valid_ears))

    # rule sederhana:
    # - max_ear cukup tinggi (mata terbuka)
    # - min_ear jauh lebih rendah (mata tertutup)
    has_blink = (max_ear - min_ear) > 0.08  # threshold beda EAR blink

    return {
        "has_blink": bool(has_blink),
        "avg_ear": avg_ear,
        "min_ear": min_ear,
        "max_ear": max_ear,
    }


def check_liveness_video(frames: List[np.ndarray]) -> Dict:
    """
    Rule based anti spoof dari video:
    - ada pergerakan antar frame
    - ada indikasi blink
    - frame cukup tajam
    """
    if not frames:
        return {
            "score": 0.0,
            "is_spoof": True,
            "reason": "no_frames"
        }

    # ubah ke gray untuk analisa gerakan & blur
    frames_gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]

    # 1. Gerakan / perubahan antar frame
    motion_score = _frame_diff_score(frames_gray)

    # 2. Ketajaman (ambil rata-rata variance)
    sharpness = float(np.mean([_laplacian_variance(g) for g in frames_gray]))

    # 3. Blink detection
    blink_info = _blink_score(frames)

    # ---- RULES ----
    # ini angka contoh, nanti bisa kamu tuning di lapangan

    # Config-based thresholds
    MOTION_MIN = settings.MOTION_MIN
    SHARPNESS_MIN = settings.SHARPNESS_MIN
    LIVENESS_THRESHOLD = settings.LIVENESS_THRESHOLD

    # Skor dasar 0..1
    score = 0.0
    reasons = []

    try:
        # Gerakan
        if motion_score >= MOTION_MIN:
            score += 0.4
            logger.debug(f"Motion check passed: {motion_score:.2f} >= {MOTION_MIN}")
        else:
            reasons.append("low_motion")
            logger.debug(f"Motion check failed: {motion_score:.2f} < {MOTION_MIN}")

        # Blink
        if blink_info["has_blink"]:
            score += 0.4
            logger.debug(f"Blink detected - EAR range: {blink_info['min_ear']:.3f}-{blink_info['max_ear']:.3f}")
        else:
            reasons.append("no_blink")
            logger.debug(f"No blink detected")

        # Sharpness
        if sharpness >= SHARPNESS_MIN:
            score += 0.2
            logger.debug(f"Sharpness check passed: {sharpness:.2f} >= {SHARPNESS_MIN}")
        else:
            reasons.append("low_sharpness")
            logger.debug(f"Sharpness check failed: {sharpness:.2f} < {SHARPNESS_MIN}")
    except Exception as e:
        logger.error(f"Error in liveness rule evaluation: {str(e)}")
        return {
            "score": 0.0,
            "is_spoof": True,
            "reason": f"error: {str(e)}",
            "motion_score": motion_score,
            "sharpness": sharpness,
            "blink": blink_info,
            "threshold": LIVENESS_THRESHOLD,
            "error": str(e)
        }

    # Kalau tidak ada alasan, berarti aman
    reason_str = ",".join(reasons) if reasons else "ok"

    # threshold liveness score
    # misal: <0.5 kita anggap spoof
    is_spoof = score < LIVENESS_THRESHOLD

    return {
        "score": score,
        "is_spoof": bool(is_spoof),
        "reason": reason_str,
        "motion_score": motion_score,
        "sharpness": sharpness,
        "blink": blink_info,
        "threshold": LIVENESS_THRESHOLD
    }
