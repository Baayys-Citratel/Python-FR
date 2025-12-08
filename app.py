# app.py

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import numpy as np
import cv2

from services.pose import analyze_pose
from services.eyes import analyze_eyes
from services.anti_spoof import check_liveness
from services.recognition import recognize_face_pair

app = FastAPI()

def load_image_to_frame(file_bytes: bytes):
    npimg = np.frombuffer(file_bytes, np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Cannot decode image")
    return frame

@app.post("/face/verify")
async def verify_face(
    live_image: UploadFile = File(...),
    ref_image: UploadFile = File(...)
):
    # baca live image
    try:
        live_bytes = await live_image.read()
        live_frame = load_image_to_frame(live_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Live image tidak valid: {str(e)}")

    # baca reference image
    try:
        ref_bytes = await ref_image.read()
        ref_frame = load_image_to_frame(ref_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Reference image tidak valid: {str(e)}")

    # 1. Anti-spoof hanya di live image
    liveness = check_liveness(live_frame)
    if liveness["is_spoof"]:
        return JSONResponse(
            status_code=200,
            content={
                "success": False,
                "reason": "spoof_detected",
                "details": {
                    "liveness": liveness
                }
            }
        )

    # 2. Pose hanya di live image
    # pose = analyze_pose(live_frame)
    # if not pose["frontal"]:
    #     return JSONResponse(
    #         status_code=200,
    #         content={
    #             "success": False,
    #             "reason": "not_frontal",
    #             "details": {
    #                 "pose": pose
    #             }
    #         }
    #     )

    # 3. Eyes hanya di live image
    eyes = analyze_eyes(live_frame)
    if not eyes["both_open"]:
        return JSONResponse(
            status_code=200,
            content={
                "success": False,
                "reason": "eyes_closed",
                "details": {
                    "eyes": eyes
                }
            }
        )

    # 4. Face recognition: live vs ref
    recog = recognize_face_pair(live_frame, ref_frame)

    # Kalau ada error di embedding (misalnya tidak ada wajah)
    if "error" in recog:
        return JSONResponse(
            status_code = 200,
            content = {
                "success": False,
                "reason": "face_embedding_error",
                "details": {
                    "liveness": liveness,
                    # "pose": pose,
                    "eyes": eyes,
                    "face_match": recog
                }
            }
        )

    if not recog["matched"]:
        return JSONResponse(
            status_code = 200,
            content = {
                "success": False,
                "reason": "face_not_recognized",
                "details": {
                    "liveness": liveness,
                    # "pose": pose,
                    "eyes": eyes,
                    "face_match": recog
                }
            }
        )

    # Semua OK
    return JSONResponse(
        status_code=200,
        content={
            "success": True,
            "reason": None,
            "details": {
                "liveness": liveness,
                # "pose": pose,
                "eyes": eyes
            },
            "face_match": recog
        }
    )
