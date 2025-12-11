# app.py

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
import numpy as np
import cv2
import tempfile
import os
import logging
import uuid
from pathlib import Path

from config import settings
from services.logger import setup_logger
from services.pose import analyze_pose
from services.eyes import analyze_eyes
from services.anti_spoof import check_liveness
from services.anti_spoof_rule import check_liveness_video
from services.recognition import recognize_face_pair
from services.rate_limit import get_rate_limiter
from services.response_models import (
    HealthCheckResponse, 
    ErrorResponseModel,
    LivenessCheckResponse,
    EyeAnalysisResponse
)
from services.metrics import get_metrics_collector
import time

# Setup logging
logger = setup_logger(__name__)

# Initialize FastAPI app with OpenAPI documentation
app = FastAPI(
    title="Face Recognition Microservice",
    version="2.0.0",
    description="""
Face verification microservice with anti-spoofing, liveness detection, and face recognition.

## Features

- **Anti-Spoofing**: Detect if live person or spoof/replay attempt
- **Liveness Detection**: Verify person is actually present during verification
- **Face Recognition**: Compare faces using deep learning embeddings
- **Eye Detection**: Verify eyes are open during verification
- **Performance Metrics**: Real-time monitoring and analytics

## Quick Start

1. Upload live image and reference image to `/face/verify`
2. Service verifies:
   - Is the live image a real person (not spoof)?
   - Are eyes open?
   - Does live person match reference image?

## Response Codes

- `200 OK`: Verification completed (check 'success' field in response)
- `400 Bad Request`: Invalid files or parameters
- `413 Payload Too Large`: File exceeds size limit
- `429 Too Many Requests`: Rate limit exceeded
- `500 Internal Server Error`: Service error
""",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# ========== SECURITY MIDDLEWARE ==========

# 1. CORS Configuration
cors_origins = [origin.strip() for origin in settings.CORS_ORIGINS.split(",")]
logger.info(f"CORS Origins configured: {cors_origins}")

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["Content-Type"],
    max_age=3600,
)

# 2. Trusted Hosts
allowed_hosts = [host.strip() for host in settings.ALLOWED_HOSTS.split(",")]
logger.info(f"Allowed hosts: {allowed_hosts}")

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=allowed_hosts
)

# 3. Security Headers Middleware
@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["Content-Security-Policy"] = "default-src 'self'"
    return response

# 4. Rate Limiting Middleware
@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """Apply rate limiting based on client IP"""
    # Get client IP
    client_ip = request.client.host if request.client else "unknown"

    # Don't apply if disabled
    limiter = get_rate_limiter()
    if not settings.RATE_LIMIT_ENABLED:
        # Execute request and attach default rate-limit headers
        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(settings.RATE_LIMIT_REQUESTS_PER_MINUTE)
        response.headers["X-RateLimit-Remaining"] = str(settings.RATE_LIMIT_REQUESTS_PER_MINUTE)
        return response

    # Check rate limit
    allowed, info = limiter.is_allowed(client_ip)

    # If rate limited, return 429 with headers
    if not allowed:
        logger.warning(f"Rate limit exceeded for {client_ip}: {info}")
        return JSONResponse(
            status_code=429,
            content={
                "error": "Too Many Requests",
                "error_code": "RATE_LIMIT_EXCEEDED",
                "details": {
                    "limit": info.get("limit"),
                    "window_seconds": info.get("window_seconds"),
                    "reset_in_seconds": info.get("reset_in_seconds")
                }
            },
            headers={
                "X-RateLimit-Limit": str(info.get("limit")),
                "X-RateLimit-Remaining": str(info.get("remaining_requests")),
                "X-RateLimit-Reset": str(int(info.get("reset_in_seconds", 0)))
            }
        )

    # For allowed requests, run handler and attach rate-limit info
    response = await call_next(request)
    response.headers["X-RateLimit-Limit"] = str(info.get("limit"))
    response.headers["X-RateLimit-Remaining"] = str(info.get("remaining_requests"))

    return response

# 5. Metrics Middleware
@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    """Track response times and errors for monitoring"""
    
    start_time = time.time()
    endpoint = request.url.path
    method = request.method
    
    try:
        response = await call_next(request)
        response_time_ms = (time.time() - start_time) * 1000
        
        # Record metrics
        metrics_collector = get_metrics_collector()
        metrics_collector.record_request(
            endpoint=endpoint,
            method=method,
            status_code=response.status_code,
            response_time_ms=response_time_ms
        )
        
        # Add response time header
        response.headers["X-Response-Time"] = f"{response_time_ms:.2f}ms"
        
        return response
    
    except Exception as e:
        response_time_ms = (time.time() - start_time) * 1000
        
        # Record error metric
        metrics_collector = get_metrics_collector()
        metrics_collector.record_request(
            endpoint=endpoint,
            method=method,
            status_code=500,
            response_time_ms=response_time_ms,
            error=str(type(e).__name__)
        )
        
        raise

# ========== UTILITY FUNCTIONS ==========

ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/png", "image/jpg"}
ALLOWED_VIDEO_MIMES = {"video/webm", "video/mp4"}


def load_image_to_frame(file_bytes: bytes):
    npimg = np.frombuffer(file_bytes, np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Cannot decode image")
    return frame


async def validate_image_file(file: UploadFile) -> bytes:
    """Validate and read image file"""
    
    # Check filename extension
    _, ext = os.path.splitext(file.filename)
    if ext.lower() not in {".jpg", ".jpeg", ".png"}:
        logger.warning(f"Invalid image extension: {ext} from {file.filename}")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image format: {ext}. Allowed: .jpg, .jpeg, .png"
        )
    
    # Check MIME type
    if file.content_type not in ALLOWED_IMAGE_MIMES:
        logger.warning(f"Invalid MIME type: {file.content_type} for {file.filename}")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid MIME type: {file.content_type}. Expected: image/jpeg or image/png"
        )
    
    # Read and validate file size
    contents = await file.read()
    file_size = len(contents)
    
    if file_size == 0:
        logger.warning(f"Empty file uploaded: {file.filename}")
        raise HTTPException(status_code=400, detail="File is empty")
    
    if file_size > settings.MAX_FILE_SIZE:
        logger.warning(f"File too large: {file_size} > {settings.MAX_FILE_SIZE}")
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {file_size} bytes (max: {settings.MAX_FILE_SIZE} bytes)"
        )
    
    # Reset file pointer
    await file.seek(0)
    return contents


async def validate_video_file(file: UploadFile) -> bytes:
    """Validate and read video file"""
    
    # Check filename extension
    _, ext = os.path.splitext(file.filename)
    if ext.lower() not in {".webm", ".mp4"}:
        logger.warning(f"Invalid video extension: {ext} from {file.filename}")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid video format: {ext}. Allowed: .webm, .mp4"
        )
    
    # Check MIME type
    if file.content_type not in ALLOWED_VIDEO_MIMES:
        logger.warning(f"Invalid video MIME type: {file.content_type}")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid MIME type: {file.content_type}. Expected: video/webm or video/mp4"
        )
    
    # Read and validate file size (allow 2x for video)
    contents = await file.read()
    file_size = len(contents)
    
    if file_size == 0:
        logger.warning(f"Empty video file: {file.filename}")
        raise HTTPException(status_code=400, detail="File is empty")
    
    max_video_size = settings.MAX_FILE_SIZE * 2
    if file_size > max_video_size:
        logger.warning(f"Video too large: {file_size} > {max_video_size}")
        raise HTTPException(
            status_code=413,
            detail=f"Video too large: {file_size} bytes (max: {max_video_size} bytes)"
        )
    
    await file.seek(0)
    return contents


# ========== HEALTH CHECK ENDPOINT ==========

@app.get("/health", tags=["System"], summary="Health check",
         description="""
Check if the Face Recognition Microservice is healthy and all components are operational.

**Component checks:**
- `onnx_model`: ONNX anti-spoofing model availability
- `mediapipe`: MediaPipe face detection models
- `logging`: Logging system and file I/O

**Response statuses:**
- `ok`: All components operational
- `degraded`: Service running with reduced functionality
- `error`: Critical component failed

**Example:**
```bash
curl http://localhost:8000/health
```

**Use this for:**
- Docker health checks
- Load balancer readiness checks
- Monitoring/alerting systems
- Manual service verification
""",
         response_model=HealthCheckResponse)
async def health_check():
    """Check service health status"""
    from datetime import datetime
    
    # Check ONNX model
    try:
        # Try to import and check
        from services.anti_spoof import _ORT_SESSION
        onnx_status = "ok" if _ORT_SESSION is not None else "error"
    except Exception as e:
        logger.error(f"ONNX model check failed: {e}")
        onnx_status = "error"
    
    # Check MediaPipe models
    try:
        from services.mediapipe_models import face_mesh, face_detection
        # Models loaded successfully if no exception
        mediapipe_status = "ok"
    except Exception as e:
        logger.error(f"MediaPipe check failed: {e}")
        mediapipe_status = "error"
    
    # Check logging
    try:
        log_dir = Path("logs")
        log_file = log_dir / "app.log"
        logging_status = "ok"
        log_exists = log_file.exists()
        
        # Try to write a test log
        test_logger = logging.getLogger("health_check")
        test_logger.debug("Health check test")
    except Exception as e:
        logger.error(f"Logging check failed: {e}")
        logging_status = "error"
        log_exists = False
    
    # Determine overall status
    if onnx_status == "ok" and mediapipe_status == "ok" and logging_status == "ok":
        overall_status = "ok"
    else:
        overall_status = "degraded"
    
    return {
        "status": overall_status,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "onnx_model": onnx_status,
        "mediapipe": mediapipe_status,
        "logging": logging_status,
        "log_file_exists": log_exists,
        "version": "2.0.0"
    }


@app.post("/face/verify", tags=["Verification"], summary="Verify face with liveness detection",
          description="""
Verify if a person in a live image matches a reference image with anti-spoofing and liveness checks.

**Verification Flow:**
1. **Anti-Spoofing Check** - Detect if image is spoofed/replayed (must pass)
2. **Liveness Detection** - Verify a real person is present (must pass)
3. **Eye Detection** - Confirm both eyes are open (must pass)
4. **Face Recognition** - Compare embeddings with reference (must pass)

**Request Parameters:**
- `live_image`: The image containing the person to verify (JPEG/PNG, max 5MB)
- `ref_image`: The reference/identity image to compare against (JPEG/PNG, max 5MB)

**Success Conditions:**
- Image passes all four checks
- Returns `"success": true`

**Failure Reasons:**
- `spoof_detected`: Anti-spoofing check failed
- `eyes_closed`: Eyes not both open
- `face_not_recognized`: Face doesn't match reference
- `eye_detection_error`: Could not detect eyes (retry)
- `face_embedding_error`: Could not create face embeddings

**Performance:**
- Average response time: 100-200ms
- Concurrent requests: Full support
- Rate limit: 100 requests/minute per IP

**Example:**
```bash
curl -X POST http://localhost:8000/face/verify \\
  -F "live_image=@person.jpg" \\
  -F "ref_image=@reference.jpg"
```
""")
async def verify_face(
    live_image: UploadFile = File(..., description="Live image (JPEG/PNG, max 5MB)"),
    ref_image: UploadFile = File(..., description="Reference image (JPEG/PNG, max 5MB)")
):
    """Verify face with liveness detection"""
    
    request_id = str(uuid.uuid4())[:8]
    logger.info(f"[{request_id}] /face/verify request started")
    
    # Validate input files
    try:
        live_bytes = await validate_image_file(live_image)
        ref_bytes = await validate_image_file(ref_image)
    except HTTPException as e:
        logger.warning(f"[{request_id}] File validation failed: {e.detail}")
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Unexpected file validation error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=400, detail=f"File validation error: {str(e)}")
    
    # Load images
    try:
        live_frame = load_image_to_frame(live_bytes)
        ref_frame = load_image_to_frame(ref_bytes)
    except Exception as e:
        logger.warning(f"[{request_id}] Image decode failed: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Image decode error: {str(e)}")

    # 1. Anti-spoof check on live image
    try:
        liveness = check_liveness(live_frame)
        logger.debug(f"[{request_id}] Liveness check: {liveness}")
        
        if liveness["is_spoof"]:
            logger.warning(f"[{request_id}] Spoof detected")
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
    except Exception as e:
        logger.error(f"[{request_id}] Liveness check failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Liveness check failed")

    # 2. Eye detection on live image
    try:
        eyes = analyze_eyes(live_frame)
        logger.debug(f"[{request_id}] Eye detection: both_open={eyes['both_open']}")
        
        if not eyes["both_open"]:
            logger.warning(f"[{request_id}] Eyes not both open")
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
    except Exception as e:
        logger.error(f"[{request_id}] Eye detection failed: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=200,
            content={
                "success": False,
                "reason": "eye_detection_error",
                "details": {
                    "error": str(e)
                }
            }
        )

    # 3. Face recognition: live vs ref
    try:
        recog = recognize_face_pair(live_frame, ref_frame)
        logger.debug(f"[{request_id}] Face recognition: matched={recog['matched']}, distance={recog.get('distance')}")

        # Check for embedding errors
        if "error" in recog:
            logger.warning(f"[{request_id}] Face embedding error: {recog['error']}")
            return JSONResponse(
                status_code=200,
                content={
                    "success": False,
                    "reason": "face_embedding_error",
                    "details": {
                        "liveness": liveness,
                        "eyes": eyes,
                        "face_match": recog
                    }
                }
            )

        if not recog["matched"]:
            logger.warning(f"[{request_id}] Face not recognized")
            return JSONResponse(
                status_code=200,
                content={
                    "success": False,
                    "reason": "face_not_recognized",
                    "details": {
                        "liveness": liveness,
                        "eyes": eyes,
                        "face_match": recog
                    }
                }
            )
    except Exception as e:
        logger.error(f"[{request_id}] Face recognition failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Face recognition failed")

    # All checks passed
    logger.info(f"[{request_id}] [OK] Verification successful")
    return JSONResponse(
        status_code=200,
        content={
            "success": True,
            "reason": None,
            "details": {
                "liveness": liveness,
                "eyes": eyes
            },
            "face_match": recog
        }
    )

@app.post("/face/verify-video", tags=["Verification"], summary="Verify face in video with liveness",
          description="""
Verify if a person in a video matches a reference image with advanced liveness detection.

**Video Verification Features:**
- Extracts ~10 frames from video automatically
- Analyzes multiple frames for liveness detection
- Detects motion and head movements
- Checks image sharpness
- Compares face against reference

**Verification Flow:**
1. **Video Analysis** - Extract and validate frames
2. **Motion Detection** - Check for natural movement
3. **Liveness Check** - Multi-frame liveness scoring
4. **Eye Detection** - Verify eyes open on middle frame
5. **Face Recognition** - Compare with reference image

**Request Parameters:**
- `video`: Video file containing person (WebM/MP4, max 10MB, 5-30 seconds recommended)
- `ref_image`: Reference/identity image to compare against (JPEG/PNG, max 5MB)

**Recommended Video Properties:**
- Duration: 5-30 seconds (optimal: 10-15s)
- Resolution: 720p or higher
- Format: MP4 or WebM
- Lighting: Good and consistent
- Face visibility: Front-facing, clear

**Response Includes:**
- `success`: bool - Verification passed
- `liveness`: Liveness detection results across all frames
- `details.eyes`: Eye detection on primary frame
- `face_match`: Face recognition score and distance

**Performance:**
- Average response time: 2-5 seconds (depends on video length)
- Concurrent requests: Full support
- Rate limit: 100 requests/minute per IP

**Example:**
```bash
curl -X POST http://localhost:8000/face/verify-video \\
  -F "video=@person_video.mp4" \\
  -F "ref_image=@reference.jpg"
```
""")
async def verify_face_video(
    video: UploadFile = File(..., description="Video file (WebM/MP4, max 10MB)"),
    ref_image: UploadFile = File(..., description="Reference image (JPEG/PNG, max 5MB)")
):
    """Verify face in video with advanced liveness detection"""
    
    request_id = str(uuid.uuid4())[:8]
    logger.info(f"[{request_id}] /face/verify-video request started")
    
    # Validate files
    try:
        video_bytes = await validate_video_file(video)
        ref_bytes = await validate_image_file(ref_image)
    except HTTPException as e:
        logger.warning(f"[{request_id}] File validation failed: {e.detail}")
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Unexpected file validation error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=400, detail=f"File validation error: {str(e)}")
    
    # Save video to temporary file
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
            tmp.write(video_bytes)
            video_path = tmp.name
        logger.debug(f"[{request_id}] Temp video saved to {video_path}")
    except Exception as e:
        logger.error(f"[{request_id}] Failed to save temp video: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to save video")
    
    # Load reference image
    try:
        ref_frame = load_image_to_frame(ref_bytes)
    except Exception as e:
        logger.warning(f"[{request_id}] Reference image decode failed")
        if os.path.exists(video_path):
            os.remove(video_path)
        raise HTTPException(status_code=400, detail=f"Reference image decode error: {str(e)}")

    # Extract frames from video
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"[{request_id}] Failed to open video")
            if os.path.exists(video_path):
                os.remove(video_path)
            raise HTTPException(status_code=400, detail="Failed to open video")

        frames = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        logger.debug(f"[{request_id}] Total frames in video: {total_frames}")

        # Sample ~10 frames evenly distributed
        num_samples = 10
        if total_frames > 0:
            step = max(total_frames // num_samples, 1)
            idxs = list(range(0, total_frames, step))[:num_samples]
        else:
            idxs = list(range(0, num_samples))

        frame_index = 0
        sample_index_set = set(idxs)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_index in sample_index_set:
                frames.append(frame)

            frame_index += 1

        cap.release()
        logger.debug(f"[{request_id}] Extracted {len(frames)} frames from video")
        
        if os.path.exists(video_path):
            os.remove(video_path)
        
        if not frames:
            logger.warning(f"[{request_id}] No valid frames extracted from video")
            raise HTTPException(status_code=400, detail="Video contains no valid frames")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Frame extraction failed: {str(e)}", exc_info=True)
        if os.path.exists(video_path):
            os.remove(video_path)
        raise HTTPException(status_code=500, detail="Frame extraction failed")

    # 1. Liveness check across multiple frames
    try:
        liveness = check_liveness_video(frames)
        logger.debug(f"[{request_id}] Video liveness check: {liveness}")

        if liveness["is_spoof"]:
            logger.warning(f"[{request_id}] Spoof detected in video")
            return JSONResponse(
                status_code=200,
                content={
                    "success": False,
                    "reason": "spoof_detected",
                    "liveness": liveness
                }
            )
    except Exception as e:
        logger.error(f"[{request_id}] Video liveness check failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Video liveness check failed")

    # Use middle frame for other checks
    live_frame = frames[len(frames) // 2]

    # 2. Eye detection
    try:
        eyes = analyze_eyes(live_frame)
        logger.debug(f"[{request_id}] Eye detection: both_open={eyes['both_open']}")

        if not eyes["both_open"]:
            logger.warning(f"[{request_id}] Eyes not both open in video")
            return JSONResponse(
                status_code=200,
                content={
                    "success": False,
                    "reason": "eyes_closed",
                    "details": {
                        "eyes": eyes,
                        "liveness": liveness
                    }
                }
            )
    except Exception as e:
        logger.error(f"[{request_id}] Eye detection failed: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=200,
            content={
                "success": False,
                "reason": "eye_detection_error",
                "details": {
                    "error": str(e),
                    "liveness": liveness
                }
            }
        )

    # 3. Face recognition
    try:
        recog = recognize_face_pair(live_frame, ref_frame)
        logger.debug(f"[{request_id}] Face recognition: matched={recog['matched']}")

        if "error" in recog:
            logger.warning(f"[{request_id}] Face embedding error: {recog['error']}")
            return JSONResponse(
                status_code=200,
                content={
                    "success": False,
                    "reason": "face_embedding_error",
                    "details": {
                        "eyes": eyes,
                        "liveness": liveness,
                        "face_match": recog
                    }
                }
            )

        if not recog.get("matched"):
            logger.warning(f"[{request_id}] Face not recognized in video")
            return JSONResponse(
                status_code=200,
                content={
                    "success": False,
                    "reason": "face_not_recognized",
                    "details": {
                        "eyes": eyes,
                        "liveness": liveness,
                        "face_match": recog
                    }
                }
            )

        logger.info(f"[{request_id}] [OK] Verification successful")
    except Exception as e:
        logger.error(f"[{request_id}] Face recognition failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Face recognition failed")

    # All checks passed
    logger.info(f"[{request_id}] [OK] Video verification successful")
    return JSONResponse(
        status_code=200,
        content={
            "success": True,
            "reason": None,
            "liveness": liveness,
            "details": {
                "eyes": eyes
            },
            "face_match": recog
        }
    )


@app.get("/metrics", tags=["System"], summary="Get service metrics", 
          description="""
Get real-time service performance metrics including:
- Request counts (total, success, failed)
- Response time statistics (avg, min, max)
- Per-endpoint performance
- Error frequency tracking

**Example usage:**
```bash
curl http://localhost:8000/metrics | jq '.success_rate'
```

**Metrics include:**
- `requests_total`: Total requests processed
- `requests_successful`: Successful requests (2xx)
- `requests_failed`: Failed requests (non-2xx)
- `success_rate`: Percentage of successful requests (0-100)
- `avg_response_time_ms`: Average response time
- `min_response_time_ms`: Minimum response time
- `max_response_time_ms`: Maximum response time
- `endpoints`: Per-endpoint breakdown
- `error_counts`: Error frequency by type
""")
async def get_metrics():
    """Get service performance metrics"""
    metrics_collector = get_metrics_collector()
    return metrics_collector.get_metrics()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
