# services/response_models.py
"""
Unified response models for API endpoints.
Using Pydantic for automatic validation and OpenAPI documentation.
"""

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from enum import Enum


class ErrorResponseModel(BaseModel):
    """Standard error response"""
    error: str = Field(..., description="Error message")
    error_code: str = Field(..., description="Error code for client handling")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")
    request_id: Optional[str] = Field(None, description="Request tracking ID")


class LivenessCheckResponse(BaseModel):
    """Liveness detection response"""
    liveness_score: float = Field(..., ge=0.0, le=1.0, description="Liveness score 0-1")
    is_spoof: bool = Field(..., description="True if spoofed, False if live")
    motion_score: Optional[float] = Field(None, description="Motion detection score")
    sharpness: Optional[float] = Field(None, description="Image sharpness score")
    reason: Optional[str] = Field(None, description="Reason for spoof detection")


class EyeAnalysisResponse(BaseModel):
    """Eye analysis response"""
    left_open: bool = Field(..., description="Left eye is open")
    right_open: bool = Field(..., description="Right eye is open")
    both_open: bool = Field(..., description="Both eyes open")
    ear_left: float = Field(..., description="Left eye aspect ratio")
    ear_right: float = Field(..., description="Right eye aspect ratio")
    error: Optional[str] = Field(None, description="Error if analysis failed")


class PoseAnalysisResponse(BaseModel):
    """Pose estimation response"""
    yaw: float = Field(..., description="Head rotation left-right (degrees)")
    pitch: float = Field(..., description="Head rotation up-down (degrees)")
    roll: float = Field(..., description="Head tilt (degrees)")
    frontal: bool = Field(..., description="Face is frontal")
    error: Optional[str] = Field(None, description="Error if analysis failed")


class FaceRecognitionResponse(BaseModel):
    """Face recognition comparison response"""
    matched: bool = Field(..., description="Faces match")
    distance: float = Field(..., ge=0.0, description="Euclidean distance between embeddings")
    similarity: float = Field(..., ge=-1.0, le=1.0, description="Cosine similarity (info only)")
    threshold_distance: float = Field(..., description="Threshold used for matching")
    error: Optional[str] = Field(None, description="Error if recognition failed")


class FaceVerifyResponse(BaseModel):
    """Complete face verification response"""
    verified: bool = Field(..., description="Overall verification result")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Overall confidence score")
    
    # Sub-results
    liveness: LivenessCheckResponse = Field(..., description="Liveness check result")
    eyes: EyeAnalysisResponse = Field(..., description="Eye analysis result")
    pose: PoseAnalysisResponse = Field(..., description="Pose analysis result")
    recognition: FaceRecognitionResponse = Field(..., description="Face recognition result")
    
    # Metadata
    request_id: str = Field(..., description="Request tracking ID")
    processing_time_ms: float = Field(..., ge=0, description="Total processing time in milliseconds")


class VideoFrameAnalysis(BaseModel):
    """Individual frame analysis in video"""
    frame_number: int = Field(..., ge=0, description="Frame index")
    liveness_score: float = Field(..., ge=0.0, le=1.0, description="Liveness score")
    is_spoof: bool = Field(..., description="Spoof detection result")
    motion_detected: bool = Field(..., description="Motion detected in frame")
    

class FaceVerifyVideoResponse(BaseModel):
    """Video face verification response"""
    verified: bool = Field(..., description="Overall verification result")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Overall confidence score")
    
    # Video-specific results
    frames_analyzed: int = Field(..., ge=0, description="Number of frames analyzed")
    liveness: Dict[str, Any] = Field(..., description="Liveness check result from frames")
    eyes: EyeAnalysisResponse = Field(..., description="Eye analysis result")
    pose: PoseAnalysisResponse = Field(..., description="Pose analysis result")
    recognition: FaceRecognitionResponse = Field(..., description="Face recognition result")
    
    # Metadata
    request_id: str = Field(..., description="Request tracking ID")
    processing_time_ms: float = Field(..., ge=0, description="Total processing time in milliseconds")


class HealthCheckResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service status (ok/degraded/error)")
    timestamp: str = Field(..., description="Health check timestamp")
    
    # Component status
    onnx_model: str = Field(..., description="ONNX model status (ok/error)")
    mediapipe: str = Field(..., description="MediaPipe models status (ok/error)")
    logging: str = Field(..., description="Logging system status (ok/error)")
    
    # System info
    log_file_exists: bool = Field(..., description="Log file accessible")
    version: str = Field(default="2.0.0", description="API version")
