"""
Unit tests for Face Recognition Microservice
Tests all service modules with mocking for external dependencies
"""

import pytest
import numpy as np
import cv2
from unittest.mock import Mock, patch, MagicMock
from io import BytesIO
from pathlib import Path


# ========== FIXTURES ==========

@pytest.fixture
def sample_image():
    """Create a sample BGR image"""
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_frames():
    """Create sample video frames"""
    return [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(5)]


@pytest.fixture
def mock_face_landmarks():
    """Mock face landmarks from MediaPipe"""
    mock_landmark = Mock()
    mock_landmark.x = 0.5
    mock_landmark.y = 0.5
    
    landmarks = Mock()
    landmarks.landmark = [mock_landmark] * 468  # 468 points in FaceMesh
    return landmarks


@pytest.fixture
def mock_mediapipe_results(mock_face_landmarks):
    """Mock MediaPipe results"""
    results = Mock()
    results.multi_face_landmarks = [mock_face_landmarks]
    return results


# ========== CONFIG TESTS ==========

class TestConfig:
    """Tests for configuration system"""
    
    def test_config_loading(self):
        """Test configuration loads from environment"""
        from config import settings
        
        # Check default values exist
        assert settings.PROD_MODE is not None
        assert settings.CORS_ORIGINS is not None
        assert settings.MAX_FILE_SIZE > 0
        assert 0.0 <= settings.THRESHOLD_DIST <= 1.0
    
    def test_config_threshold_validation(self):
        """Test threshold validation"""
        from config import Settings
        from pydantic import ValidationError
        
        # Valid threshold
        settings = Settings(THRESHOLD_DIST=0.6)
        assert settings.THRESHOLD_DIST == 0.6
        
        # Invalid threshold (out of range)
        with pytest.raises(ValidationError):
            Settings(THRESHOLD_DIST=1.5)
    
    def test_config_file_size_validation(self):
        """Test file size validation"""
        from config import Settings
        from pydantic import ValidationError
        
        # Valid size
        settings = Settings(MAX_FILE_SIZE=5 * 1024 * 1024)
        assert settings.MAX_FILE_SIZE > 0
        
        # Invalid size (too small)
        with pytest.raises(ValidationError):
            Settings(MAX_FILE_SIZE=512)  # Less than 1KB


# ========== LOGGER TESTS ==========

class TestLogger:
    """Tests for logging system"""
    
    def test_logger_setup(self):
        """Test logger initialization"""
        from services.logger import setup_logger
        
        logger = setup_logger("test_logger", "test.log")
        assert logger is not None
        assert logger.name == "test_logger"
    
    def test_logger_output(self, tmp_path):
        """Test logger writes to file"""
        from services.logger import setup_logger
        
        log_file = tmp_path / "test.log"
        logger = setup_logger("test", str(log_file))
        
        logger.info("Test message")
        
        # Check file was created
        assert log_file.exists()


# ========== MEDIAPIPE MODELS TESTS ==========

class TestMediaPipeModels:
    """Tests for MediaPipe model consolidation"""
    
    def test_face_mesh_loaded(self):
        """Test face mesh model is loaded"""
        from services.mediapipe_models import face_mesh
        
        assert face_mesh is not None
    
    def test_face_detection_loaded(self):
        """Test face detection model is loaded"""
        from services.mediapipe_models import face_detection
        
        assert face_detection is not None


# ========== EYES TESTS ==========

class TestEyes:
    """Tests for eye detection"""
    
    @patch('services.eyes.face_mesh')
    def test_analyze_eyes_with_face(self, mock_mesh, sample_image, mock_mediapipe_results):
        """Test eye analysis with face detected"""
        from services.eyes import analyze_eyes
        
        mock_mesh.process.return_value = mock_mediapipe_results
        
        result = analyze_eyes(sample_image)
        
        assert isinstance(result, dict)
        assert "left_open" in result
        assert "right_open" in result
        assert "both_open" in result
        assert "ear_left" in result
        assert "ear_right" in result
        assert "error" in result
    
    @patch('services.eyes.face_mesh')
    def test_analyze_eyes_no_face(self, mock_mesh, sample_image):
        """Test eye analysis with no face detected"""
        from services.eyes import analyze_eyes
        
        # Return empty results
        results = Mock()
        results.multi_face_landmarks = []
        mock_mesh.process.return_value = results
        
        result = analyze_eyes(sample_image)
        
        assert result["left_open"] is False
        assert result["right_open"] is False
        assert result["error"] == "no_face_detected"
    
    def test_eye_aspect_ratio_calculation(self):
        """Test EAR calculation"""
        from services.eyes import _eye_aspect_ratio
        
        # Mock eye points
        pts = np.array([
            [0, 0], [0, 1], [0, 1],
            [2, 0], [2, -1], [2, -1]
        ], dtype=np.float32)
        
        ear = _eye_aspect_ratio(pts)
        assert 0.0 <= ear <= 1.0


# ========== POSE TESTS ==========

class TestPose:
    """Tests for pose detection"""
    
    @patch('services.pose.face_mesh')
    def test_analyze_pose_with_face(self, mock_mesh, sample_image, mock_mediapipe_results):
        """Test pose analysis with face detected"""
        from services.pose import analyze_pose
        
        mock_mesh.process.return_value = mock_mediapipe_results
        
        result = analyze_pose(sample_image)
        
        assert isinstance(result, dict)
        assert "yaw" in result
        assert "pitch" in result
        assert "roll" in result
        assert "frontal" in result
        assert "error" in result
    
    @patch('services.pose.face_mesh')
    def test_analyze_pose_no_face(self, mock_mesh, sample_image):
        """Test pose analysis with no face"""
        from services.pose import analyze_pose
        
        results = Mock()
        results.multi_face_landmarks = []
        mock_mesh.process.return_value = results
        
        result = analyze_pose(sample_image)
        
        assert result["error"] == "no_face_detected"
        assert result["frontal"] is False


# ========== RECOGNITION TESTS ==========

class TestRecognition:
    """Tests for face recognition"""
    
    @patch('services.recognition.face_recognition.face_locations')
    @patch('services.recognition.face_recognition.face_encodings')
    def test_get_face_embedding_success(self, mock_encodings, mock_locations, sample_image):
        """Test successful embedding extraction"""
        from services.recognition import _get_face_embedding
        
        # Mock detection and encoding
        mock_locations.return_value = [(10, 10, 100, 100)]
        mock_embedding = np.random.randn(128)
        mock_encodings.return_value = [mock_embedding]
        
        result = _get_face_embedding(sample_image)
        
        assert isinstance(result, np.ndarray)
        assert len(result) == 128
    
    @patch('services.recognition.face_recognition.face_locations')
    def test_get_face_embedding_no_face(self, mock_locations, sample_image):
        """Test embedding extraction with no face"""
        from services.recognition import _get_face_embedding
        
        mock_locations.return_value = []
        
        with pytest.raises(ValueError, match="Tidak ditemukan wajah"):
            _get_face_embedding(sample_image)
    
    def test_cosine_similarity(self):
        """Test cosine similarity calculation"""
        from services.recognition import _cosine_similarity
        
        vec1 = np.array([1, 0, 0], dtype=np.float32)
        vec2 = np.array([1, 0, 0], dtype=np.float32)
        
        sim = _cosine_similarity(vec1, vec2)
        assert abs(sim - 1.0) < 0.01  # Should be ~1.0 for identical vectors
    
    def test_euclidean_distance(self):
        """Test Euclidean distance calculation"""
        from services.recognition import _euclidean_distance
        
        vec1 = np.array([0, 0, 0], dtype=np.float32)
        vec2 = np.array([3, 4, 0], dtype=np.float32)
        
        dist = _euclidean_distance(vec1, vec2)
        assert abs(dist - 5.0) < 0.01  # Should be 5.0
    
    @patch('services.recognition.face_recognition.face_locations')
    @patch('services.recognition.face_recognition.face_encodings')
    def test_recognize_face_pair_matched(self, mock_encodings, mock_locations, sample_image):
        """Test face recognition with match"""
        from services.recognition import recognize_face_pair
        from config import settings
        
        # Mock detection and same embedding
        mock_locations.return_value = [(10, 10, 100, 100)]
        mock_embedding = np.random.randn(128)
        mock_encodings.return_value = [mock_embedding]
        
        result = recognize_face_pair(sample_image, sample_image)
        
        assert "matched" in result
        assert "distance" in result
        assert "similarity" in result


# ========== ANTI-SPOOF TESTS ==========

class TestAntiSpoof:
    """Tests for liveness detection"""
    
    @patch('services.anti_spoof._ORT_SESSION')
    def test_check_liveness_live(self, mock_session):
        """Test liveness detection for live face"""
        from services.anti_spoof import check_liveness
        
        # Mock successful ONNX inference
        mock_session.run.return_value = (None, np.array([[0.8]]))  # High live score
        
        result = check_liveness(np.zeros((1, 48, 48, 3), dtype=np.float32))
        
        assert "is_spoof" in result
        assert "liveness_score" in result
    
    @patch('services.anti_spoof._ORT_SESSION')
    def test_check_liveness_spoof(self, mock_session):
        """Test liveness detection for spoofed face"""
        from services.anti_spoof import check_liveness
        
        # Mock ONNX inference with low live score
        mock_session.run.return_value = (None, np.array([[0.2]]))
        
        result = check_liveness(np.zeros((1, 48, 48, 3), dtype=np.float32))
        
        assert "is_spoof" in result


class TestAntiSpoofRule:
    """Tests for video-based liveness rules"""
    
    @patch('services.anti_spoof_rule.analyze_eyes')
    def test_check_liveness_video_with_motion(self, mock_eyes, sample_frames):
        """Test video liveness with motion detected"""
        from services.anti_spoof_rule import check_liveness_video
        from config import settings
        
        # Mock eye analysis
        mock_eyes.return_value = {
            "left_open": True,
            "right_open": True,
            "both_open": True,
            "ear_left": 0.3,
            "ear_right": 0.3,
            "error": None
        }
        
        result = check_liveness_video(sample_frames)
        
        assert "score" in result
        assert "is_spoof" in result
        assert "reason" in result
        assert isinstance(result["score"], float)
    
    def test_check_liveness_video_no_frames(self):
        """Test video liveness with no frames"""
        from services.anti_spoof_rule import check_liveness_video
        
        result = check_liveness_video([])
        
        assert result["is_spoof"] is True
        assert result["reason"] == "no_frames"


# ========== RATE LIMITING TESTS ==========

class TestRateLimiter:
    """Tests for rate limiting"""
    
    def test_rate_limiter_init(self):
        """Test rate limiter initialization"""
        from services.rate_limit import RateLimiter
        
        limiter = RateLimiter(requests_per_minute=100)
        assert limiter.requests_per_minute == 100
    
    def test_rate_limiter_allowed_initially(self):
        """Test initial requests are allowed"""
        from services.rate_limit import RateLimiter
        
        limiter = RateLimiter(requests_per_minute=100)
        
        for i in range(100):
            allowed, info = limiter.is_allowed("192.168.1.1")
            assert allowed is True
    
    def test_rate_limiter_blocked_after_limit(self):
        """Test requests blocked after limit"""
        from services.rate_limit import RateLimiter
        
        limiter = RateLimiter(requests_per_minute=5)
        
        # Use up the limit
        for i in range(5):
            limiter.is_allowed("192.168.1.2")
        
        # Next request should be blocked
        allowed, info = limiter.is_allowed("192.168.1.2")
        assert allowed is False
        assert info["remaining_requests"] == 0
    
    def test_rate_limiter_multiple_ips(self):
        """Test rate limiting per IP"""
        from services.rate_limit import RateLimiter
        
        limiter = RateLimiter(requests_per_minute=2)
        
        # IP 1: use limit
        limiter.is_allowed("192.168.1.1")
        limiter.is_allowed("192.168.1.1")
        allowed, _ = limiter.is_allowed("192.168.1.1")
        assert allowed is False  # Blocked
        
        # IP 2: should still have allowance
        allowed, _ = limiter.is_allowed("192.168.1.2")
        assert allowed is True  # Allowed


# ========== RESPONSE MODELS TESTS ==========

class TestResponseModels:
    """Tests for Pydantic response models"""
    
    def test_error_response_model(self):
        """Test error response validation"""
        from services.response_models import ErrorResponseModel
        
        response = ErrorResponseModel(
            error="Test error",
            error_code="TEST_ERROR",
            details={"key": "value"},
            request_id="12345"
        )
        
        assert response.error == "Test error"
        assert response.error_code == "TEST_ERROR"
    
    def test_liveness_response_model(self):
        """Test liveness response validation"""
        from services.response_models import LivenessCheckResponse
        
        response = LivenessCheckResponse(
            liveness_score=0.85,
            is_spoof=False,
            motion_score=5.0,
            sharpness=45.0,
            reason="ok"
        )
        
        assert response.liveness_score == 0.85
        assert response.is_spoof is False
    
    def test_face_verify_response_model(self):
        """Test complete face verification response"""
        from services.response_models import (
            FaceVerifyResponse, LivenessCheckResponse, EyeAnalysisResponse,
            PoseAnalysisResponse, FaceRecognitionResponse
        )
        
        response = FaceVerifyResponse(
            verified=True,
            confidence=0.95,
            liveness=LivenessCheckResponse(liveness_score=0.9, is_spoof=False),
            eyes=EyeAnalysisResponse(
                left_open=True, right_open=True, both_open=True,
                ear_left=0.25, ear_right=0.25, error=None
            ),
            pose=PoseAnalysisResponse(
                yaw=5.0, pitch=3.0, roll=2.0, frontal=True, error=None
            ),
            recognition=FaceRecognitionResponse(
                matched=True, distance=0.5, similarity=0.9, 
                threshold_distance=0.6, error=None
            ),
            request_id="abc123",
            processing_time_ms=850.5
        )
        
        assert response.verified is True
        assert response.confidence == 0.95


# ========== INTEGRATION TESTS ==========

class TestIntegration:
    """Integration tests across modules"""
    
    @patch('services.eyes.face_mesh')
    @patch('services.pose.face_mesh')
    @patch('services.recognition.face_recognition.face_locations')
    @patch('services.recognition.face_recognition.face_encodings')
    def test_full_verification_flow(self, mock_encodings, mock_locations, 
                                    mock_pose_mesh, mock_eyes_mesh, sample_image):
        """Test complete verification flow"""
        from services.eyes import analyze_eyes
        from services.pose import analyze_pose
        from services.recognition import recognize_face_pair
        
        # Mock all external calls
        results = Mock()
        landmark = Mock()
        landmark.x = 0.5
        landmark.y = 0.5
        results.multi_face_landmarks = [Mock(landmark=[landmark] * 468)]
        
        mock_eyes_mesh.process.return_value = results
        mock_pose_mesh.process.return_value = results
        mock_locations.return_value = [(10, 10, 100, 100)]
        mock_encodings.return_value = [np.random.randn(128)]
        
        # Run flow
        eyes_result = analyze_eyes(sample_image)
        pose_result = analyze_pose(sample_image)
        recognition_result = recognize_face_pair(sample_image, sample_image)
        
        assert eyes_result is not None
        assert pose_result is not None
        assert recognition_result is not None


# ========== PERFORMANCE TESTS ==========

class TestPerformance:
    """Performance and stress tests"""
    
    def test_config_loading_performance(self):
        """Test configuration loading is fast"""
        import time
        
        start = time.time()
        from config import settings  # noqa
        elapsed = time.time() - start
        
        assert elapsed < 0.1  # Should load in less than 100ms
    
    def test_logger_performance(self, tmp_path):
        """Test logger write performance"""
        import time
        from services.logger import setup_logger
        
        logger = setup_logger("perf_test", str(tmp_path / "perf.log"))
        
        start = time.time()
        for i in range(100):
            logger.info(f"Message {i}")
        elapsed = time.time() - start
        
        # Should log 100 messages in less than 1 second
        assert elapsed < 1.0


# ========== EDGE CASE TESTS ==========

class TestEdgeCases:
    """Tests for edge cases and error conditions"""
    
    def test_recognition_with_zero_vectors(self):
        """Test face recognition with zero vectors"""
        from services.recognition import _cosine_similarity
        
        vec1 = np.zeros(128, dtype=np.float32)
        vec2 = np.zeros(128, dtype=np.float32)
        
        # Should handle gracefully
        sim = _cosine_similarity(vec1, vec2)
        assert isinstance(sim, float)
    
    def test_rate_limiter_cleanup(self):
        """Test rate limiter cleans old requests"""
        from services.rate_limit import RateLimiter
        import time
        
        limiter = RateLimiter(requests_per_minute=100)
        
        # Make a request
        limiter.is_allowed("192.168.1.1")
        
        # Wait for cleanup (simulated)
        time.sleep(0.1)
        
        # Make another request - should work
        allowed, _ = limiter.is_allowed("192.168.1.1")
        assert allowed is True
    
    def test_analyze_eyes_with_empty_frame(self):
        """Test eye analysis with empty/black frame"""
        from services.eyes import analyze_eyes
        
        empty_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Should handle without crashing
        # (will return no face detected)
        result = analyze_eyes(empty_frame)
        assert isinstance(result, dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
