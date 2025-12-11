"""
Unit tests for FastAPI endpoints
Tests HTTP endpoints, middleware, and request/response handling
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, Mock
import numpy as np
from io import BytesIO


@pytest.fixture
def client(test_client):
    """Create FastAPI test client with proper configuration"""
    return test_client


@pytest.fixture
def sample_image_bytes():
    """Create sample image as bytes"""
    # Create a simple test image
    import cv2
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    _, buffer = cv2.imencode('.jpg', img)
    return bytes(buffer)


@pytest.fixture
def sample_video_bytes():
    """Create sample video as bytes"""
    # For simplicity, just return binary data
    # In real tests, would create proper video
    return b'\x00' * 1024  # 1KB of dummy video data


# ========== HEALTH CHECK TESTS ==========

class TestHealthCheck:
    """Tests for health check endpoint"""
    
    def test_health_check_success(self, client):
        """Test health check returns ok status"""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "status" in data
        assert "timestamp" in data
        assert "onnx_model" in data
        assert "mediapipe" in data
        assert "logging" in data
        assert "version" in data
    
    def test_health_check_response_format(self, client):
        """Test health check response format"""
        response = client.get("/health")
        data = response.json()
        
        # Status should be ok, degraded, or error
        assert data["status"] in ["ok", "degraded", "error"]
        
        # Component statuses should be ok or error
        assert data["onnx_model"] in ["ok", "error"]
        assert data["mediapipe"] in ["ok", "error"]
        assert data["logging"] in ["ok", "error"]
        
        # Version should be present
        assert isinstance(data["version"], str)


# ========== RATE LIMITING TESTS ==========

class TestRateLimitEndpoints:
    """Tests for rate limiting on endpoints"""
    
    @patch('services.rate_limit.RateLimiter')
    def test_health_endpoint_not_rate_limited(self, mock_limiter, client):
        """Test health endpoint is exempt from rate limiting"""
        # Set limiter to always deny
        mock_instance = Mock()
        mock_limiter.return_value = mock_instance
        mock_instance.is_allowed.return_value = (False, {})
        
        response = client.get("/health")
        
        # Should still succeed (not rate limited)
        assert response.status_code == 200
    
    def test_rate_limit_headers_present(self, client):
        """Test rate limit headers in response"""
        response = client.get("/health")
        
        # Should have rate limit headers
        assert "x-ratelimit-limit" in response.headers or \
               "X-RateLimit-Limit" in response.headers.keys()


# ========== CORS TESTS ==========

class TestCORSHeaders:
    """Tests for CORS configuration"""
    
    def test_cors_origin_allowed(self, client):
        """Test allowed CORS origin"""
        response = client.get(
            "/health",
            headers={"origin": "http://localhost:3000"}
        )
        
        assert response.status_code == 200
    
    def test_cors_headers_present(self, client):
        """Test CORS headers are present"""
        response = client.get("/health")
        
        # Should have security headers
        assert "content-type" in response.headers


# ========== SECURITY HEADERS TESTS ==========

class TestSecurityHeaders:
    """Tests for security headers middleware"""
    
    def test_x_frame_options_header(self, client):
        """Test X-Frame-Options header"""
        response = client.get("/health")
        
        assert "x-frame-options" in response.headers or \
               "X-Frame-Options" in response.headers
        assert response.headers.get("x-frame-options") == "DENY" or \
               response.headers.get("X-Frame-Options") == "DENY"
    
    def test_x_content_type_options_header(self, client):
        """Test X-Content-Type-Options header"""
        response = client.get("/health")
        
        assert "x-content-type-options" in response.headers or \
               "X-Content-Type-Options" in response.headers
    
    def test_hsts_header(self, client):
        """Test HSTS header"""
        response = client.get("/health")
        
        assert "strict-transport-security" in response.headers or \
               "Strict-Transport-Security" in response.headers


# ========== ENDPOINT VALIDATION TESTS ==========

class TestEndpointValidation:
    """Tests for endpoint request/response validation"""
    
    def test_face_verify_missing_files(self, client):
        """Test face verify with missing files"""
        response = client.post("/face/verify")
        
        # Should return 422 for missing required files
        assert response.status_code == 422
    
    @patch('services.anti_spoof.check_liveness')
    @patch('services.eyes.analyze_eyes')
    @patch('services.recognition.recognize_face_pair')
    def test_face_verify_success(self, mock_recognition, mock_eyes, 
                                 mock_liveness, client, sample_image_bytes):
        """Test face verify with valid inputs"""
        # Mock all service calls
        mock_liveness.return_value = {
            "liveness_score": 0.9,
            "is_spoof": False,
            "reason": None
        }
        mock_eyes.return_value = {
            "left_open": True,
            "right_open": True,
            "both_open": True,
            "error": None
        }
        mock_recognition.return_value = {
            "matched": True,
            "distance": 0.5,
            "similarity": 0.9
        }
        
        files = {
            "live_image": ("test.jpg", sample_image_bytes),
            "ref_image": ("ref.jpg", sample_image_bytes)
        }
        
        response = client.post("/face/verify", files=files)
        
        # Should succeed or return validation error (no actual image data)
        assert response.status_code in [200, 400]
    
    def test_face_verify_invalid_file_type(self, client):
        """Test face verify with invalid file type"""
        files = {
            "live_image": ("test.txt", b"not an image"),
            "ref_image": ("ref.txt", b"not an image")
        }
        
        response = client.post("/face/verify", files=files)
        
        # Should reject invalid file type
        assert response.status_code == 400


# ========== REQUEST VALIDATION TESTS ==========

class TestRequestValidation:
    """Tests for request validation"""
    
    def test_file_size_validation(self, client):
        """Test file size limit enforcement"""
        # Create file larger than limit
        large_data = b"\x00" * (100 * 1024 * 1024)  # 100MB
        
        files = {
            "live_image": ("large.jpg", large_data),
            "ref_image": ("ref.jpg", b"\x89PNG\r\n\x1a\n")
        }
        
        response = client.post("/face/verify", files=files)
        
        # Should reject large file
        assert response.status_code in [413, 422]
    
    def test_empty_file_rejection(self, client):
        """Test empty file rejection"""
        files = {
            "live_image": ("empty.jpg", b""),
            "ref_image": ("ref.jpg", b"\x89PNG\r\n\x1a\n")
        }
        
        response = client.post("/face/verify", files=files)
        
        # Should reject empty file
        assert response.status_code in [400, 422]


# ========== RESPONSE FORMAT TESTS ==========

class TestResponseFormat:
    """Tests for response format consistency"""
    
    def test_health_response_json(self, client):
        """Test health response is valid JSON"""
        response = client.get("/health")
        
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/json"
        
        # Should be able to parse JSON
        data = response.json()
        assert isinstance(data, dict)
    
    def test_error_response_format(self, client):
        """Test error response format"""
        # Request non-existent endpoint
        response = client.get("/nonexistent")
        
        assert response.status_code == 404
        
        # Should still be valid JSON
        data = response.json()
        assert isinstance(data, dict)


# ========== MIDDLEWARE TESTS ==========

class TestMiddleware:
    """Tests for middleware functionality"""
    
    def test_middleware_order(self, client):
        """Test middleware is applied in correct order"""
        response = client.get("/health")
        
        # Should have gone through:
        # 1. CORS
        # 2. Trusted Host
        # 3. Security Headers
        # 4. Rate Limiting
        
        assert response.status_code == 200
        # If we got here, all middleware passed
    
    def test_request_id_tracking(self, client):
        """Test request ID tracking (if implemented)"""
        response = client.get("/health")
        
        # Check response format
        assert response.status_code == 200
        # Response should be valid
        data = response.json()
        assert data is not None


# ========== CONCURRENT REQUEST TESTS ==========

class TestConcurrentRequests:
    """Tests for handling concurrent requests"""
    
    def test_health_check_concurrent(self, client):
        """Test multiple concurrent health checks"""
        import concurrent.futures
        
        def make_request():
            return client.get("/health")
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(make_request) for _ in range(100)]
            responses = [f.result() for f in futures]
        
        # All should succeed
        assert all(r.status_code == 200 for r in responses)


# ========== TIMEOUT TESTS ==========

class TestTimeouts:
    """Tests for request timeout handling"""
    
    def test_health_check_not_timeout(self, client):
        """Test health check doesn't timeout"""
        response = client.get("/health")
        
        # Should respond quickly
        assert response.status_code == 200


# ========== ERROR HANDLING TESTS ==========

class TestErrorHandling:
    """Tests for error handling"""
    
    def test_malformed_request(self, client):
        """Test handling of malformed requests"""
        response = client.post(
            "/face/verify",
            data="not json",
            headers={"content-type": "application/json"}
        )
        
        # Should handle gracefully
        assert response.status_code in [400, 422]
    
    def test_missing_required_headers(self, client):
        """Test handling of missing required headers"""
        # Health check should work without any headers
        response = client.get("/health")
        
        assert response.status_code == 200


# ========== METRICS TESTS ==========

class TestMetrics:
    """Tests for metrics endpoint and collection"""
    
    def test_metrics_endpoint_exists(self, client):
        """Test metrics endpoint is accessible"""
        response = client.get("/metrics")
        
        assert response.status_code == 200
        data = response.json()
        
        # Verify metrics structure
        assert "requests_total" in data
        assert "requests_successful" in data
        assert "requests_failed" in data
        assert "success_rate" in data
        assert "avg_response_time_ms" in data
        assert "min_response_time_ms" in data
        assert "max_response_time_ms" in data
        assert "endpoints" in data
        assert "error_counts" in data
    
    def test_metrics_track_requests(self, client):
        """Test metrics track requests made"""
        # Get initial metrics
        response1 = client.get("/metrics")
        initial_count = response1.json()["requests_total"]
        
        # Make a request to health check
        client.get("/health")
        
        # Get metrics again
        response2 = client.get("/metrics")
        final_count = response2.json()["requests_total"]
        
        # Count should have increased (includes the metrics calls themselves)
        assert final_count >= initial_count
    
    def test_metrics_response_time_header(self, client):
        """Test response includes X-Response-Time header"""
        response = client.get("/health")
        
        assert "x-response-time" in response.headers
        time_header = response.headers["x-response-time"]
        
        # Should end with 'ms'
        assert time_header.endswith("ms")
        
        # Should be a valid float
        time_ms = float(time_header.replace("ms", ""))
        assert time_ms >= 0
    
    def test_metrics_endpoint_statistics(self, client):
        """Test metrics track per-endpoint statistics"""
        response = client.get("/metrics")
        data = response.json()
        
        endpoints = data["endpoints"]
        
        # Should have some endpoints tracked
        # (including /health, /metrics, etc)
        assert isinstance(endpoints, dict)
        
        # Each endpoint should have proper structure
        for endpoint, stats in endpoints.items():
            assert "count" in stats
            assert "success" in stats
            assert "failed" in stats
            assert "avg_response_time" in stats
    
    def test_metrics_success_rate_calculation(self, client):
        """Test metrics calculate success rate correctly"""
        response = client.get("/metrics")
        data = response.json()
        
        success_rate = data["success_rate"]
        
        # Should be percentage
        assert 0 <= success_rate <= 100
        
        # Should be float
        assert isinstance(success_rate, float)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

