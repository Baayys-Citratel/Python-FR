"""
Unit tests for metrics collection and monitoring
Tests MetricsCollector and metrics tracking functionality
"""

import pytest
from unittest.mock import patch, MagicMock, mock_open
from pathlib import Path
import json
import time


class TestMetricsCollector:
    """Tests for MetricsCollector class"""
    
    def test_metrics_collector_initialization(self):
        """Test MetricsCollector initializes with empty state"""
        from services.metrics import MetricsCollector
        
        collector = MetricsCollector(enable_audit_log=False)
        
        assert collector.metrics["requests_total"] == 0
        assert collector.metrics["requests_successful"] == 0
        assert collector.metrics["requests_failed"] == 0
        assert len(collector.metrics["response_times"]) == 0
        assert len(collector.metrics["endpoints"]) == 0
        assert len(collector.metrics["error_counts"]) == 0
    
    def test_record_successful_request(self):
        """Test recording a successful request"""
        from services.metrics import MetricsCollector
        
        collector = MetricsCollector(enable_audit_log=False)
        
        collector.record_request(
            endpoint="/health",
            method="GET",
            status_code=200,
            response_time_ms=5.5
        )
        
        assert collector.metrics["requests_total"] == 1
        assert collector.metrics["requests_successful"] == 1
        assert collector.metrics["requests_failed"] == 0
        assert 5.5 in collector.metrics["response_times"]
    
    def test_record_failed_request(self):
        """Test recording a failed request"""
        from services.metrics import MetricsCollector
        
        collector = MetricsCollector(enable_audit_log=False)
        
        collector.record_request(
            endpoint="/face/verify",
            method="POST",
            status_code=500,
            response_time_ms=100.0,
            error="ValueError"
        )
        
        assert collector.metrics["requests_total"] == 1
        assert collector.metrics["requests_successful"] == 0
        assert collector.metrics["requests_failed"] == 1
        assert "ValueError" in collector.metrics["error_counts"]
        assert collector.metrics["error_counts"]["ValueError"] == 1
    
    def test_record_multiple_requests(self):
        """Test recording multiple requests"""
        from services.metrics import MetricsCollector
        
        collector = MetricsCollector(enable_audit_log=False)
        
        for i in range(10):
            status = 200 if i % 2 == 0 else 500
            collector.record_request(
                endpoint="/api/test",
                method="POST",
                status_code=status,
                response_time_ms=float(i * 10)
            )
        
        assert collector.metrics["requests_total"] == 10
        assert collector.metrics["requests_successful"] == 5
        assert collector.metrics["requests_failed"] == 5
    
    def test_endpoint_tracking(self):
        """Test per-endpoint statistics tracking"""
        from services.metrics import MetricsCollector
        
        collector = MetricsCollector(enable_audit_log=False)
        
        # Record requests to different endpoints
        collector.record_request("/health", "GET", 200, 2.0)
        collector.record_request("/health", "GET", 200, 3.0)
        collector.record_request("/face/verify", "POST", 200, 50.0)
        collector.record_request("/face/verify", "POST", 500, 55.0)
        
        endpoints = collector.metrics["endpoints"]
        
        assert "GET /health" in endpoints
        assert "POST /face/verify" in endpoints
        
        # Check health endpoint stats
        health_stats = endpoints["GET /health"]
        assert health_stats["count"] == 2
        assert health_stats["success"] == 2
        assert health_stats["failed"] == 0
        
        # Check verify endpoint stats
        verify_stats = endpoints["POST /face/verify"]
        assert verify_stats["count"] == 2
        assert verify_stats["success"] == 1
        assert verify_stats["failed"] == 1
    
    def test_response_time_statistics(self):
        """Test response time min/max/avg calculations"""
        from services.metrics import MetricsCollector
        
        collector = MetricsCollector(enable_audit_log=False)
        
        times = [10.0, 20.0, 30.0, 40.0, 50.0]
        for time_ms in times:
            collector.record_request("/test", "GET", 200, time_ms)
        
        metrics = collector.get_metrics()
        
        assert metrics["min_response_time_ms"] == 10.0
        assert metrics["max_response_time_ms"] == 50.0
        assert abs(metrics["avg_response_time_ms"] - 30.0) < 0.1
    
    def test_success_rate_calculation(self):
        """Test success rate percentage calculation"""
        from services.metrics import MetricsCollector
        
        collector = MetricsCollector(enable_audit_log=False)
        
        # 7 successes, 3 failures
        for i in range(7):
            collector.record_request("/test", "GET", 200, 1.0)
        
        for i in range(3):
            collector.record_request("/test", "GET", 500, 1.0)
        
        metrics = collector.get_metrics()
        
        # Success rate should be 70%
        assert abs(metrics["success_rate"] - 70.0) < 0.1
    
    def test_error_tracking(self):
        """Test error frequency tracking"""
        from services.metrics import MetricsCollector
        
        collector = MetricsCollector(enable_audit_log=False)
        
        # Record various errors
        collector.record_request("/test", "POST", 500, 10.0, error="ValueError")
        collector.record_request("/test", "POST", 500, 10.0, error="ValueError")
        collector.record_request("/test", "POST", 500, 10.0, error="IOError")
        collector.record_request("/test", "POST", 500, 10.0, error="IOError")
        collector.record_request("/test", "POST", 500, 10.0, error="IOError")
        
        metrics = collector.get_metrics()
        error_counts = metrics["error_counts"]
        
        assert error_counts["ValueError"] == 2
        assert error_counts["IOError"] == 3
    
    def test_response_times_memory_limit(self):
        """Test response times don't grow unbounded"""
        from services.metrics import MetricsCollector
        
        collector = MetricsCollector(enable_audit_log=False)
        
        # Record 1500 requests (limit is 1000)
        for i in range(1500):
            collector.record_request("/test", "GET", 200, float(i))
        
        # Should only keep last 1000
        assert len(collector.metrics["response_times"]) <= 1000
    
    def test_get_metrics_returns_dict(self):
        """Test get_metrics returns properly formatted dict"""
        from services.metrics import MetricsCollector
        
        collector = MetricsCollector(enable_audit_log=False)
        collector.record_request("/test", "GET", 200, 5.0)
        
        metrics = collector.get_metrics()
        
        assert isinstance(metrics, dict)
        assert all(key in metrics for key in [
            "requests_total",
            "requests_successful", 
            "requests_failed",
            "success_rate",
            "avg_response_time_ms",
            "min_response_time_ms",
            "max_response_time_ms",
            "endpoints",
            "error_counts"
        ])
    
    @patch("services.metrics.Path")
    @patch("builtins.open", new_callable=mock_open)
    def test_audit_log_writing(self, mock_file, mock_path):
        """Test audit log writing for face verification"""
        from services.metrics import MetricsCollector
        
        # Mock Path.mkdir to do nothing
        mock_path.return_value.mkdir = MagicMock()
        mock_path.return_value.open = mock_file
        
        collector = MetricsCollector(enable_audit_log=True)
        
        # Record a face verify request
        collector.record_request(
            endpoint="/face/verify",
            method="POST",
            status_code=200,
            response_time_ms=150.0
        )
        
        # Verify audit log was written
        mock_file.assert_called()
    
    def test_reset_metrics(self):
        """Test metrics can be reset"""
        from services.metrics import MetricsCollector
        
        collector = MetricsCollector(enable_audit_log=False)
        
        # Record some data
        collector.record_request("/test", "GET", 200, 5.0)
        collector.record_request("/test", "GET", 500, 10.0, error="Error")
        
        assert collector.metrics["requests_total"] > 0
        
        # Reset
        collector.reset_metrics()
        
        assert collector.metrics["requests_total"] == 0
        assert collector.metrics["requests_successful"] == 0
        assert collector.metrics["requests_failed"] == 0
        assert len(collector.metrics["response_times"]) == 0
        assert len(collector.metrics["error_counts"]) == 0


class TestMetricsGlobalInstance:
    """Tests for global metrics collector instance"""
    
    def test_get_metrics_collector_returns_singleton(self):
        """Test get_metrics_collector returns same instance"""
        from services.metrics import get_metrics_collector
        
        collector1 = get_metrics_collector()
        collector2 = get_metrics_collector()
        
        assert collector1 is collector2
    
    def test_metrics_collector_persistence(self):
        """Test metrics persist across calls"""
        from services.metrics import get_metrics_collector
        
        collector = get_metrics_collector()
        initial_count = collector.metrics["requests_total"]
        
        collector.record_request("/test", "GET", 200, 5.0)
        
        # Get instance again
        collector2 = get_metrics_collector()
        
        # Should see the recorded request
        assert collector2.metrics["requests_total"] == initial_count + 1


class TestMetricsIntegration:
    """Integration tests for metrics"""
    
    def test_metrics_with_various_status_codes(self):
        """Test metrics correctly categorizes different status codes"""
        from services.metrics import MetricsCollector
        
        collector = MetricsCollector(enable_audit_log=False)
        
        status_codes = [
            (200, True),   # Success
            (201, True),   # Created
            (204, True),   # No content
            (301, False),  # Redirect
            (400, False),  # Bad request
            (401, False),  # Unauthorized
            (403, False),  # Forbidden
            (404, False),  # Not found
            (500, False),  # Server error
            (502, False),  # Bad gateway
            (503, False),  # Service unavailable
        ]
        
        for status, is_success in status_codes:
            collector.record_request("/test", "POST", status, 10.0)
        
        metrics = collector.get_metrics()
        
        # Count successful (2xx)
        expected_successful = sum(1 for _, success in status_codes if success)
        assert metrics["requests_successful"] == expected_successful
        assert metrics["requests_failed"] == len(status_codes) - expected_successful
    
    def test_metrics_with_zero_requests(self):
        """Test metrics handle zero requests gracefully"""
        from services.metrics import MetricsCollector
        
        collector = MetricsCollector(enable_audit_log=False)
        
        metrics = collector.get_metrics()
        
        assert metrics["requests_total"] == 0
        assert metrics["requests_successful"] == 0
        assert metrics["requests_failed"] == 0
        assert metrics["success_rate"] == 0
        assert metrics["avg_response_time_ms"] == 0
        assert metrics["min_response_time_ms"] == 0
        assert metrics["max_response_time_ms"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
