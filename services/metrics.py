# services/metrics.py
"""
Performance metrics middleware and monitoring
Tracks response times, error rates, and system resources
"""

import time
import logging
from typing import Dict, Any
from datetime import datetime
import json
from pathlib import Path
from config import settings

logger = logging.getLogger(__name__)


class MetricsCollector:
    """Collect and track API performance metrics"""
    
    def __init__(self, enable_audit_log: bool = True):
        self.enable_audit_log = enable_audit_log
        self.metrics: Dict[str, Any] = {
            "requests_total": 0,
            "requests_successful": 0,
            "requests_failed": 0,
            "response_times": [],
            "error_counts": {},
            "endpoints": {}
        }
        self.audit_log_path = Path("logs/audit.log")
    
    def record_request(self, endpoint: str, method: str, status_code: int, 
                      response_time_ms: float, error: str = None):
        """Record a request metric"""
        
        # Update overall metrics
        self.metrics["requests_total"] += 1
        
        if 200 <= status_code < 300:
            self.metrics["requests_successful"] += 1
        else:
            self.metrics["requests_failed"] += 1
        
        # Track response time
        self.metrics["response_times"].append(response_time_ms)
        
        # Keep only last 1000 response times to avoid memory bloat
        if len(self.metrics["response_times"]) > 1000:
            self.metrics["response_times"].pop(0)
        
        # Track by endpoint
        endpoint_key = f"{method} {endpoint}"
        if endpoint_key not in self.metrics["endpoints"]:
            self.metrics["endpoints"][endpoint_key] = {
                "count": 0,
                "success": 0,
                "failed": 0,
                "avg_response_time": 0
            }
        
        endpoint_stats = self.metrics["endpoints"][endpoint_key]
        endpoint_stats["count"] += 1
        if 200 <= status_code < 300:
            endpoint_stats["success"] += 1
        else:
            endpoint_stats["failed"] += 1
        
        # Calculate average
        if endpoint_stats["count"] > 0:
            endpoint_stats["avg_response_time"] = \
                sum(self.metrics["response_times"]) / len(self.metrics["response_times"])
        
        # Track errors
        if error:
            self.metrics["error_counts"][error] = \
                self.metrics["error_counts"].get(error, 0) + 1
        
        # Log if audit logging enabled
        if self.enable_audit_log and endpoint == "/face/verify":
            self._write_audit_log(endpoint, method, status_code, response_time_ms, error)
        
        logger.debug(
            f"Metrics recorded - {method} {endpoint}: "
            f"status={status_code}, time={response_time_ms:.2f}ms"
        )
    
    def _write_audit_log(self, endpoint: str, method: str, status_code: int,
                        response_time_ms: float, error: str):
        """Write to audit log for face verification"""
        try:
            # Create logs directory if needed
            self.audit_log_path.parent.mkdir(exist_ok=True)
            
            audit_entry = {
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "endpoint": endpoint,
                "method": method,
                "status": status_code,
                "response_time_ms": response_time_ms,
                "error": error
            }
            
            with open(self.audit_log_path, "a") as f:
                f.write(json.dumps(audit_entry) + "\n")
        except Exception as e:
            logger.error(f"Failed to write audit log: {e}")
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics"""
        response_times = self.metrics["response_times"]
        avg_response_time = sum(response_times) / len(response_times) \
            if response_times else 0
        
        return {
            "requests_total": self.metrics["requests_total"],
            "requests_successful": self.metrics["requests_successful"],
            "requests_failed": self.metrics["requests_failed"],
            "success_rate": (self.metrics["requests_successful"] / 
                           self.metrics["requests_total"] * 100) \
                if self.metrics["requests_total"] > 0 else 0,
            "avg_response_time_ms": avg_response_time,
            "min_response_time_ms": min(response_times) if response_times else 0,
            "max_response_time_ms": max(response_times) if response_times else 0,
            "endpoints": self.metrics["endpoints"],
            "error_counts": self.metrics["error_counts"]
        }
    
    def reset_metrics(self):
        """Reset all metrics"""
        self.metrics = {
            "requests_total": 0,
            "requests_successful": 0,
            "requests_failed": 0,
            "response_times": [],
            "error_counts": {},
            "endpoints": {}
        }
        logger.info("Metrics reset")


# Global metrics collector instance
_metrics_collector = None


def get_metrics_collector() -> MetricsCollector:
    """Get or create global metrics collector"""
    global _metrics_collector
    if _metrics_collector is None:
        enable_audit = getattr(settings, 'ENABLE_AUDIT_LOGGING', False)
        _metrics_collector = MetricsCollector(enable_audit_log=enable_audit)
        logger.info("Metrics collector initialized")
    return _metrics_collector
