# services/rate_limit.py
"""
Rate limiting middleware using simple in-memory counter.
For production, consider using Redis or similar.
"""

import time
import logging
from typing import Dict, Tuple
from collections import defaultdict
from config import settings

logger = logging.getLogger(__name__)


class RateLimiter:
    """Simple rate limiter tracking requests per IP"""
    
    def __init__(self, requests_per_minute: int = 100):
        self.requests_per_minute = requests_per_minute
        self.requests_per_second = requests_per_minute / 60.0
        # {ip: [(timestamp, count), ...]}
        self.requests: Dict[str, list] = defaultdict(list)
    
    def is_allowed(self, client_ip: str) -> Tuple[bool, Dict[str, any]]:
        """
        Check if request is allowed for this IP.
        
        Returns:
            (allowed: bool, info: dict with remaining_requests, reset_in_seconds)
        """
        now = time.time()
        one_minute_ago = now - 60
        
        # Clean old requests (older than 1 minute)
        if client_ip in self.requests:
            self.requests[client_ip] = [
                (ts, cnt) for ts, cnt in self.requests[client_ip]
                if ts > one_minute_ago
            ]
        
        # Count requests in last minute
        current_requests = len(self.requests[client_ip])
        
        if current_requests >= self.requests_per_minute:
            # Rate limit exceeded
            oldest_request_time = self.requests[client_ip][0][0]
            reset_in = 60 - (now - oldest_request_time)
            
            logger.warning(
                f"Rate limit exceeded for IP {client_ip}: "
                f"{current_requests}/{self.requests_per_minute} requests"
            )
            
            return False, {
                "remaining_requests": 0,
                "reset_in_seconds": max(0, reset_in),
                "limit": self.requests_per_minute,
                "window_seconds": 60
            }
        
        # Add current request
        self.requests[client_ip].append((now, 1))
        
        remaining = self.requests_per_minute - current_requests - 1
        
        logger.debug(
            f"Rate limit OK for IP {client_ip}: "
            f"{current_requests + 1}/{self.requests_per_minute} requests"
        )
        
        return True, {
            "remaining_requests": remaining,
            "reset_in_seconds": 60,
            "limit": self.requests_per_minute,
            "window_seconds": 60
        }
    
    def get_stats(self, client_ip: str) -> Dict[str, any]:
        """Get rate limit stats for IP"""
        now = time.time()
        one_minute_ago = now - 60
        
        if client_ip in self.requests:
            current = len([
                (ts, cnt) for ts, cnt in self.requests[client_ip]
                if ts > one_minute_ago
            ])
        else:
            current = 0
        
        return {
            "ip": client_ip,
            "requests_in_window": current,
            "limit": self.requests_per_minute,
            "window_seconds": 60,
            "available": self.requests_per_minute - current
        }


# Global rate limiter instance
# Load from settings if configured
_rate_limiter = None


def get_rate_limiter() -> RateLimiter:
    """Get or create global rate limiter"""
    global _rate_limiter
    if _rate_limiter is None:
        limit = getattr(settings, 'RATE_LIMIT_REQUESTS_PER_MINUTE', 100)
        _rate_limiter = RateLimiter(requests_per_minute=limit)
        logger.info(f"Rate limiter initialized: {limit} requests/minute")
    return _rate_limiter
