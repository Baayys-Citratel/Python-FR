"""
Configuration management for Face Recognition Microservice
Supports environment variables and .env file
"""

import os
try:
    # Try Pydantic v2
    from pydantic_settings import BaseSettings
    from pydantic import field_validator, Field
    USE_PYDANTIC_V2 = True
except ImportError:
    # Fallback to Pydantic v1
    from pydantic import BaseSettings, validator as field_validator
    USE_PYDANTIC_V2 = False

try:
    # ValidationError for pydantic v1
    from pydantic import ValidationError as PydanticValidationError
except Exception:
    try:
        from pydantic.error_wrappers import ValidationError as PydanticValidationError
    except Exception:
        PydanticValidationError = Exception


def validator_compat(*fields):
    """Compatibility wrapper for validators"""
    def decorator(func):
        if USE_PYDANTIC_V2:
            # For Pydantic v2
            return field_validator(*fields)(func)
        else:
            # For Pydantic v1
            from pydantic import validator
            return validator(*fields)(func)
    return decorator


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables or .env file
    """
    
    # ========== SECURITY ==========
    PROD_MODE: bool = os.getenv("PROD_MODE", "false").lower() == "true"
    CORS_ORIGINS: str = os.getenv("CORS_ORIGINS", "http://localhost:3000")
    ALLOWED_HOSTS: str = os.getenv("ALLOWED_HOSTS", "localhost")
    
    # ========== FILE LIMITS ==========
    MAX_FILE_SIZE: int = int(os.getenv("MAX_FILE_SIZE", 5 * 1024 * 1024))  # 5MB
    REQUEST_TIMEOUT: int = int(os.getenv("REQUEST_TIMEOUT", 30))
    
    # ========== ANTI-SPOOFING ==========
    THRESHOLD_REAL: float = float(os.getenv("THRESHOLD_REAL", 0.5))
    
    # ========== FACE RECOGNITION ==========
    THRESHOLD_DIST: float = float(os.getenv("THRESHOLD_DIST", 0.6))
    
    # ========== EYE DETECTION ==========
    EAR_THRESHOLD: float = float(os.getenv("EAR_THRESHOLD", 0.23))
    
    # ========== POSE DETECTION ==========
    YAW_THRESHOLD: float = float(os.getenv("YAW_THRESHOLD", 15.0))
    PITCH_THRESHOLD: float = float(os.getenv("PITCH_THRESHOLD", 15.0))
    ROLL_THRESHOLD: float = float(os.getenv("ROLL_THRESHOLD", 10.0))
    
    # ========== VIDEO LIVENESS ==========
    MOTION_MIN: float = float(os.getenv("MOTION_MIN", 3.0))
    SHARPNESS_MIN: float = float(os.getenv("SHARPNESS_MIN", 30.0))
    LIVENESS_THRESHOLD: float = float(os.getenv("LIVENESS_THRESHOLD", 0.5))
    
    # ========== PERFORMANCE & GPU ==========
    USE_GPU: bool = os.getenv("USE_GPU", "false").lower() == "true"
    GPU_DEVICE_ID: int = int(os.getenv("GPU_DEVICE_ID", 0))
    ENABLE_GPU_MEMORY_GROWTH: bool = os.getenv("ENABLE_GPU_MEMORY_GROWTH", "true").lower() == "true"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    
    # ========== RATE LIMITING ==========
    RATE_LIMIT_ENABLED: bool = os.getenv("RATE_LIMIT_ENABLED", "true").lower() == "true"
    RATE_LIMIT_REQUESTS_PER_MINUTE: int = int(os.getenv("RATE_LIMIT_REQUESTS_PER_MINUTE", 100))
    
    # ========== METRICS & MONITORING ==========
    ENABLE_METRICS: bool = os.getenv("ENABLE_METRICS", "true").lower() == "true"
    ENABLE_AUDIT_LOGGING: bool = os.getenv("ENABLE_AUDIT_LOGGING", "false").lower() == "true"
    # Validation using pydantic validators to produce proper ValidationError
    @validator_compat("THRESHOLD_REAL", "THRESHOLD_DIST", "EAR_THRESHOLD", "LIVENESS_THRESHOLD")
    def _check_thresholds(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"must be between 0.0 and 1.0, got {v}")
        return v

    @validator_compat("YAW_THRESHOLD", "PITCH_THRESHOLD", "ROLL_THRESHOLD", "MOTION_MIN", "SHARPNESS_MIN", "RATE_LIMIT_REQUESTS_PER_MINUTE")
    def _check_positive(cls, v):
        if v < 0:
            raise ValueError(f"must be positive, got {v}")
        return v

    @validator_compat("MAX_FILE_SIZE")
    def _check_file_size(cls, v):
        if v < 1024:
            raise ValueError(f"MAX_FILE_SIZE must be at least 1KB, got {v}")
        if v > 100 * 1024 * 1024:
            raise ValueError(f"MAX_FILE_SIZE must be at most 100MB, got {v}")
        return v
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
try:
    settings = Settings()
    mode = 'PRODUCTION' if settings.PROD_MODE else 'DEVELOPMENT'
    print(f"[OK] Configuration loaded - Mode: {mode}")
except Exception as e:
    print(f"[ERROR] Error loading configuration: {e}")
    raise
