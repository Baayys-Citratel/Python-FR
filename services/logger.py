"""
Logging framework for Face Recognition Microservice
Provides structured logging with file and console handlers
"""

import logging
import os
import sys
import io
from logging.handlers import RotatingFileHandler
from pathlib import Path


# Create logs directory if not exists
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s"
LOG_FILE = log_dir / "app.log"


def setup_logger(name: str, log_file: str = "app.log") -> logging.Logger:
    """
    Setup logger for a module with console and file handlers
    
    Args:
        name: Module name (usually __name__)
        log_file: Log file name in logs/ directory
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    
    # Prevent duplicate handlers if logger already configured
    # If handlers exist, remove them so we can reconfigure for requested log_file
    if logger.hasHandlers():
        for h in list(logger.handlers):
            logger.removeHandler(h)
    
    logger.setLevel(getattr(logging, LOG_LEVEL))
    
    # Console handler (INFO+)
    # When running under pytest, don't wrap stdout buffer because pytest capture
    # manages streams itself. Otherwise, wrap stdout.buffer to ensure UTF-8.
    try:
        if 'pytest' in sys.modules:
            console_handler = logging.StreamHandler(sys.stdout)
        else:
            console_stream = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
            console_handler = logging.StreamHandler(console_stream)
    except Exception:
        # Fallback to default stream handler if wrapping fails
        console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, LOG_LEVEL))
    console_formatter = logging.Formatter(LOG_FORMAT)
    console_handler.setFormatter(console_formatter)
    
    # File handler (DEBUG+, rotated every 10MB, keep 5 backups)
    log_path = Path(log_file)
    if not log_path.is_absolute():
        log_path = log_dir / log_file

    # Ensure parent directory exists (useful when tests pass tmp paths)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = RotatingFileHandler(
        str(log_path),
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=5,
        encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(console_formatter)
    
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger


# Initialize root logger
root_logger = setup_logger("app")
root_logger.info(f"[INIT] Logging initialized - Level: {LOG_LEVEL} - Log file: {LOG_FILE}")
