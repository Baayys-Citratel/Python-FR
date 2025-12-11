"""
pytest configuration and fixtures
"""

import pytest
import sys
from pathlib import Path
from unittest.mock import patch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def pytest_configure(config):
    """Configure pytest"""
    config.addinivalue_line(
        "markers", "integration: mark test as integration test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )


@pytest.fixture(scope="session")
def test_config():
    """Provide test configuration"""
    return {
        "test_timeout": 10,
        "test_image_size": (100, 100),
        "test_video_frames": 5
    }


@pytest.fixture
def test_client():
    """Create test client with proper host configuration"""
    # Patch allowed hosts to include testserver
    with patch('config.settings.ALLOWED_HOSTS', 'localhost,127.0.0.1,testserver'):
        from fastapi.testclient import TestClient
        from app import app
        return TestClient(app)
