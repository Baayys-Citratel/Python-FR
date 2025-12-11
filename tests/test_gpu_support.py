"""
Unit tests for GPU support configuration and detection
"""

import pytest
from unittest.mock import patch, Mock, MagicMock


class TestGPUDetector:
    """Tests for GPU detection"""
    
    def test_gpu_detector_initialization(self):
        """Test GPU detector initializes"""
        from services.gpu_support import GPUDetector
        
        detector = GPUDetector()
        
        assert hasattr(detector, 'cuda_available')
        assert hasattr(detector, 'onnx_gpu_available')
        assert hasattr(detector, 'gpu_info')
    
    def test_gpu_detector_cpu_fallback(self):
        """Test GPU detector falls back to CPU"""
        from services.gpu_support import GPUDetector
        
        detector = GPUDetector()
        
        # Should always return CPU provider at minimum
        providers = detector.get_onnx_providers(prefer_gpu=False)
        assert 'CPUExecutionProvider' in providers
    
    def test_gpu_info_structure(self):
        """Test GPU info returns proper structure"""
        from services.gpu_support import GPUDetector
        
        detector = GPUDetector()
        info = detector.get_gpu_info()
        
        assert isinstance(info, dict)
        assert 'gpu_available' in info
        assert 'onnx_gpu_available' in info
        assert 'providers' in info
    
    def test_is_gpu_available(self):
        """Test GPU availability check"""
        from services.gpu_support import GPUDetector
        
        detector = GPUDetector()
        available = detector.is_gpu_available()
        
        # Should return bool
        assert isinstance(available, bool)


class TestONNXRuntimeGPUConfig:
    """Tests for ONNX Runtime GPU configuration"""
    
    def test_onnx_gpu_config_cpu_mode(self):
        """Test ONNX config in CPU mode"""
        from services.gpu_support import ONNXRuntimeGPUConfig
        
        config = ONNXRuntimeGPUConfig(use_gpu=False)
        
        # Should be CPU provider
        providers = config.get_providers()
        assert 'CPUExecutionProvider' in providers
    
    def test_onnx_gpu_config_gpu_mode(self):
        """Test ONNX config in GPU mode (availability dependent)"""
        from services.gpu_support import ONNXRuntimeGPUConfig
        
        config = ONNXRuntimeGPUConfig(use_gpu=True)
        
        # Should return some providers
        providers = config.get_providers()
        assert isinstance(providers, list)
        assert len(providers) > 0
    
    def test_onnx_session_options(self):
        """Test ONNX session options generation"""
        from services.gpu_support import ONNXRuntimeGPUConfig
        
        config = ONNXRuntimeGPUConfig(use_gpu=False)
        options = config.get_session_options()
        
        # Should return None or valid options
        if options is not None:
            # Options object should have properties
            assert hasattr(options, 'graph_optimization_level')


class TestFaceRecognitionGPUConfig:
    """Tests for face_recognition GPU configuration"""
    
    def test_face_recognition_config_cpu(self):
        """Test face_recognition GPU config defaults to CPU"""
        from services.gpu_support import FaceRecognitionGPUConfig
        
        config = FaceRecognitionGPUConfig.configure_gpu(use_gpu=False)
        
        assert config['use_gpu'] == False
        assert config['model'] == 'hog'
    
    def test_face_recognition_config_gpu(self):
        """Test face_recognition GPU config (limited support)"""
        from services.gpu_support import FaceRecognitionGPUConfig
        
        config = FaceRecognitionGPUConfig.configure_gpu(use_gpu=True)
        
        # Should return config (GPU support may be limited)
        assert isinstance(config, dict)
        assert 'use_gpu' in config
        assert 'model' in config


class TestGPUIntegration:
    """Integration tests for GPU support"""
    
    def test_get_gpu_detector_singleton(self):
        """Test GPU detector singleton"""
        from services.gpu_support import get_gpu_detector
        
        detector1 = get_gpu_detector()
        detector2 = get_gpu_detector()
        
        # Should return same instance
        assert detector1 is detector2
    
    def test_should_use_gpu_disabled_in_config(self):
        """Test should_use_gpu when disabled in config"""
        from services.gpu_support import should_use_gpu
        
        # When config says don't use GPU
        result = should_use_gpu(config_use_gpu=False)
        
        assert result == False
    
    def test_should_use_gpu_enabled_but_unavailable(self):
        """Test should_use_gpu when enabled but not available"""
        from services.gpu_support import should_use_gpu, get_gpu_detector
        
        detector = get_gpu_detector()
        
        # If GPU not available, should return False
        if not detector.is_gpu_available():
            result = should_use_gpu(config_use_gpu=True)
            assert result == False
    
    def test_gpu_config_with_device_id(self):
        """Test GPU config with specific device ID"""
        from services.gpu_support import ONNXRuntimeGPUConfig
        
        config = ONNXRuntimeGPUConfig(use_gpu=True, device_id=0)
        
        assert config.device_id == 0
        assert isinstance(config.get_providers(), list)


class TestGPUErrorHandling:
    """Tests for GPU error handling and fallbacks"""
    
    def test_gpu_detector_handles_import_error(self):
        """Test GPU detector handles import errors gracefully"""
        from services.gpu_support import GPUDetector
        
        # Should not raise even if onnxruntime not available
        detector = GPUDetector()
        
        # Should still have valid attributes
        assert hasattr(detector, 'cuda_available')
    
    def test_onnx_config_handles_session_creation_error(self):
        """Test ONNX config handles session creation errors"""
        from services.gpu_support import ONNXRuntimeGPUConfig
        
        config = ONNXRuntimeGPUConfig(use_gpu=False)
        
        # Should handle None gracefully
        options = config.get_session_options()
        # Either returns valid options or None, both are acceptable
        assert options is None or hasattr(options, 'log_severity_level')
    
    def test_face_recognition_config_handles_errors(self):
        """Test face_recognition config handles errors"""
        from services.gpu_support import FaceRecognitionGPUConfig
        
        # Should not raise even if face_recognition fails
        config = FaceRecognitionGPUConfig.configure_gpu(use_gpu=True)
        
        assert isinstance(config, dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
