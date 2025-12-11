# services/gpu_support.py
"""
GPU acceleration support for ONNX Runtime and face_recognition
Handles GPU detection, initialization, and fallback to CPU
"""

import logging
from typing import Dict, Any
import os

logger = logging.getLogger(__name__)


class GPUDetector:
    """Detect and configure GPU availability"""
    
    def __init__(self):
        self.cuda_available = False
        self.onnx_gpu_available = False
        self.gpu_info: Dict[str, Any] = {}
        self._detect_gpu()
    
    def _detect_gpu(self):
        """Detect GPU availability"""
        try:
            import onnxruntime as ort
            
            # Check available providers
            providers = ort.get_available_providers()
            logger.debug(f"Available ONNX providers: {providers}")
            
            # Check for CUDA or TensorRT
            self.onnx_gpu_available = any(
                provider in providers 
                for provider in ['CUDAExecutionProvider', 'TensorrtExecutionProvider']
            )
            
            if self.onnx_gpu_available:
                self.cuda_available = True
                self.gpu_info['onnx_providers'] = providers
                logger.info("[OK] GPU detected - ONNX Runtime GPU support available")
            else:
                logger.debug("No ONNX GPU providers available - Using CPU")
        
        except ImportError:
            logger.debug("ONNX Runtime not available for GPU detection")
        except Exception as e:
            logger.debug(f"GPU detection error: {e}")
    
    def get_onnx_providers(self, prefer_gpu: bool = False) -> list:
        """Get ONNX execution providers"""
        try:
            import onnxruntime as ort
            
            if prefer_gpu and self.onnx_gpu_available:
                # GPU providers first
                providers = ['CUDAExecutionProvider', 'TensorrtExecutionProvider']
                logger.debug(f"Using GPU providers for ONNX: {providers}")
            else:
                # CPU provider
                providers = ['CPUExecutionProvider']
                logger.debug("Using CPU provider for ONNX")
            
            return providers
        
        except Exception as e:
            logger.error(f"Error getting ONNX providers: {e}")
            return ['CPUExecutionProvider']
    
    def is_gpu_available(self) -> bool:
        """Check if GPU is available"""
        return self.cuda_available and self.onnx_gpu_available
    
    def get_gpu_info(self) -> Dict[str, Any]:
        """Get GPU information"""
        info = {
            'gpu_available': self.cuda_available,
            'onnx_gpu_available': self.onnx_gpu_available,
            'providers': self.gpu_info.get('onnx_providers', [])
        }
        
        # Try to get more detailed GPU info
        try:
            import onnxruntime as ort
            if hasattr(ort, 'get_device'):
                info['device'] = ort.get_device()
        except Exception:
            pass
        
        return info


class FaceRecognitionGPUConfig:
    """Configure face_recognition for GPU (if supported)"""
    
    @staticmethod
    def configure_gpu(use_gpu: bool = False) -> Dict[str, Any]:
        """Configure face_recognition GPU settings"""
        config = {
            'use_gpu': False,
            'num_jitters': 1,  # Default, can increase for accuracy
            'model': 'hog',     # Default, no GPU support in this version
            'note': 'GPU support depends on face_recognition version'
        }
        
        if use_gpu:
            logger.debug("Attempting GPU configuration for face_recognition")
            try:
                import face_recognition
                
                # Check if GPU support is available
                # Note: Standard face_recognition doesn't have GPU support
                # This is for future compatibility
                config['use_gpu'] = False
                config['model'] = 'hog'  # 'cnn' would be GPU-friendly if available
                
                logger.info("face_recognition configured (CPU mode - GPU support limited)")
            except Exception as e:
                logger.warning(f"GPU configuration for face_recognition failed: {e}")
        
        return config


class ONNXRuntimeGPUConfig:
    """Configure ONNX Runtime for GPU acceleration"""
    
    def __init__(self, use_gpu: bool = False, device_id: int = 0):
        self.use_gpu = use_gpu
        self.device_id = device_id
        self.detector = GPUDetector()
    
    def get_session_options(self):
        """Get ONNX Runtime session options for GPU"""
        try:
            import onnxruntime as ort
            
            options = ort.SessionOptions()
            
            # Configure logging
            options.log_severity_level = 2  # Warning level
            
            # Optimization settings
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            
            if self.use_gpu and self.detector.is_gpu_available():
                options.intra_op_num_threads = 1  # Recommended for GPU
                logger.info(f"[OK] ONNX Runtime GPU configured (device: {self.device_id})")
            else:
                # CPU optimization
                import os
                options.intra_op_num_threads = min(4, os.cpu_count() or 1)
                logger.debug("ONNX Runtime CPU optimized")
            
            return options
        
        except Exception as e:
            logger.error(f"Error configuring ONNX Runtime: {e}")
            return None
    
    def get_providers(self) -> list:
        """Get execution providers for ONNX Runtime"""
        return self.detector.get_onnx_providers(prefer_gpu=self.use_gpu)


# Global GPU detector instance
_gpu_detector = None


def get_gpu_detector() -> GPUDetector:
    """Get global GPU detector instance"""
    global _gpu_detector
    if _gpu_detector is None:
        _gpu_detector = GPUDetector()
        logger.debug("GPU detector initialized")
    return _gpu_detector


def should_use_gpu(config_use_gpu: bool) -> bool:
    """Determine if GPU should be used based on config and availability"""
    detector = get_gpu_detector()
    
    if not config_use_gpu:
        logger.debug("GPU disabled in configuration")
        return False
    
    if not detector.is_gpu_available():
        logger.warning("GPU requested but not available - falling back to CPU")
        return False
    
    logger.info("[OK] GPU enabled and available")
    return True
