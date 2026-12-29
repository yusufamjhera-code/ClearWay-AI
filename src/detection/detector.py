# -*- coding: utf-8 -*-
"""
ClearWay AI - Sign Detector Module
===================================
YOLOv8-based real-time sign detection with configurable thresholds
and support for custom trained models.

Features:
- Pretrained and custom model loading
- GPU/CPU inference with automatic device selection
- Confidence filtering and NMS
- Batch inference support
- Half-precision (FP16) support for faster GPU inference

Author: ClearWay AI Team
License: MIT
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.utils.logger import get_logger

logger = get_logger(__name__)


class Detection:
    """
    Data class representing a single detection result.
    
    Attributes:
        bbox: Bounding box coordinates (x1, y1, x2, y2)
        confidence: Detection confidence score
        class_id: Class index
        class_name: Human-readable class name
        frame_id: Frame number where detection occurred
    """
    
    def __init__(
        self,
        bbox: Tuple[int, int, int, int],
        confidence: float,
        class_id: int,
        class_name: str,
        frame_id: int = 0
    ):
        self.bbox = bbox
        self.confidence = confidence
        self.class_id = class_id
        self.class_name = class_name
        self.frame_id = frame_id
        self.ocr_text: Optional[str] = None
        self.ocr_confidence: Optional[float] = None
    
    @property
    def x1(self) -> int:
        return self.bbox[0]
    
    @property
    def y1(self) -> int:
        return self.bbox[1]
    
    @property
    def x2(self) -> int:
        return self.bbox[2]
    
    @property
    def y2(self) -> int:
        return self.bbox[3]
    
    @property
    def width(self) -> int:
        return self.x2 - self.x1
    
    @property
    def height(self) -> int:
        return self.y2 - self.y1
    
    @property
    def center(self) -> Tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)
    
    @property
    def area(self) -> int:
        return self.width * self.height
    
    def get_region(self, image: np.ndarray, padding: int = 0) -> np.ndarray:
        """
        Extract the detected region from an image with optional padding.
        
        Args:
            image: Source image (H, W, C)
            padding: Pixels to add around the detection box
            
        Returns:
            Cropped region as numpy array
        """
        h, w = image.shape[:2]
        x1 = max(0, self.x1 - padding)
        y1 = max(0, self.y1 - padding)
        x2 = min(w, self.x2 + padding)
        y2 = min(h, self.y2 + padding)
        return image[y1:y2, x1:x2].copy()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert detection to dictionary format."""
        return {
            "bbox": self.bbox,
            "confidence": self.confidence,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "frame_id": self.frame_id,
            "ocr_text": self.ocr_text,
            "ocr_confidence": self.ocr_confidence,
        }
    
    def __repr__(self) -> str:
        return (
            f"Detection(class={self.class_name}, "
            f"conf={self.confidence:.2f}, "
            f"bbox={self.bbox})"
        )


class SignDetector:
    """
    YOLOv8-based sign detector for real-time inference.
    
    This class wraps the Ultralytics YOLO model with additional
    functionality for sign detection including:
    - Automatic device selection (GPU/CPU)
    - Configurable confidence and NMS thresholds
    - Class filtering for sign-specific detection
    - Performance metrics tracking
    
    Example:
        >>> detector = SignDetector(model_path="yolov8n.pt")
        >>> detections = detector.detect(image)
        >>> for det in detections:
        ...     print(det.class_name, det.confidence)
    """
    
    # Common sign-related class names in COCO dataset
    SIGN_RELATED_CLASSES = {
        "stop sign", "traffic light", "parking meter",
        "bench", "fire hydrant"
    }
    
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = "auto",
        half_precision: bool = False,
        target_classes: Optional[List[int]] = None,
        verbose: bool = False
    ):
        """
        Initialize the sign detector.
        
        Args:
            model_path: Path to YOLO weights (.pt file)
            confidence_threshold: Minimum confidence for detections
            iou_threshold: IoU threshold for NMS
            device: Device to run inference on (auto/cpu/cuda/mps)
            half_precision: Use FP16 inference (GPU only)
            target_classes: List of class IDs to detect (None = all)
            verbose: Enable YOLO verbose output
        """
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.target_classes = target_classes
        self.half_precision = half_precision
        self.verbose = verbose
        
        # Determine device
        self.device = self._get_device(device)
        logger.info(f"Using device: {self.device}")
        
        # Load model
        self.model = self._load_model()
        
        # Performance tracking
        self._inference_times: List[float] = []
        self._frame_count = 0
        
        logger.info(
            f"SignDetector initialized with model: {self.model_path.name}, "
            f"conf={confidence_threshold}, iou={iou_threshold}"
        )
    
    def _get_device(self, device: str) -> str:
        """
        Determine the appropriate device for inference.
        
        Args:
            device: User-specified device preference
            
        Returns:
            Device string for PyTorch
        """
        if device != "auto":
            return device
        
        if torch.cuda.is_available():
            logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            logger.info("Apple Metal Performance Shaders (MPS) available")
            return "mps"
        else:
            logger.info("No GPU available, using CPU")
            return "cpu"
    
    def _load_model(self) -> YOLO:
        """
        Load the YOLO model from weights file.
        
        Returns:
            Loaded YOLO model
            
        Raises:
            FileNotFoundError: If model file doesn't exist
            RuntimeError: If model loading fails
        """
        try:
            # YOLO will download pretrained weights if path doesn't exist
            # but is a known model name (e.g., "yolov8n.pt")
            model = YOLO(str(self.model_path))
            
            # Move model to device
            model.to(self.device)
            
            # Log model info
            logger.info(f"Model loaded: {len(model.names)} classes")
            logger.debug(f"Class names: {model.names}")
            
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise RuntimeError(f"Model loading failed: {e}")
    
    def detect(
        self,
        image: np.ndarray,
        return_annotated: bool = False
    ) -> Union[List[Detection], Tuple[List[Detection], np.ndarray]]:
        """
        Run detection on a single image.
        
        Args:
            image: Input image (BGR format, H x W x C)
            return_annotated: If True, also return annotated image
            
        Returns:
            List of Detection objects, and optionally the annotated image
        """
        self._frame_count += 1
        start_time = time.perf_counter()
        
        try:
            # Run inference
            results = self.model(
                image,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                classes=self.target_classes,
                verbose=self.verbose,
                half=self.half_precision and self.device != "cpu"
            )
            
            # Parse results
            detections = self._parse_results(results[0])
            
            # Track inference time
            inference_time = time.perf_counter() - start_time
            self._inference_times.append(inference_time)
            
            # Keep only recent timings for rolling average
            if len(self._inference_times) > 100:
                self._inference_times = self._inference_times[-100:]
            
            if return_annotated:
                annotated = results[0].plot()
                return detections, annotated
            
            return detections
            
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return [] if not return_annotated else ([], image.copy())
    
    def detect_batch(
        self,
        images: List[np.ndarray]
    ) -> List[List[Detection]]:
        """
        Run detection on a batch of images.
        
        Args:
            images: List of input images (BGR format)
            
        Returns:
            List of detection lists, one per image
        """
        start_time = time.perf_counter()
        
        try:
            results = self.model(
                images,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                classes=self.target_classes,
                verbose=self.verbose,
                half=self.half_precision and self.device != "cpu"
            )
            
            batch_detections = [
                self._parse_results(result) for result in results
            ]
            
            inference_time = time.perf_counter() - start_time
            logger.debug(
                f"Batch inference: {len(images)} images in "
                f"{inference_time*1000:.1f}ms"
            )
            
            return batch_detections
            
        except Exception as e:
            logger.error(f"Batch detection failed: {e}")
            return [[] for _ in images]
    
    def _parse_results(self, result) -> List[Detection]:
        """
        Parse YOLO results into Detection objects.
        
        Args:
            result: Single YOLO result object
            
        Returns:
            List of Detection objects
        """
        detections = []
        
        if result.boxes is None or len(result.boxes) == 0:
            return detections
        
        boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)
        
        for bbox, conf, cls_id in zip(boxes, confidences, class_ids):
            class_name = self.model.names.get(cls_id, f"class_{cls_id}")
            
            detection = Detection(
                bbox=(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])),
                confidence=float(conf),
                class_id=int(cls_id),
                class_name=class_name,
                frame_id=self._frame_count
            )
            
            detections.append(detection)
        
        # Sort by confidence (highest first)
        detections.sort(key=lambda d: d.confidence, reverse=True)
        
        return detections
    
    def filter_sign_detections(
        self,
        detections: List[Detection],
        min_area: int = 500,
        aspect_ratio_range: Tuple[float, float] = (0.3, 3.0)
    ) -> List[Detection]:
        """
        Filter detections to keep only likely sign regions.
        
        Args:
            detections: List of raw detections
            min_area: Minimum bounding box area in pixels
            aspect_ratio_range: Valid aspect ratio range (w/h)
            
        Returns:
            Filtered list of detections
        """
        filtered = []
        
        for det in detections:
            # Check minimum area
            if det.area < min_area:
                continue
            
            # Check aspect ratio
            aspect_ratio = det.width / max(det.height, 1)
            if not (aspect_ratio_range[0] <= aspect_ratio <= aspect_ratio_range[1]):
                continue
            
            filtered.append(det)
        
        return filtered
    
    @property
    def fps(self) -> float:
        """Calculate current frames per second."""
        if not self._inference_times:
            return 0.0
        avg_time = sum(self._inference_times) / len(self._inference_times)
        return 1.0 / avg_time if avg_time > 0 else 0.0
    
    @property
    def avg_inference_time_ms(self) -> float:
        """Get average inference time in milliseconds."""
        if not self._inference_times:
            return 0.0
        return (sum(self._inference_times) / len(self._inference_times)) * 1000
    
    @property
    def class_names(self) -> Dict[int, str]:
        """Get mapping of class IDs to names."""
        return self.model.names
    
    def reset_metrics(self) -> None:
        """Reset performance tracking metrics."""
        self._inference_times.clear()
        self._frame_count = 0
    
    def export(
        self,
        format: str = "onnx",
        output_path: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Export model to different formats for deployment.
        
        Args:
            format: Export format (onnx, tflite, torchscript, etc.)
            output_path: Custom output path (optional)
            **kwargs: Additional export arguments
            
        Returns:
            Path to exported model
        """
        logger.info(f"Exporting model to {format} format...")
        
        export_path = self.model.export(format=format, **kwargs)
        
        if output_path:
            import shutil
            shutil.move(export_path, output_path)
            export_path = output_path
        
        logger.info(f"Model exported to: {export_path}")
        return export_path
    
    def warmup(self, image_size: Tuple[int, int] = (640, 640)) -> None:
        """
        Warm up the model with a dummy inference.
        
        Args:
            image_size: Size of dummy image (width, height)
        """
        logger.info("Warming up model...")
        dummy_image = np.zeros((*image_size[::-1], 3), dtype=np.uint8)
        
        for _ in range(3):
            self.detect(dummy_image)
        
        # Reset metrics after warmup
        self.reset_metrics()
        logger.info("Model warmup complete")
    
    def __repr__(self) -> str:
        return (
            f"SignDetector(model={self.model_path.name}, "
            f"device={self.device}, "
            f"conf={self.confidence_threshold}, "
            f"classes={len(self.class_names)})"
        )
