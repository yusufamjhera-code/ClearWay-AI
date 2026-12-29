# -*- coding: utf-8 -*-
"""
ClearWay AI - Metrics Module
==============================
Performance and accuracy metrics tracking for evaluation.

Features:
- FPS and latency tracking
- Detection accuracy metrics (mAP)
- OCR precision/recall
- Statistical summaries

Author: ClearWay AI Team
License: MIT
"""

import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


class MetricsTracker:
    """
    Performance metrics tracker for the detection pipeline.
    
    Tracks FPS, latency, detection counts, and other metrics
    with rolling window statistics.
    
    Example:
        >>> tracker = MetricsTracker()
        >>> tracker.start_frame()
        >>> # ... processing ...
        >>> tracker.end_frame(num_detections=5)
        >>> print(tracker.fps)
    """
    
    def __init__(
        self,
        window_size: int = 100,
        report_interval: int = 100
    ):
        """
        Initialize the metrics tracker.
        
        Args:
            window_size: Size of rolling window for averages
            report_interval: Frames between automatic reports
        """
        self.window_size = window_size
        self.report_interval = report_interval
        
        # Timing metrics
        self._frame_times: Deque[float] = deque(maxlen=window_size)
        self._detection_times: Deque[float] = deque(maxlen=window_size)
        self._ocr_times: Deque[float] = deque(maxlen=window_size)
        self._tts_times: Deque[float] = deque(maxlen=window_size)
        
        # Count metrics
        self._total_frames = 0
        self._total_detections = 0
        self._total_ocr_extractions = 0
        self._total_speeches = 0
        
        # Current frame tracking
        self._frame_start: Optional[float] = None
        self._component_start: Optional[float] = None
        
        # Detection metrics
        self._detection_counts: Deque[int] = deque(maxlen=window_size)
        self._confidence_scores: Deque[float] = deque(maxlen=window_size * 10)
        
        # OCR metrics
        self._ocr_confidences: Deque[float] = deque(maxlen=window_size * 10)
        self._text_lengths: Deque[int] = deque(maxlen=window_size * 10)
        
        # Session timing
        self._session_start = time.time()
    
    def start_frame(self) -> None:
        """Mark the start of a new frame."""
        self._frame_start = time.perf_counter()
    
    def end_frame(
        self,
        num_detections: int = 0,
        detection_confidences: Optional[List[float]] = None
    ) -> None:
        """
        Mark the end of a frame and record metrics.
        
        Args:
            num_detections: Number of detections in this frame
            detection_confidences: List of confidence scores
        """
        if self._frame_start is None:
            return
        
        frame_time = time.perf_counter() - self._frame_start
        self._frame_times.append(frame_time)
        
        self._total_frames += 1
        self._total_detections += num_detections
        self._detection_counts.append(num_detections)
        
        if detection_confidences:
            self._confidence_scores.extend(detection_confidences)
        
        self._frame_start = None
        
        # Periodic reporting
        if self._total_frames % self.report_interval == 0:
            self._log_summary()
    
    def start_component(self, component: str) -> None:
        """Start timing a component (detection, ocr, tts)."""
        self._component_start = time.perf_counter()
    
    def end_component(self, component: str) -> None:
        """End timing a component."""
        if self._component_start is None:
            return
        
        elapsed = time.perf_counter() - self._component_start
        
        if component == "detection":
            self._detection_times.append(elapsed)
        elif component == "ocr":
            self._ocr_times.append(elapsed)
            self._total_ocr_extractions += 1
        elif component == "tts":
            self._tts_times.append(elapsed)
            self._total_speeches += 1
        
        self._component_start = None
    
    def record_ocr_result(
        self,
        text: str,
        confidence: float
    ) -> None:
        """
        Record OCR result metrics.
        
        Args:
            text: Extracted text
            confidence: OCR confidence score
        """
        self._ocr_confidences.append(confidence)
        self._text_lengths.append(len(text))
    
    @property
    def fps(self) -> float:
        """Current frames per second."""
        if not self._frame_times:
            return 0.0
        avg_time = sum(self._frame_times) / len(self._frame_times)
        return 1.0 / avg_time if avg_time > 0 else 0.0
    
    @property
    def avg_frame_time_ms(self) -> float:
        """Average frame processing time in milliseconds."""
        if not self._frame_times:
            return 0.0
        return (sum(self._frame_times) / len(self._frame_times)) * 1000
    
    @property
    def avg_detection_time_ms(self) -> float:
        """Average detection time in milliseconds."""
        if not self._detection_times:
            return 0.0
        return (sum(self._detection_times) / len(self._detection_times)) * 1000
    
    @property
    def avg_ocr_time_ms(self) -> float:
        """Average OCR time in milliseconds."""
        if not self._ocr_times:
            return 0.0
        return (sum(self._ocr_times) / len(self._ocr_times)) * 1000
    
    @property
    def avg_tts_time_ms(self) -> float:
        """Average TTS time in milliseconds."""
        if not self._tts_times:
            return 0.0
        return (sum(self._tts_times) / len(self._tts_times)) * 1000
    
    @property
    def avg_detections_per_frame(self) -> float:
        """Average number of detections per frame."""
        if not self._detection_counts:
            return 0.0
        return sum(self._detection_counts) / len(self._detection_counts)
    
    @property
    def avg_detection_confidence(self) -> float:
        """Average detection confidence score."""
        if not self._confidence_scores:
            return 0.0
        return sum(self._confidence_scores) / len(self._confidence_scores)
    
    @property
    def avg_ocr_confidence(self) -> float:
        """Average OCR confidence score."""
        if not self._ocr_confidences:
            return 0.0
        return sum(self._ocr_confidences) / len(self._ocr_confidences)
    
    @property
    def session_duration(self) -> float:
        """Session duration in seconds."""
        return time.time() - self._session_start
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive metrics summary.
        
        Returns:
            Dictionary of all metrics
        """
        return {
            "fps": round(self.fps, 2),
            "avg_frame_time_ms": round(self.avg_frame_time_ms, 2),
            "avg_detection_time_ms": round(self.avg_detection_time_ms, 2),
            "avg_ocr_time_ms": round(self.avg_ocr_time_ms, 2),
            "avg_tts_time_ms": round(self.avg_tts_time_ms, 2),
            "total_frames": self._total_frames,
            "total_detections": self._total_detections,
            "avg_detections_per_frame": round(self.avg_detections_per_frame, 2),
            "avg_detection_confidence": round(self.avg_detection_confidence, 3),
            "total_ocr_extractions": self._total_ocr_extractions,
            "avg_ocr_confidence": round(self.avg_ocr_confidence, 3),
            "total_speeches": self._total_speeches,
            "session_duration_sec": round(self.session_duration, 2)
        }
    
    def get_latency_percentiles(
        self,
        percentiles: List[int] = [50, 90, 95, 99]
    ) -> Dict[str, float]:
        """
        Get frame time percentiles.
        
        Args:
            percentiles: List of percentiles to compute
            
        Returns:
            Dictionary of percentile values in ms
        """
        if not self._frame_times:
            return {f"p{p}": 0.0 for p in percentiles}
        
        times_ms = [t * 1000 for t in self._frame_times]
        return {
            f"p{p}": round(np.percentile(times_ms, p), 2)
            for p in percentiles
        }
    
    def _log_summary(self) -> None:
        """Log metrics summary."""
        logger.info(
            f"Metrics: FPS={self.fps:.1f}, "
            f"Frame={self.avg_frame_time_ms:.1f}ms, "
            f"Det={self.avg_detection_time_ms:.1f}ms, "
            f"OCR={self.avg_ocr_time_ms:.1f}ms, "
            f"Detections={self._total_detections}"
        )
    
    def reset(self) -> None:
        """Reset all metrics."""
        self._frame_times.clear()
        self._detection_times.clear()
        self._ocr_times.clear()
        self._tts_times.clear()
        self._detection_counts.clear()
        self._confidence_scores.clear()
        self._ocr_confidences.clear()
        self._text_lengths.clear()
        
        self._total_frames = 0
        self._total_detections = 0
        self._total_ocr_extractions = 0
        self._total_speeches = 0
        
        self._session_start = time.time()
        
        logger.info("Metrics reset")


class DetectionEvaluator:
    """
    Evaluation metrics for detection accuracy.
    
    Computes mAP, precision, recall for detection evaluation.
    """
    
    @staticmethod
    def compute_iou(
        box1: Tuple[int, int, int, int],
        box2: Tuple[int, int, int, int]
    ) -> float:
        """
        Compute Intersection over Union between two boxes.
        
        Args:
            box1: First box (x1, y1, x2, y2)
            box2: Second box (x1, y1, x2, y2)
            
        Returns:
            IoU value (0 to 1)
        """
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    @staticmethod
    def compute_precision_recall(
        predictions: List[Dict],
        ground_truth: List[Dict],
        iou_threshold: float = 0.5
    ) -> Tuple[float, float]:
        """
        Compute precision and recall.
        
        Args:
            predictions: List of predicted boxes with confidence
            ground_truth: List of ground truth boxes
            iou_threshold: IoU threshold for matching
            
        Returns:
            Tuple of (precision, recall)
        """
        if not predictions:
            return 0.0, 0.0
        
        if not ground_truth:
            return 0.0, 1.0
        
        # Sort predictions by confidence
        predictions = sorted(predictions, key=lambda x: x.get("confidence", 0), reverse=True)
        
        matched_gt = set()
        true_positives = 0
        
        for pred in predictions:
            pred_box = pred["bbox"]
            best_iou = 0
            best_gt_idx = -1
            
            for i, gt in enumerate(ground_truth):
                if i in matched_gt:
                    continue
                
                iou = DetectionEvaluator.compute_iou(pred_box, gt["bbox"])
                
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = i
            
            if best_iou >= iou_threshold and best_gt_idx >= 0:
                true_positives += 1
                matched_gt.add(best_gt_idx)
        
        precision = true_positives / len(predictions)
        recall = true_positives / len(ground_truth)
        
        return precision, recall
    
    @staticmethod
    def compute_ap(
        precisions: List[float],
        recalls: List[float]
    ) -> float:
        """
        Compute Average Precision from precision-recall curve.
        
        Args:
            precisions: List of precision values
            recalls: List of recall values
            
        Returns:
            Average Precision value
        """
        if not precisions or not recalls:
            return 0.0
        
        # Sort by recall
        sorted_indices = np.argsort(recalls)
        recalls = np.array(recalls)[sorted_indices]
        precisions = np.array(precisions)[sorted_indices]
        
        # Compute AP using all points
        ap = 0.0
        prev_recall = 0.0
        
        for r, p in zip(recalls, precisions):
            ap += (r - prev_recall) * p
            prev_recall = r
        
        return ap


class OCREvaluator:
    """
    Evaluation metrics for OCR accuracy.
    """
    
    @staticmethod
    def compute_cer(
        prediction: str,
        ground_truth: str
    ) -> float:
        """
        Compute Character Error Rate.
        
        Args:
            prediction: Predicted text
            ground_truth: Ground truth text
            
        Returns:
            CER value (0 = perfect)
        """
        # Levenshtein distance
        m, n = len(prediction), len(ground_truth)
        
        if n == 0:
            return 0.0 if m == 0 else 1.0
        
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if prediction[i-1] == ground_truth[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1]) + 1
        
        return dp[m][n] / n
    
    @staticmethod
    def compute_wer(
        prediction: str,
        ground_truth: str
    ) -> float:
        """
        Compute Word Error Rate.
        
        Args:
            prediction: Predicted text
            ground_truth: Ground truth text
            
        Returns:
            WER value (0 = perfect)
        """
        pred_words = prediction.split()
        gt_words = ground_truth.split()
        
        return OCREvaluator.compute_cer(
            " ".join(pred_words),
            " ".join(gt_words)
        )
    
    @staticmethod
    def compute_accuracy(
        prediction: str,
        ground_truth: str
    ) -> float:
        """
        Compute exact match accuracy.
        
        Args:
            prediction: Predicted text
            ground_truth: Ground truth text
            
        Returns:
            1.0 if exact match, 0.0 otherwise
        """
        return 1.0 if prediction.strip().lower() == ground_truth.strip().lower() else 0.0
