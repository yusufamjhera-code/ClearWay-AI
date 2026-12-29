#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ClearWay AI - Main Real-Time Detection Pipeline
=================================================
End-to-end real-time sign detection with OCR and audio feedback.

This script implements the complete pipeline:
    Camera → Sign Detection → OCR → Text-to-Speech

Usage:
    python main.py                      # Default webcam
    python main.py --source 1           # Specific camera
    python main.py --source video.mp4   # Video file
    python main.py --no-speak           # Disable audio

Author: ClearWay AI Team
License: MIT
"""

import argparse
import signal
import sys
import time
import threading
import queue
from pathlib import Path
from typing import List, Optional, Dict, Any

import cv2
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.detection import SignDetector, ImagePreprocessor
from src.ocr import TextExtractor, TextPostprocessor
from src.tts import Speaker
from src.tracking import ObjectTracker
from src.tracking.distance_estimator import DistanceEstimator
from src.utils import get_logger, load_config, MetricsTracker, Visualizer

logger = get_logger(__name__)


class SignDetectionPipeline:
    """
    Real-time sign detection pipeline with OCR and TTS.
    
    This class orchestrates the complete detection pipeline,
    managing camera input, detection, OCR, and audio feedback.
    """
    
    def __init__(
        self,
        config_path: str = "config.yaml",
        source: int = 0,
        enable_tts: bool = True,
        enable_display: bool = True,
        enable_ocr: bool = True,
        fast_mode: bool = False
    ):
        """
        Initialize the detection pipeline.
        
        Args:
            config_path: Path to configuration file
            source: Camera index or video file path
            enable_tts: Enable text-to-speech output
            enable_display: Enable visualization window
            enable_ocr: Enable OCR text extraction (slow, disable for faster FPS)
            fast_mode: Skip OCR entirely for maximum FPS
        """
        logger.info("Initializing ClearWay AI Detection Pipeline...")
        
        # Load configuration
        try:
            self.config = load_config(config_path)
            logger.info(f"Configuration loaded from: {config_path}")
        except FileNotFoundError:
            logger.warning("Config file not found, using defaults")
            self.config = {}
        
        self.source = source
        self.enable_tts = enable_tts
        self.enable_display = enable_display
        self.enable_ocr = enable_ocr and not fast_mode  # Fast mode disables OCR
        self.fast_mode = fast_mode
        
        if fast_mode:
            logger.info("Fast mode enabled - OCR disabled for maximum FPS")
        
        # Initialize components
        self._init_detector()
        
        # Skip OCR in fast mode
        if not fast_mode:
            self._init_ocr()
        else:
            self.text_extractor = None
            self.text_postprocessor = None
            self.image_preprocessor = None
        
        # Skip Speaker class in fast mode (we use direct TTS instead)
        if not fast_mode:
            self._init_tts()
        else:
            self.speaker = None
        
        self._init_visualizer()
        self._init_metrics()
        
        # Initialize camera
        self.cap: Optional[cv2.VideoCapture] = None
        
        # Pipeline state
        self._running = False
        self._frame_count = 0
        self._detection_interval = self.config.get("pipeline", {}).get("detection_interval", 5)  # Run detection every 5 frames for smooth camera
        self._ocr_interval = self.config.get("pipeline", {}).get("ocr_interval", 30)
        
        # Track processed texts to avoid duplicates
        self._recent_texts: List[str] = []
        self._duplicate_threshold = self.config.get("pipeline", {}).get("duplicate_threshold", 0.8)
        
        # Object tracking - prevents duplicate announcements
        self.tracker = ObjectTracker(
            iou_threshold=0.3,
            max_frames_lost=2,  # Remove tracks almost instantly when object leaves frame
            min_hits_to_confirm=4  # Must be seen 4 frames before announcing
        )
        
        # Distance estimation
        cam_config = self.config.get("camera", {})
        self.distance_estimator = DistanceEstimator(
            frame_width=cam_config.get("width", 1920),
            frame_height=cam_config.get("height", 1080)
        )
        
        # ── Unified TTS: single speech queue to prevent voice overlap ──
        self._speech_queue_unified: queue.Queue = queue.Queue(maxsize=10)
        self._speech_thread: Optional[threading.Thread] = None
        self._speech_running = False
        self._last_speech_time = 0.0
        self._speech_interval = 2.0  # Minimum seconds between speeches
        self._current_say_process = None  # Track active 'say' process
        self._start_speech_worker()
        
        # Async OCR processing
        self._ocr_queue: queue.Queue = queue.Queue(maxsize=2)  # Limit queue size
        self._ocr_results: Dict[int, Any] = {}  # Store results by detection ID
        self._ocr_thread: Optional[threading.Thread] = None
        self._ocr_running = False
        self._pending_ocr_count = 0
        self._last_detections: list = []  # Cache last detections for OCR results
        
        # Cached tracks for smooth drawing between detection frames
        self._cached_tracks: list = []
        
        logger.info("Pipeline initialization complete (tracking + distance estimation enabled)")
    
    def _init_detector(self) -> None:
        """Initialize the sign detector."""
        det_config = self.config.get("detection", {})
        
        self.detector = SignDetector(
            model_path=det_config.get("model_path", "yolov8n.pt"),
            confidence_threshold=det_config.get("confidence_threshold", 0.5),
            iou_threshold=det_config.get("iou_threshold", 0.45),
            device=det_config.get("device", "auto"),
            half_precision=det_config.get("half_precision", False)
        )
        
        # Warmup detector
        self.detector.warmup()
    
    def _init_ocr(self) -> None:
        """Initialize OCR components."""
        ocr_config = self.config.get("ocr", {})
        
        self.text_extractor = TextExtractor(
            engine=ocr_config.get("engine", "easyocr"),
            languages=ocr_config.get("languages", ["en"]),
            gpu=ocr_config.get("easyocr", {}).get("gpu", True),
            min_confidence=ocr_config.get("min_confidence", 0.3)
        )
        
        tts_config = self.config.get("tts", {})
        self.text_postprocessor = TextPostprocessor(
            expand_abbreviations=tts_config.get("expand_abbreviations", True),
            abbreviations=tts_config.get("abbreviations", {}),
            min_text_length=ocr_config.get("min_text_length", 2),
            max_text_length=ocr_config.get("max_text_length", 200)
        )
        
        self.image_preprocessor = ImagePreprocessor()
    
    def _init_tts(self) -> None:
        """Initialize text-to-speech."""
        if not self.enable_tts:
            self.speaker = None
            return
        
        tts_config = self.config.get("tts", {})
        
        self.speaker = Speaker(
            engine=tts_config.get("engine", "pyttsx3"),
            rate=tts_config.get("rate", 150),
            volume=tts_config.get("volume", 1.0),
            speak_interval=tts_config.get("speak_interval", 3.0),
            enabled=tts_config.get("enabled", True)
        )
    
    def _init_visualizer(self) -> None:
        """Initialize visualization."""
        vis_config = self.config.get("visualization", {})
        
        self.visualizer = Visualizer(
            box_color=tuple(vis_config.get("box_color", [0, 255, 0])),
            text_color=tuple(vis_config.get("text_color", [255, 255, 255])),
            font_scale=vis_config.get("font_scale", 0.6),
            box_thickness=vis_config.get("box_thickness", 2)
        )
        
        self.window_name = vis_config.get("window_name", "ClearWay AI - Sign Detection")
    
    def _init_metrics(self) -> None:
        """Initialize metrics tracking."""
        self.metrics = MetricsTracker(window_size=100)
    
    def _start_speech_worker(self) -> None:
        """Start the unified speech worker thread."""
        if not self.enable_tts:
            return
        self._speech_running = True
        self._speech_thread = threading.Thread(
            target=self._speech_worker_loop, daemon=True, name="UnifiedTTS"
        )
        self._speech_thread.start()
        logger.info("Unified speech worker started (serialized, non-blocking)")
    
    def _speech_worker_loop(self) -> None:
        """Background thread: speaks one message at a time, waits for it to finish."""
        import subprocess
        import platform
        
        while self._speech_running:
            try:
                text = self._speech_queue_unified.get(timeout=0.3)
                if text is None:
                    break
                
                # Rate limiting
                elapsed = time.time() - self._last_speech_time
                if elapsed < self._speech_interval:
                    time.sleep(self._speech_interval - elapsed)
                
                # Speak and WAIT for completion — prevents voice overlap
                try:
                    if platform.system() == "Darwin":
                        proc = subprocess.Popen(
                            ["say", "-r", "200", text],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL
                        )
                        self._current_say_process = proc
                        proc.wait()  # Block THIS thread until speech finishes
                        self._current_say_process = None
                    elif platform.system() == "Windows":
                        safe_text = text.replace('"', '\\"').replace("'", "\\'")
                        ps_command = f'''Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate = 2; $s.Speak("{safe_text}")'''
                        proc = subprocess.Popen(
                            ["powershell", "-WindowStyle", "Hidden", "-Command", ps_command],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NO_WINDOW
                        )
                        proc.wait()
                    else:
                        proc = subprocess.Popen(
                            ["espeak", text],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL
                        )
                        proc.wait()
                    
                    self._last_speech_time = time.time()
                    logger.debug(f"Spoke: {text}")
                except Exception as e:
                    logger.error(f"Speech failed: {e}")
                
            except queue.Empty:
                continue
    
    def _clear_speech_queue(self) -> None:
        """Clear all pending speech items so we don't speak about disappeared objects."""
        try:
            while not self._speech_queue_unified.empty():
                self._speech_queue_unified.get_nowait()
        except queue.Empty:
            pass
    
    def _speak_direct(self, text: str) -> None:
        """
        Queue text for speech (non-blocking, serialized via background thread).
        This NEVER blocks the main thread.
        """
        if not self.enable_tts:
            return
        try:
            # Clear old items first — only latest speech matters
            self._clear_speech_queue()
            self._speech_queue_unified.put_nowait(text)
        except queue.Full:
            logger.debug(f"Speech queue full, dropping: {text[:30]}")
    
    def _init_camera(self) -> bool:
        """
        Initialize camera/video capture with multiple backend fallbacks.
        
        Returns:
            True if successful, False otherwise
        """
        logger.info(f"Opening video source: {self.source}")
        
        # For video files
        if isinstance(self.source, str):
            source_path = Path(self.source)
            if source_path.exists():
                self.cap = cv2.VideoCapture(str(self.source))
                if self.cap.isOpened():
                    logger.info(f"Opened video file: {self.source}")
                    return True
            logger.error(f"Video file not found: {self.source}")
            return False
        
        # For webcam - try multiple backends based on platform
        camera_index = int(self.source)
        import platform
        if platform.system() == "Darwin":  # macOS
            backends = [
                (cv2.CAP_AVFOUNDATION, "AVFoundation"),
                (cv2.CAP_ANY, "Auto"),
            ]
        elif platform.system() == "Windows":
            backends = [
                (cv2.CAP_MSMF, "Media Foundation"),
                (cv2.CAP_DSHOW, "DirectShow"),
                (cv2.CAP_ANY, "Auto"),
            ]
        else:  # Linux
            backends = [
                (cv2.CAP_V4L2, "V4L2"),
                (cv2.CAP_ANY, "Auto"),
            ]
        
        # First, detect available cameras
        available_cameras = self._detect_available_cameras()
        if available_cameras:
            logger.info(f"Available cameras: {available_cameras}")
        else:
            logger.warning("No cameras detected on system!")
            self._print_camera_help()
            return False
        
        # Try different backends
        for backend, backend_name in backends:
            logger.info(f"Trying camera {camera_index} with {backend_name} backend...")
            self.cap = cv2.VideoCapture(camera_index, backend)
            
            if self.cap.isOpened():
                # Verify we can actually read a frame
                ret, test_frame = self.cap.read()
                if ret and test_frame is not None:
                    logger.info(f"Successfully opened camera with {backend_name} backend")
                    break
                else:
                    self.cap.release()
                    logger.warning(f"{backend_name} opened but couldn't read frame")
            else:
                logger.warning(f"Failed to open with {backend_name}")
        
        if not self.cap or not self.cap.isOpened():
            logger.error(f"Failed to open camera {camera_index}")
            self._print_camera_help()
            return False
        
        # Set camera properties - use conservative defaults for compatibility
        cam_config = self.config.get("camera", {})
        
        # Try to set requested resolution, but camera may use different values
        try:
            # Use 640x480 as default for better compatibility
            target_width = cam_config.get("width", 640)
            target_height = cam_config.get("height", 480)
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_height)
            self.cap.set(cv2.CAP_PROP_FPS, cam_config.get("fps", 30))
        except Exception as e:
            logger.warning(f"Could not set camera properties: {e}")
        
        # Get actual properties
        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        
        logger.info(f"Camera opened: {actual_width}x{actual_height} @ {actual_fps}fps")
        
        # Skip warmup to avoid compatibility issues on some laptops
        # The first few frames in the main loop will serve as warmup
        
        return True
    
    def _detect_available_cameras(self, max_cameras: int = 5) -> List[int]:
        """
        Detect available camera indices.
        
        Args:
            max_cameras: Maximum number of cameras to check
            
        Returns:
            List of available camera indices
        """
        import platform
        available = []
        consecutive_failures = 0
        
        # Choose backend based on platform
        if platform.system() == "Darwin":  # macOS
            backend = cv2.CAP_AVFOUNDATION
        elif platform.system() == "Windows":
            backend = cv2.CAP_MSMF
        else:  # Linux
            backend = cv2.CAP_V4L2
        
        for i in range(max_cameras):
            cap = cv2.VideoCapture(i, backend)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    available.append(i)
                    consecutive_failures = 0
                    # For most users, camera 0 is sufficient - stop early
                    if i == self.source:
                        cap.release()
                        break
                cap.release()
            else:
                consecutive_failures += 1
                # Stop if we've had 2 consecutive failures after finding at least one camera
                if consecutive_failures >= 2 and available:
                    break
        return available
    
    def _print_camera_help(self) -> None:
        """Print helpful camera troubleshooting information."""
        logger.error("=" * 60)
        logger.error("CAMERA TROUBLESHOOTING:")
        logger.error("=" * 60)
        logger.error("1. Check if your webcam is connected")
        logger.error("2. Close other apps using the camera (Zoom, Teams, etc.)")
        logger.error("3. Try a different camera index: python main.py --source 1")
        logger.error("4. Use a video file: python main.py --source video.mp4")
        logger.error("5. Run demo mode: python main.py --demo")
        logger.error("=" * 60)
    
    def run(self) -> None:
        """Start the real-time detection pipeline."""
        logger.info("Starting ClearWay AI detection pipeline...")
        
        # Initialize camera
        if not self._init_camera():
            logger.error("Failed to initialize camera. Exiting.")
            return
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        self._running = True
        
        try:
            while self._running:
                # Start frame timing
                self.metrics.start_frame()
                
                # Read frame
                ret, frame = self.cap.read()
                
                if not ret:
                    if isinstance(self.source, str):
                        logger.info("End of video file")
                        break
                    logger.warning("Failed to read frame")
                    continue
                
                self._frame_count += 1
                
                # Process frame
                annotated_frame = self._process_frame(frame)
                
                # End frame timing
                self.metrics.end_frame()
                
                # Display results
                if self.enable_display:
                    annotated_frame = self.visualizer.draw_fps(
                        annotated_frame,
                        self.metrics.fps
                    )
                    
                    cv2.imshow(self.window_name, annotated_frame)
                    
                    # Check for exit key
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:  # 'q' or ESC
                        logger.info("Exit requested by user")
                        break
                    elif key == ord('s'):
                        # Save screenshot
                        self._save_screenshot(annotated_frame)
                    elif key == ord('m'):
                        # Toggle audio
                        self._toggle_audio()
        
        except Exception as e:
            logger.exception(f"Pipeline error: {e}")
        
        finally:
            self._cleanup()
    
    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a single frame through the pipeline.
        Detection runs every N frames; bounding boxes are drawn EVERY frame using cached tracks.
        
        Args:
            frame: Input frame (BGR)
            
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        h, w = frame.shape[:2]
        
        # Run detection only at specified interval (every 3rd frame)
        if self._frame_count % self._detection_interval == 0:
            self.metrics.start_component("detection")
            detections = self.detector.detect(frame)
            self.metrics.end_component("detection")
            
            # Filter detections
            detections = self.detector.filter_sign_detections(
                detections,
                min_area=200,
                aspect_ratio_range=(0.1, 10.0)
            )
            
            # Update object tracker
            self._cached_tracks = self.tracker.update(detections, w, h)
            
            # Clear any stale speech — only speak about what's currently visible
            self._clear_speech_queue()
            
            # Announce NEW objects only (tracking prevents duplicates)
            if self.enable_tts:
                self._announce_tracked_objects(self._cached_tracks, w, h)
            
            # Run OCR on detections (if enabled)
            if self.enable_ocr and detections and self._frame_count % self._ocr_interval == 0:
                self._process_ocr(frame, detections)
            
            # Disabled fullframe OCR — it picks up random background text
            # if self.enable_ocr and self._frame_count % 60 == 0:
            #     self._process_fullframe_ocr(frame)
            
            # Update metrics
            self.metrics.end_frame(
                num_detections=len(detections),
                detection_confidences=[d.confidence for d in detections]
            )
        
        # ALWAYS draw bounding boxes and object list — but only for CURRENTLY VISIBLE tracks
        visible_tracks = [t for t in self._cached_tracks if t.frames_since_seen == 0]
        if visible_tracks:
            annotated = self._draw_tracked_detections(annotated, visible_tracks, w, h)
            annotated = self._draw_object_list(annotated, visible_tracks, w, h)
        
        return annotated
    
    def _announce_tracked_objects(self, tracks: list, frame_width: int, frame_height: int) -> None:
        """
        Announce objects using tracking.
        Only announces objects that are CURRENTLY in the active tracks list.
        """
        # Get currently visible track IDs
        visible_track_ids = {t.track_id for t in tracks}
        
        # Get tracks that just reached confirmation threshold
        newly_confirmed = self.tracker.get_newly_confirmed()
        
        for track in newly_confirmed:
            # ONLY announce if still in the current visible tracks
            if track.track_id not in visible_track_ids:
                continue
            
            # Build announcement with distance and position
            position = self.tracker.get_position_description(track, frame_width, frame_height)
            announcement = self.distance_estimator.build_announcement(
                track.class_name,
                track.bbox,
                position
            )
            
            track.announced = True
            logger.info(f"Announcing [Track #{track.track_id}]: {announcement}")
            self._speak_direct(announcement)
    
    def _draw_tracked_detections(
        self,
        frame: np.ndarray,
        tracks: list,
        frame_width: int,
        frame_height: int
    ) -> np.ndarray:
        """
        Draw tracked detections with IDs and distance on frame.
        
        Args:
            frame: Frame to draw on
            tracks: List of active Track objects
            frame_width: Frame width
            frame_height: Frame height
            
        Returns:
            Annotated frame
        """
        for track in tracks:
            x1, y1, x2, y2 = [int(v) for v in track.bbox]
            
            # Color based on track age (green = new, blue = established)
            if track.frames_seen < 5:
                color = (0, 255, 0)  # Green for new
            else:
                color = (255, 180, 0)  # Blue for established
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Build label with track ID, class, confidence, and distance
            distance = self.distance_estimator.estimate(track.class_name, track.bbox)
            dist_str = f" {distance:.1f}m" if distance else ""
            position = self.tracker.get_position_description(track, frame_width, frame_height)
            
            label = f"#{track.track_id} {track.class_name} {track.confidence:.0%}{dist_str}"
            
            # Draw label background
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                frame,
                (x1, y1 - label_h - baseline - 5),
                (x1 + label_w, y1),
                color, -1
            )
            cv2.putText(
                frame, label,
                (x1, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 0), 2
            )
            
            # Draw position indicator below box
            pos_label = f"{position}{dist_str}"
            cv2.putText(
                frame, pos_label,
                (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1
            )
        
        # Draw tracking stats in corner
        stats = f"Tracks: {self.tracker.active_count} | Total: {self.tracker.total_tracks_created}"
        cv2.putText(
            frame, stats,
            (10, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (0, 255, 255), 1
        )
        
        return frame
    
    def _draw_object_list(
        self,
        frame: np.ndarray,
        tracks: list,
        frame_width: int,
        frame_height: int
    ) -> np.ndarray:
        """
        Draw a panel on the left side listing all detected objects.
        
        Args:
            frame: Frame to draw on
            tracks: List of active Track objects
            frame_width: Frame width
            frame_height: Frame height
            
        Returns:
            Annotated frame
        """
        if not tracks:
            return frame
        
        # Panel dimensions
        panel_width = 320
        line_height = 28
        header_height = 40
        panel_height = header_height + len(tracks) * line_height + 10
        panel_height = min(panel_height, frame_height - 20)
        
        # Semi-transparent dark background
        overlay = frame.copy()
        cv2.rectangle(overlay, (5, 5), (5 + panel_width, 5 + panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Header
        cv2.putText(
            frame, f"DETECTED OBJECTS ({len(tracks)})",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (0, 255, 255), 2
        )
        
        # Draw horizontal line under header
        cv2.line(frame, (10, 38), (5 + panel_width - 5, 38), (0, 255, 255), 1)
        
        # List each object
        y_pos = header_height + 15
        for i, track in enumerate(tracks):
            if y_pos > panel_height:
                break
            
            # Distance
            distance = self.distance_estimator.estimate(track.class_name, track.bbox)
            dist_str = f"{distance:.1f}m" if distance else "--"
            
            # Position
            position = self.tracker.get_position_description(track, frame_width, frame_height)
            pos_short = "L" if "left" in position else ("R" if "right" in position else "C")
            
            # Color dot based on confidence
            conf = track.confidence
            if conf >= 0.5:
                dot_color = (0, 255, 0)  # Green = high
            elif conf >= 0.3:
                dot_color = (0, 200, 255)  # Orange = medium
            else:
                dot_color = (0, 100, 255)  # Red = low
            
            # Draw dot
            cv2.circle(frame, (20, y_pos - 4), 5, dot_color, -1)
            
            # Object name + details
            label = f"{track.class_name}"
            detail = f"{dist_str} {pos_short} {conf:.0%}"
            
            cv2.putText(
                frame, label,
                (32, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1
            )
            cv2.putText(
                frame, detail,
                (200, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (180, 180, 180), 1
            )
            
            y_pos += line_height
        
        return frame
    
    def _process_ocr(self, frame: np.ndarray, detections: list) -> None:
        """
        Queue OCR processing in background thread (non-blocking).
        
        Args:
            frame: Original frame
            detections: List of detections
        """
        # Start OCR worker thread if not running
        if not self._ocr_running and self.text_extractor:
            self._start_ocr_worker()
        
        # Cache detections for when results come back
        self._last_detections = detections
        
        # Queue regions for async OCR processing
        for i, det in enumerate(detections):
            # Crop detection region
            region = det.get_region(frame, padding=5)
            
            if region.size == 0:
                continue
            
            # Preprocess for OCR (this is fast)
            processed_region = self.image_preprocessor.prepare_for_ocr(region)
            
            # Try to queue for async processing (non-blocking)
            try:
                self._ocr_queue.put_nowait({
                    'region': processed_region.copy(),
                    'det_index': i,
                    'frame_num': self._frame_count
                })
                self._pending_ocr_count += 1
            except queue.Full:
                # Queue is full, skip this frame's OCR
                logger.debug("OCR queue full, skipping frame")
                break
        
        # Check for completed OCR results and apply them
        self._apply_ocr_results(detections)
    
    def _process_fullframe_ocr(self, frame: np.ndarray) -> None:
        """
        Run OCR on the center portion of the full frame.
        This catches text from phones, papers, screens, etc. that aren't detected as signs.
        
        Args:
            frame: Full camera frame
        """
        if not self.text_extractor:
            return
        
        # Start OCR worker thread if not running
        if not self._ocr_running:
            self._start_ocr_worker()
        
        # Use center 80% of frame
        h, w = frame.shape[:2]
        margin_x = int(w * 0.1)
        margin_y = int(h * 0.1)
        center_region = frame[margin_y:h-margin_y, margin_x:w-margin_x]
        
        if center_region.size == 0:
            return
        
        # For 1080p frames, no need to upscale - already high res
        # Just enhance contrast with CLAHE (fast: ~1ms)
        lab = cv2.cvtColor(center_region, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(l_channel)
        processed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Queue for async processing with special index -1 for fullframe
        try:
            self._ocr_queue.put_nowait({
                'region': processed,
                'det_index': -1,  # Special index for fullframe OCR
                'frame_num': self._frame_count,
                'fullframe': True
            })
            logger.debug("Queued fullframe OCR")
        except queue.Full:
            pass
    
    def _start_ocr_worker(self) -> None:
        """Start the background OCR worker thread."""
        if self._ocr_thread is not None and self._ocr_thread.is_alive():
            return
        
        self._ocr_running = True
        self._ocr_thread = threading.Thread(target=self._ocr_worker, daemon=True)
        self._ocr_thread.start()
        logger.info("Started async OCR worker thread")
    
    def _ocr_worker(self) -> None:
        """Background thread that processes OCR requests."""
        while self._ocr_running:
            try:
                # Wait for work with timeout
                task = self._ocr_queue.get(timeout=0.5)
                
                if task is None:  # Shutdown signal
                    break
                
                region = task['region']
                det_index = task['det_index']
                frame_num = task['frame_num']
                
                # Skip old frames (more than 30 frames old)
                if self._frame_count - frame_num > 30:
                    self._pending_ocr_count = max(0, self._pending_ocr_count - 1)
                    continue
                
                # Run OCR (the slow part)
                ocr_results = self.text_extractor.extract(region)
                
                if ocr_results:
                    raw_text = self.text_extractor.get_combined_text(ocr_results)
                    clean_text = self.text_postprocessor.process(raw_text)
                    
                    if clean_text:
                        # Check if this is fullframe OCR
                        is_fullframe = task.get('fullframe', False)
                        
                        if is_fullframe:
                            # For fullframe OCR, speak the text directly
                            logger.info(f"Fullframe OCR found: {clean_text[:50]}...")
                            # Store with special key for fullframe
                            self._ocr_results['fullframe'] = {
                                'text': clean_text,
                                'confidence': ocr_results[0].confidence,
                                'frame_num': frame_num
                            }
                        else:
                            # Store result for main thread to pick up
                            self._ocr_results[det_index] = {
                                'text': clean_text,
                                'confidence': ocr_results[0].confidence,
                                'frame_num': frame_num
                            }
                            logger.debug(f"OCR result: {clean_text[:30]}...")
                
                self._pending_ocr_count = max(0, self._pending_ocr_count - 1)
                
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"OCR worker error: {e}")
                self._pending_ocr_count = max(0, self._pending_ocr_count - 1)
        
        logger.info("OCR worker thread stopped")
    
    def _apply_ocr_results(self, detections: list) -> None:
        """Apply any completed OCR results to detections — only if object is still visible."""
        # Get currently visible track class names for validation
        visible_classes = {t.class_name.lower() for t in self._cached_tracks} if self._cached_tracks else set()
        
        for det_index, result in list(self._ocr_results.items()):
            # Only use recent results (within last 30 frames — tighter window)
            if self._frame_count - result['frame_num'] > 30:
                del self._ocr_results[det_index]
                continue
            
            # Skip fullframe OCR results entirely
            if det_index == 'fullframe':
                del self._ocr_results[det_index]
                continue
            
            # Apply to detection only if still valid and object is visible
            if isinstance(det_index, int) and det_index < len(detections):
                det = detections[det_index]
                det.ocr_text = result['text']
                det.ocr_confidence = result['confidence']
                
                # Record metrics
                self.metrics.record_ocr_result(result['text'], result['confidence'])
                
                # Speak the text
                self._speak_text(result['text'])
                
                # Remove after processing
                del self._ocr_results[det_index]
    
    def _stop_ocr_worker(self) -> None:
        """Stop the OCR worker thread."""
        self._ocr_running = False
        try:
            self._ocr_queue.put_nowait(None)  # Shutdown signal
        except queue.Full:
            pass
        if self._ocr_thread and self._ocr_thread.is_alive():
            self._ocr_thread.join(timeout=2.0)
    
    def _speak_text(self, text: str) -> None:
        """
        Speak detected text if not a recent duplicate.
        Routes through the unified speech queue (same as detection speech).
        
        Args:
            text: Text to speak
        """
        if not self.enable_tts:
            return
        
        # Check for duplicates
        if self.text_postprocessor and self.text_postprocessor.is_duplicate(text, threshold=self._duplicate_threshold):
            logger.debug(f"Skipping duplicate text: {text[:30]}")
            return
        
        # Format for speech
        speech_text = TextPostprocessor.format_for_speech(text)
        
        # Route through unified speech queue (serialized, no overlap)
        self._speak_direct(f"Sign reads: {speech_text}")
        
        logger.info(f"Queued OCR speech: {speech_text}")
    
    def _toggle_audio(self) -> None:
        """Toggle audio output on/off."""
        if self.speaker:
            if self.speaker.enabled:
                self.speaker.disable()
                logger.info("Audio disabled")
            else:
                self.speaker.enable()
                logger.info("Audio enabled")
    
    def _save_screenshot(self, frame: np.ndarray) -> None:
        """Save current frame as screenshot."""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"screenshot_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        logger.info(f"Screenshot saved: {filename}")
    
    def _signal_handler(self, signum, frame) -> None:
        """Handle shutdown signals."""
        logger.info(f"Received signal {signum}, shutting down...")
        self._running = False
    
    def _cleanup(self) -> None:
        """Cleanup resources."""
        logger.info("Cleaning up pipeline resources...")
        
        # Print final metrics
        summary = self.metrics.get_summary()
        logger.info(f"Session metrics: {summary}")
        
        # Stop unified speech worker
        self._speech_running = False
        try:
            self._speech_queue_unified.put_nowait(None)
        except queue.Full:
            pass
        if self._speech_thread and self._speech_thread.is_alive():
            # Kill any running 'say' process
            if self._current_say_process:
                try:
                    self._current_say_process.terminate()
                except Exception:
                    pass
            self._speech_thread.join(timeout=2.0)
        
        # Stop OCR worker thread
        self._stop_ocr_worker()
        
        # Release camera
        if self.cap:
            self.cap.release()
        
        # Close windows
        cv2.destroyAllWindows()
        
        # Shutdown speaker
        if self.speaker:
            self.speaker.shutdown()
        
        logger.info("Cleanup complete")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="ClearWay AI - Real-time Sign Detection for Visually Impaired Navigation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py                          # Use default webcam
    python main.py --source 1               # Use camera index 1
    python main.py --source video.mp4       # Process video file
    python main.py --no-speak               # Disable audio feedback
    python main.py --no-display             # Headless mode (no window)
    python main.py --config custom.yaml     # Use custom config file

Controls (when display is enabled):
    q / ESC     Exit application
    s           Save screenshot
    m           Toggle audio mute

For more information, see README.md
        """
    )
    
    parser.add_argument(
        "--source", "-s",
        default=0,
        help="Camera index or video file path (default: 0)"
    )
    
    parser.add_argument(
        "--config", "-c",
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)"
    )
    
    parser.add_argument(
        "--no-speak",
        action="store_true",
        help="Disable text-to-speech output"
    )
    
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable visualization window (headless mode)"
    )
    
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable OCR for faster detection-only mode"
    )
    
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast mode: detection only, no OCR (maximum FPS)"
    )
    
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo mode with synthetic frames (no camera required)"
    )
    
    parser.add_argument(
        "--model",
        default=None,
        help="Override model path"
    )
    
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Override detection confidence threshold"
    )
    
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging"
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Setup logging
    from src.utils.logger import setup_logging
    setup_logging(log_level="DEBUG" if args.debug else "INFO")
    
    logger.info("=" * 60)
    logger.info("ClearWay AI - Sign Detection for Visually Impaired Navigation")
    logger.info("=" * 60)
    
    # Demo mode - run with synthetic frames
    if args.demo:
        run_demo_mode(args)
        return
    
    # Parse source argument
    source = args.source
    try:
        source = int(source)
    except ValueError:
        source = str(source)
    
    # Create and run pipeline
    pipeline = SignDetectionPipeline(
        config_path=args.config,
        source=source,
        enable_tts=not args.no_speak,
        enable_display=not args.no_display,
        enable_ocr=not args.no_ocr,
        fast_mode=args.fast
    )
    
    pipeline.run()
    
    logger.info("ClearWay AI shutdown complete")


def run_demo_mode(args):
    """
    Run demo mode with synthetic frames for testing without a camera.
    
    This creates sample frames with text overlays to test the full pipeline.
    """
    logger.info("=" * 60)
    logger.info("DEMO MODE - Testing without camera")
    logger.info("=" * 60)
    
    from src.detection import SignDetector
    from src.utils import Visualizer
    
    # Initialize detector
    detector = SignDetector(model_path="yolov8n.pt")
    detector.warmup()
    
    visualizer = Visualizer()
    
    # Create demo frames with sign-like content
    demo_texts = [
        "STOP",
        "SPEED LIMIT 50",
        "NO PARKING",
        "EXIT",
        "HOSPITAL",
        "SCHOOL ZONE"
    ]
    
    logger.info("Press 'q' to exit demo mode")
    logger.info("Generating synthetic test frames...")
    
    frame_idx = 0
    while True:
        # Create a synthetic frame with text (simulating a sign)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (50, 50, 50)  # Dark gray background
        
        # Draw a "sign" rectangle
        sign_text = demo_texts[frame_idx % len(demo_texts)]
        cv2.rectangle(frame, (150, 150), (490, 330), (255, 255, 255), -1)
        cv2.rectangle(frame, (150, 150), (490, 330), (0, 0, 200), 3)
        
        # Put text on the sign
        text_size = cv2.getTextSize(sign_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)[0]
        text_x = 150 + (340 - text_size[0]) // 2
        text_y = 150 + (180 + text_size[1]) // 2
        cv2.putText(frame, sign_text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
        
        # Run detection
        detections = detector.detect(frame)
        
        # Draw info
        annotated = frame.copy()
        cv2.putText(annotated, f"DEMO MODE - Frame {frame_idx}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated, "Press 'q' to exit", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(annotated, f"Detections: {len(detections)}", (10, 460),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Draw detections
        if detections:
            annotated = visualizer.draw_detections(
                annotated, detections,
                show_labels=True, show_confidence=True
            )
        
        cv2.imshow("ClearWay AI - Demo Mode", annotated)
        
        key = cv2.waitKey(500) & 0xFF  # 2 FPS for demo
        if key == ord('q') or key == 27:
            break
        
        frame_idx += 1
    
    cv2.destroyAllWindows()
    logger.info("Demo mode complete")


if __name__ == "__main__":
    main()
