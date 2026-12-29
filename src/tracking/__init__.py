# -*- coding: utf-8 -*-
"""
ClearWay AI - Object Tracker Module
======================================
IoU-based multi-object tracker for persistent detection tracking.

Tracks objects across frames using Intersection over Union (IoU) matching.
Prevents duplicate announcements by assigning unique track IDs and tracking
object lifecycle (new, active, lost).

Author: ClearWay AI Team
License: MIT
"""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


class Track:
    """Represents a single tracked object."""
    
    _next_id = 1  # Class-level counter for unique IDs
    
    def __init__(
        self,
        bbox: Tuple[int, int, int, int],
        class_id: int,
        class_name: str,
        confidence: float
    ):
        self.track_id = Track._next_id
        Track._next_id += 1
        
        self.bbox = bbox  # (x1, y1, x2, y2)
        self.class_id = class_id
        self.class_name = class_name
        self.confidence = confidence
        
        # Lifecycle
        self.frames_seen = 1
        self.frames_since_seen = 0
        self.first_seen = time.time()
        self.last_seen = time.time()
        self.announced = False
        
        # Position history for movement tracking
        self._center_history: List[Tuple[float, float]] = [self.center]
    
    @property
    def center(self) -> Tuple[float, float]:
        """Get center point of bounding box."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    @property
    def area(self) -> float:
        """Get area of bounding box."""
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)
    
    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]
    
    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]
    
    @property
    def age_seconds(self) -> float:
        """How long this track has existed."""
        return time.time() - self.first_seen
    
    @property
    def movement_direction(self) -> Optional[str]:
        """
        Estimate movement direction based on center history.
        
        Returns:
            Direction string or None if insufficient data.
        """
        if len(self._center_history) < 3:
            return None
        
        # Compare recent vs older position
        recent = self._center_history[-1]
        older = self._center_history[-min(5, len(self._center_history))]
        
        dx = recent[0] - older[0]
        dy = recent[1] - older[1]
        
        # Require minimum movement (10 pixels)
        if abs(dx) < 10 and abs(dy) < 10:
            return "stationary"
        
        if abs(dx) > abs(dy):
            return "moving right" if dx > 0 else "moving left"
        else:
            return "moving down" if dy > 0 else "moving up"
    
    def update(self, bbox: Tuple[int, int, int, int], confidence: float) -> None:
        """Update track with new detection."""
        self.bbox = bbox
        self.confidence = confidence
        self.frames_seen += 1
        self.frames_since_seen = 0
        self.last_seen = time.time()
        
        # Keep last 10 positions for movement tracking
        self._center_history.append(self.center)
        if len(self._center_history) > 10:
            self._center_history.pop(0)
    
    def mark_missed(self) -> None:
        """Mark track as not seen in current frame."""
        self.frames_since_seen += 1


class ObjectTracker:
    """
    IoU-based multi-object tracker.
    
    Matches detections across frames using IoU overlap.
    Assigns persistent IDs and tracks object lifecycle.
    
    Example:
        >>> tracker = ObjectTracker(iou_threshold=0.3)
        >>> tracks = tracker.update(detections, frame_width, frame_height)
        >>> new_tracks = tracker.get_new_tracks()
    """
    
    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_frames_lost: int = 15,
        min_hits_to_confirm: int = 2
    ):
        """
        Initialize the tracker.
        
        Args:
            iou_threshold: Minimum IoU to match detection to existing track
            max_frames_lost: Max frames an object can be unseen before removal
            min_hits_to_confirm: Min detections before a track is confirmed
        """
        self.iou_threshold = iou_threshold
        self.max_frames_lost = max_frames_lost
        self.min_hits_to_confirm = min_hits_to_confirm
        
        self.tracks: Dict[int, Track] = {}
        self._new_tracks: List[Track] = []  # Tracks created this frame
        self._lost_tracks: List[Track] = []  # Tracks removed this frame
        
        self.frame_count = 0
        self.total_tracks_created = 0
    
    def update(self, detections: list, frame_width: int = 1920, frame_height: int = 1080) -> List[Track]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of Detection objects (with bbox, class_id, class_name, confidence)
            frame_width: Frame width for position calculations
            frame_height: Frame height for position calculations
            
        Returns:
            List of active Track objects
        """
        self.frame_count += 1
        self._new_tracks = []
        self._lost_tracks = []
        
        if not detections:
            # No detections — mark all tracks as missed
            for track in list(self.tracks.values()):
                track.mark_missed()
                if track.frames_since_seen > self.max_frames_lost:
                    self._lost_tracks.append(track)
                    del self.tracks[track.track_id]
            return list(self.tracks.values())
        
        # Extract detection info
        det_bboxes = []
        for det in detections:
            det_bboxes.append((det.x1, det.y1, det.x2, det.y2))
        
        if not self.tracks:
            # No existing tracks — create new ones for all detections
            for i, det in enumerate(detections):
                track = Track(
                    bbox=det_bboxes[i],
                    class_id=det.class_id,
                    class_name=det.class_name,
                    confidence=det.confidence
                )
                self.tracks[track.track_id] = track
                self._new_tracks.append(track)
                self.total_tracks_created += 1
            return list(self.tracks.values())
        
        # Compute IoU matrix between existing tracks and new detections
        track_list = list(self.tracks.values())
        track_bboxes = [t.bbox for t in track_list]
        
        iou_matrix = self._compute_iou_matrix(track_bboxes, det_bboxes)
        
        # Match using greedy algorithm (highest IoU first)
        matched_tracks = set()
        matched_dets = set()
        
        # Also require same class for matching
        for _ in range(min(len(track_list), len(detections))):
            # Find best unmatched pair
            best_iou = -1
            best_t, best_d = -1, -1
            
            for t_idx in range(len(track_list)):
                if t_idx in matched_tracks:
                    continue
                for d_idx in range(len(detections)):
                    if d_idx in matched_dets:
                        continue
                    # Require same class
                    if track_list[t_idx].class_id != detections[d_idx].class_id:
                        continue
                    if iou_matrix[t_idx, d_idx] > best_iou:
                        best_iou = iou_matrix[t_idx, d_idx]
                        best_t, best_d = t_idx, d_idx
            
            if best_iou >= self.iou_threshold:
                # Match found — update track
                track_list[best_t].update(det_bboxes[best_d], detections[best_d].confidence)
                matched_tracks.add(best_t)
                matched_dets.add(best_d)
            else:
                break  # No more valid matches
        
        # Handle unmatched tracks (mark as missed)
        for t_idx in range(len(track_list)):
            if t_idx not in matched_tracks:
                track_list[t_idx].mark_missed()
                if track_list[t_idx].frames_since_seen > self.max_frames_lost:
                    self._lost_tracks.append(track_list[t_idx])
                    del self.tracks[track_list[t_idx].track_id]
        
        # Handle unmatched detections (create new tracks)
        for d_idx in range(len(detections)):
            if d_idx not in matched_dets:
                track = Track(
                    bbox=det_bboxes[d_idx],
                    class_id=detections[d_idx].class_id,
                    class_name=detections[d_idx].class_name,
                    confidence=detections[d_idx].confidence
                )
                self.tracks[track.track_id] = track
                self._new_tracks.append(track)
                self.total_tracks_created += 1
        
        return list(self.tracks.values())
    
    def get_new_tracks(self) -> List[Track]:
        """
        Get tracks that were just created this frame.
        Only returns confirmed tracks (seen min_hits_to_confirm times).
        
        These are the objects that should be announced via TTS.
        """
        return [
            t for t in self._new_tracks 
            if t.frames_seen >= self.min_hits_to_confirm
        ]
    
    def get_newly_confirmed(self) -> List[Track]:
        """
        Get tracks that just reached the confirmation threshold.
        These should be announced.
        """
        return [
            t for t in self.tracks.values()
            if t.frames_seen == self.min_hits_to_confirm 
            and not t.announced
        ]
    
    def get_lost_tracks(self) -> List[Track]:
        """Get tracks that were removed this frame."""
        return self._lost_tracks
    
    def get_active_tracks(self) -> List[Track]:
        """Get all currently active tracks."""
        return list(self.tracks.values())
    
    @property
    def active_count(self) -> int:
        """Number of currently active tracks."""
        return len(self.tracks)
    
    def get_position_description(
        self,
        track: Track,
        frame_width: int = 1920,
        frame_height: int = 1080
    ) -> str:
        """
        Get human-readable position description.
        
        Args:
            track: Track object
            frame_width: Frame width
            frame_height: Frame height
            
        Returns:
            Position string like "on your left", "ahead", "on your right"
        """
        cx, cy = track.center
        
        # Horizontal position (divide into 3 zones)
        x_ratio = cx / frame_width
        if x_ratio < 0.33:
            h_pos = "on your left"
        elif x_ratio > 0.67:
            h_pos = "on your right"
        else:
            h_pos = "ahead"
        
        return h_pos
    
    def reset(self) -> None:
        """Reset tracker state."""
        self.tracks.clear()
        self._new_tracks.clear()
        self._lost_tracks.clear()
        self.frame_count = 0
        self.total_tracks_created = 0
        Track._next_id = 1
    
    @staticmethod
    def _compute_iou_matrix(
        boxes_a: List[Tuple[int, int, int, int]],
        boxes_b: List[Tuple[int, int, int, int]]
    ) -> np.ndarray:
        """
        Compute IoU matrix between two sets of bounding boxes.
        
        Returns:
            IoU matrix of shape (len(boxes_a), len(boxes_b))
        """
        n = len(boxes_a)
        m = len(boxes_b)
        iou_matrix = np.zeros((n, m), dtype=np.float32)
        
        for i in range(n):
            for j in range(m):
                iou_matrix[i, j] = ObjectTracker._compute_iou(boxes_a[i], boxes_b[j])
        
        return iou_matrix
    
    @staticmethod
    def _compute_iou(
        box_a: Tuple[int, int, int, int],
        box_b: Tuple[int, int, int, int]
    ) -> float:
        """Compute IoU between two boxes."""
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        
        area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
        area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
        
        union_area = area_a + area_b - inter_area
        
        if union_area == 0:
            return 0.0
        
        return inter_area / union_area
    
    def __repr__(self) -> str:
        return (
            f"ObjectTracker(active={self.active_count}, "
            f"total_created={self.total_tracks_created}, "
            f"iou_thresh={self.iou_threshold})"
        )
