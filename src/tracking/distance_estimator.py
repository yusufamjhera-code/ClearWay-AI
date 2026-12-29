# -*- coding: utf-8 -*-
"""
ClearWay AI - Distance Estimator Module
==========================================
Estimates distance to detected objects using bounding box size
and known real-world object dimensions.

Uses the pinhole camera model:
    distance = (real_width × focal_length) / pixel_width

Author: ClearWay AI Team
License: MIT
"""

from typing import Dict, Optional, Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)


# Known real-world widths of common objects (in meters)
# These are approximate average values
KNOWN_OBJECT_WIDTHS: Dict[str, float] = {
    # Traffic signs
    "stop sign": 0.75,
    "traffic light": 0.30,
    
    # Vehicles
    "car": 1.80,
    "truck": 2.50,
    "bus": 2.55,
    "motorcycle": 0.80,
    "bicycle": 0.60,
    
    # People
    "person": 0.45,  # Average shoulder width
    
    # Objects
    "cell phone": 0.075,
    "bottle": 0.08,
    "chair": 0.50,
    "laptop": 0.35,
    "backpack": 0.35,
    "umbrella": 1.00,
    "handbag": 0.30,
    "suitcase": 0.50,
    "bench": 1.50,
    "fire hydrant": 0.35,
    
    # Animals
    "dog": 0.40,
    "cat": 0.25,
    "bird": 0.15,
}

# Known heights (used as fallback)
KNOWN_OBJECT_HEIGHTS: Dict[str, float] = {
    "person": 1.70,
    "stop sign": 0.75,
    "traffic light": 0.90,
    "car": 1.50,
    "truck": 3.50,
    "bus": 3.20,
    "motorcycle": 1.10,
    "bicycle": 1.00,
    "fire hydrant": 0.60,
}


class DistanceEstimator:
    """
    Estimates distance to objects using bounding box size.
    
    Uses the pinhole camera model with known object sizes
    to estimate real-world distance.
    
    Example:
        >>> estimator = DistanceEstimator(focal_length=800, frame_width=1920)
        >>> distance = estimator.estimate(class_name="stop sign", bbox_width=200)
        >>> print(f"Distance: {distance:.1f}m")
    """
    
    def __init__(
        self,
        focal_length: float = 800.0,
        frame_width: int = 1920,
        frame_height: int = 1080,
        camera_fov_h: float = 69.0
    ):
        """
        Initialize the distance estimator.
        
        Args:
            focal_length: Camera focal length in pixels. If unknown, 
                         it's estimated from FOV and frame width.
            frame_width: Frame width in pixels
            frame_height: Frame height in pixels
            camera_fov_h: Horizontal field of view in degrees (MacBook ~69°)
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Estimate focal length from FOV if not provided
        # f = (width / 2) / tan(FOV / 2)
        import math
        self.focal_length = (frame_width / 2) / math.tan(math.radians(camera_fov_h / 2))
        
        self.known_widths = KNOWN_OBJECT_WIDTHS.copy()
        self.known_heights = KNOWN_OBJECT_HEIGHTS.copy()
        
        logger.info(f"DistanceEstimator initialized: focal_length={self.focal_length:.0f}px, "
                     f"frame={frame_width}x{frame_height}")
    
    def estimate(
        self,
        class_name: str,
        bbox: Tuple[int, int, int, int]
    ) -> Optional[float]:
        """
        Estimate distance to an object.
        
        Args:
            class_name: YOLO class name of the detected object
            bbox: Bounding box (x1, y1, x2, y2)
            
        Returns:
            Estimated distance in meters, or None if class unknown
        """
        x1, y1, x2, y2 = bbox
        bbox_width = x2 - x1
        bbox_height = y2 - y1
        
        if bbox_width <= 0 or bbox_height <= 0:
            return None
        
        # Try width-based estimation first (more stable)
        real_width = self.known_widths.get(class_name)
        if real_width:
            distance = (real_width * self.focal_length) / bbox_width
            return round(distance, 1)
        
        # Fall back to height-based estimation
        real_height = self.known_heights.get(class_name)
        if real_height:
            distance = (real_height * self.focal_length) / bbox_height
            return round(distance, 1)
        
        return None
    
    def estimate_from_track(self, track) -> Optional[float]:
        """
        Estimate distance from a Track object.
        
        Args:
            track: Track object with bbox and class_name
            
        Returns:
            Estimated distance in meters
        """
        return self.estimate(track.class_name, track.bbox)
    
    def format_distance(self, distance_m: Optional[float]) -> str:
        """
        Format distance for speech output.
        
        Args:
            distance_m: Distance in meters
            
        Returns:
            Human-readable distance string
        """
        if distance_m is None:
            return ""
        
        if distance_m < 1.0:
            return "very close"
        elif distance_m < 2.0:
            return f"{distance_m:.0f} meter away"
        elif distance_m < 10.0:
            return f"{distance_m:.0f} meters away"
        elif distance_m < 50.0:
            return f"about {round(distance_m / 5) * 5:.0f} meters away"
        else:
            return "far away"
    
    def get_proximity_level(self, distance_m: Optional[float]) -> str:
        """
        Get proximity warning level.
        
        Returns:
            "critical" (<2m), "close" (<5m), "near" (<10m), 
            "far" (>=10m), or "unknown"
        """
        if distance_m is None:
            return "unknown"
        
        if distance_m < 2.0:
            return "critical"
        elif distance_m < 5.0:
            return "close"
        elif distance_m < 10.0:
            return "near"
        else:
            return "far"
    
    def build_announcement(
        self,
        class_name: str,
        bbox: Tuple[int, int, int, int],
        position: str = ""
    ) -> str:
        """
        Build a natural TTS announcement with distance and position.
        
        Args:
            class_name: Object class name
            bbox: Bounding box (x1, y1, x2, y2)
            position: Position description ("on your left", "ahead", etc.)
            
        Returns:
            Natural announcement string
            
        Examples:
            "Stop sign, 5 meters ahead"
            "Person, 2 meters on your left"
            "Car, very close on your right"
        """
        distance = self.estimate(class_name, bbox)
        dist_str = self.format_distance(distance)
        
        # Build natural sentence
        name = class_name.replace("_", " ")
        
        parts = [name]
        
        if dist_str and position:
            parts.append(f"{dist_str} {position}")
        elif dist_str:
            parts.append(dist_str)
        elif position:
            parts.append(position)
        
        return ", ".join(parts)
    
    def add_known_object(self, class_name: str, width_m: float, height_m: float = None) -> None:
        """
        Add or update known object dimensions.
        
        Args:
            class_name: Object class name
            width_m: Real-world width in meters
            height_m: Real-world height in meters (optional)
        """
        self.known_widths[class_name] = width_m
        if height_m:
            self.known_heights[class_name] = height_m
    
    def __repr__(self) -> str:
        return (
            f"DistanceEstimator(focal_length={self.focal_length:.0f}, "
            f"known_objects={len(self.known_widths)})"
        )
