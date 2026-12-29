# -*- coding: utf-8 -*-
"""
ClearWay AI - Visualizer Module
=================================
Detection visualization utilities for debugging and display.

Features:
- Bounding box drawing
- Text overlays with OCR results
- FPS display
- Debug information panels

Author: ClearWay AI Team
License: MIT
"""

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class Visualizer:
    """
    Visualization utilities for detection results.
    
    This class provides methods to draw detection results,
    OCR text, and debug information on frames.
    
    Example:
        >>> visualizer = Visualizer()
        >>> annotated = visualizer.draw_detections(frame, detections)
        >>> annotated = visualizer.draw_fps(annotated, fps=30.5)
    """
    
    # Default color palette (BGR format)
    COLORS = {
        "green": (0, 255, 0),
        "red": (0, 0, 255),
        "blue": (255, 0, 0),
        "yellow": (0, 255, 255),
        "cyan": (255, 255, 0),
        "magenta": (255, 0, 255),
        "white": (255, 255, 255),
        "black": (0, 0, 0),
        "orange": (0, 165, 255),
    }
    
    def __init__(
        self,
        box_color: Tuple[int, int, int] = (0, 255, 0),
        text_color: Tuple[int, int, int] = (255, 255, 255),
        text_bg_color: Tuple[int, int, int] = (0, 0, 0),
        font_scale: float = 0.6,
        font_thickness: int = 2,
        box_thickness: int = 2
    ):
        """
        Initialize the visualizer.
        
        Args:
            box_color: Default bounding box color (BGR)
            text_color: Default text color (BGR)
            text_bg_color: Text background color (BGR)
            font_scale: Font scale factor
            font_thickness: Font line thickness
            box_thickness: Bounding box line thickness
        """
        self.box_color = box_color
        self.text_color = text_color
        self.text_bg_color = text_bg_color
        self.font_scale = font_scale
        self.font_thickness = font_thickness
        self.box_thickness = box_thickness
        self.font = cv2.FONT_HERSHEY_SIMPLEX
    
    def draw_detections(
        self,
        image: np.ndarray,
        detections: List[Any],
        show_labels: bool = True,
        show_confidence: bool = True,
        show_ocr_text: bool = True,
        color: Optional[Tuple[int, int, int]] = None
    ) -> np.ndarray:
        """
        Draw detection boxes and labels on image.
        
        Args:
            image: Input image (BGR format)
            detections: List of Detection objects
            show_labels: Show class labels
            show_confidence: Show confidence scores
            show_ocr_text: Show OCR text if available
            color: Override box color
            
        Returns:
            Annotated image
        """
        annotated = image.copy()
        
        for det in detections:
            box_color = color or self._get_class_color(det.class_id)
            
            # Draw bounding box
            cv2.rectangle(
                annotated,
                (det.x1, det.y1),
                (det.x2, det.y2),
                box_color,
                self.box_thickness
            )
            
            # Build label text
            label_parts = []
            
            if show_labels:
                label_parts.append(det.class_name)
            
            if show_confidence:
                label_parts.append(f"{det.confidence:.2f}")
            
            label = " ".join(label_parts)
            
            # Draw label background and text
            if label:
                self._draw_label(
                    annotated,
                    label,
                    (det.x1, det.y1),
                    box_color
                )
            
            # Draw OCR text if available
            if show_ocr_text and det.ocr_text:
                self._draw_ocr_text(
                    annotated,
                    det.ocr_text,
                    (det.x1, det.y2 + 5)
                )
        
        return annotated
    
    def draw_fps(
        self,
        image: np.ndarray,
        fps: float,
        position: str = "top-left"
    ) -> np.ndarray:
        """
        Draw FPS counter on image.
        
        Args:
            image: Input image
            fps: Frames per second value
            position: Position on image (top-left, top-right, bottom-left, bottom-right)
            
        Returns:
            Annotated image
        """
        annotated = image.copy()
        h, w = annotated.shape[:2]
        
        text = f"FPS: {fps:.1f}"
        text_size, _ = cv2.getTextSize(text, self.font, self.font_scale, self.font_thickness)
        
        # Calculate position
        padding = 10
        
        if position == "top-left":
            x, y = padding, padding + text_size[1]
        elif position == "top-right":
            x, y = w - text_size[0] - padding, padding + text_size[1]
        elif position == "bottom-left":
            x, y = padding, h - padding
        elif position == "bottom-right":
            x, y = w - text_size[0] - padding, h - padding
        else:
            x, y = padding, padding + text_size[1]
        
        # Draw background
        cv2.rectangle(
            annotated,
            (x - 5, y - text_size[1] - 5),
            (x + text_size[0] + 5, y + 5),
            (0, 0, 0),
            -1
        )
        
        # Draw text
        cv2.putText(
            annotated,
            text,
            (x, y),
            self.font,
            self.font_scale,
            (0, 255, 0),
            self.font_thickness
        )
        
        return annotated
    
    def draw_info_panel(
        self,
        image: np.ndarray,
        info: Dict[str, Any],
        position: str = "top-right",
        width: int = 200
    ) -> np.ndarray:
        """
        Draw an information panel on image.
        
        Args:
            image: Input image
            info: Dictionary of info to display
            position: Panel position
            width: Panel width in pixels
            
        Returns:
            Annotated image
        """
        annotated = image.copy()
        h, w_img = annotated.shape[:2]
        
        # Calculate panel dimensions
        line_height = 25
        panel_height = len(info) * line_height + 20
        
        # Determine position
        if "right" in position:
            x = w_img - width - 10
        else:
            x = 10
        
        if "bottom" in position:
            y = h - panel_height - 10
        else:
            y = 10
        
        # Draw panel background
        overlay = annotated.copy()
        cv2.rectangle(
            overlay,
            (x, y),
            (x + width, y + panel_height),
            (0, 0, 0),
            -1
        )
        annotated = cv2.addWeighted(overlay, 0.7, annotated, 0.3, 0)
        
        # Draw border
        cv2.rectangle(
            annotated,
            (x, y),
            (x + width, y + panel_height),
            (100, 100, 100),
            1
        )
        
        # Draw info lines
        text_y = y + 20
        for key, value in info.items():
            text = f"{key}: {value}"
            cv2.putText(
                annotated,
                text,
                (x + 10, text_y),
                self.font,
                0.5,
                (255, 255, 255),
                1
            )
            text_y += line_height
        
        return annotated
    
    def _draw_label(
        self,
        image: np.ndarray,
        label: str,
        position: Tuple[int, int],
        color: Tuple[int, int, int]
    ) -> None:
        """Draw label with background at position."""
        x, y = position
        
        text_size, baseline = cv2.getTextSize(
            label, self.font, self.font_scale, self.font_thickness
        )
        
        # Draw background rectangle
        cv2.rectangle(
            image,
            (x, y - text_size[1] - 10),
            (x + text_size[0] + 10, y),
            color,
            -1
        )
        
        # Draw text
        cv2.putText(
            image,
            label,
            (x + 5, y - 5),
            self.font,
            self.font_scale,
            self.text_color,
            self.font_thickness
        )
    
    def _draw_ocr_text(
        self,
        image: np.ndarray,
        text: str,
        position: Tuple[int, int],
        max_width: int = 300
    ) -> None:
        """Draw OCR text below detection box."""
        x, y = position
        
        # Truncate long text
        if len(text) > 40:
            text = text[:37] + "..."
        
        text_size, _ = cv2.getTextSize(
            text, self.font, self.font_scale * 0.8, 1
        )
        
        # Draw background
        cv2.rectangle(
            image,
            (x, y),
            (x + text_size[0] + 10, y + text_size[1] + 10),
            (255, 200, 0),
            -1
        )
        
        # Draw text
        cv2.putText(
            image,
            text,
            (x + 5, y + text_size[1] + 5),
            self.font,
            self.font_scale * 0.8,
            (0, 0, 0),
            1
        )
    
    def _get_class_color(self, class_id: int) -> Tuple[int, int, int]:
        """Get color for a class ID."""
        colors = list(self.COLORS.values())
        return colors[class_id % len(colors)]
    
    @staticmethod
    def create_side_by_side(
        images: List[np.ndarray],
        labels: Optional[List[str]] = None,
        target_height: int = 480
    ) -> np.ndarray:
        """
        Create side-by-side comparison of images.
        
        Args:
            images: List of images to combine
            labels: Optional labels for each image
            target_height: Height to resize images to
            
        Returns:
            Combined image
        """
        if not images:
            return np.zeros((target_height, 640, 3), dtype=np.uint8)
        
        resized = []
        
        for i, img in enumerate(images):
            # Convert grayscale to color
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            
            # Resize to target height
            h, w = img.shape[:2]
            scale = target_height / h
            new_w = int(w * scale)
            img_resized = cv2.resize(img, (new_w, target_height))
            
            # Add label if provided
            if labels and i < len(labels):
                cv2.putText(
                    img_resized,
                    labels[i],
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )
            
            resized.append(img_resized)
        
        return np.hstack(resized)
    
    @staticmethod
    def create_mosaic(
        images: List[np.ndarray],
        grid_size: Tuple[int, int] = (2, 2),
        cell_size: Tuple[int, int] = (320, 240)
    ) -> np.ndarray:
        """
        Create mosaic grid of images.
        
        Args:
            images: List of images
            grid_size: Grid dimensions (rows, cols)
            cell_size: Size of each cell (width, height)
            
        Returns:
            Mosaic image
        """
        rows, cols = grid_size
        cell_w, cell_h = cell_size
        
        # Create canvas
        mosaic = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)
        
        for i, img in enumerate(images[:rows * cols]):
            row = i // cols
            col = i % cols
            
            # Convert grayscale to color
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            
            # Resize to cell size
            img_resized = cv2.resize(img, cell_size)
            
            # Place in mosaic
            y = row * cell_h
            x = col * cell_w
            mosaic[y:y + cell_h, x:x + cell_w] = img_resized
        
        return mosaic
