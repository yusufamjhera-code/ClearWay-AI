# -*- coding: utf-8 -*-
"""
ClearWay AI - Image Preprocessor Module
========================================
Image preprocessing utilities for optimal detection and OCR performance.

Features:
- Resizing and normalization
- Color space conversions
- Noise reduction and denoising
- Contrast enhancement
- Lighting correction

Author: ClearWay AI Team
License: MIT
"""

from typing import Optional, Tuple, Union

import cv2
import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


class ImagePreprocessor:
    """
    Image preprocessing pipeline for sign detection and OCR.
    
    This class provides various preprocessing methods to enhance
    image quality for better detection and text recognition results.
    
    Example:
        >>> preprocessor = ImagePreprocessor()
        >>> enhanced = preprocessor.enhance_for_detection(image)
        >>> ocr_ready = preprocessor.prepare_for_ocr(region)
    """
    
    def __init__(
        self,
        target_size: Optional[Tuple[int, int]] = None,
        normalize: bool = True,
        denoise: bool = True
    ):
        """
        Initialize the preprocessor.
        
        Args:
            target_size: Target size for resizing (width, height)
            normalize: Apply normalization to pixel values
            denoise: Apply denoising by default
        """
        self.target_size = target_size
        self.normalize = normalize
        self.denoise = denoise
    
    def enhance_for_detection(
        self,
        image: np.ndarray,
        auto_contrast: bool = True,
        reduce_noise: bool = False
    ) -> np.ndarray:
        """
        Enhance image for better detection results.
        
        Args:
            image: Input image (BGR format)
            auto_contrast: Apply automatic contrast enhancement
            reduce_noise: Apply noise reduction
            
        Returns:
            Enhanced image
        """
        enhanced = image.copy()
        
        # Apply noise reduction if enabled
        if reduce_noise:
            enhanced = self._denoise(enhanced)
        
        # Apply automatic contrast enhancement
        if auto_contrast:
            enhanced = self._auto_contrast(enhanced)
        
        # Resize if target size is specified
        if self.target_size:
            enhanced = self.resize(enhanced, self.target_size)
        
        return enhanced
    
    def prepare_for_ocr(
        self,
        region: np.ndarray,
        resize_factor: float = 2.0,
        binarize: bool = True,
        denoise: bool = True,
        deskew: bool = False
    ) -> np.ndarray:
        """
        Prepare a cropped region for OCR processing.
        
        Args:
            region: Cropped image region containing text
            resize_factor: Scale factor for upsampling
            binarize: Apply adaptive binarization
            denoise: Apply noise reduction
            deskew: Apply deskew correction
            
        Returns:
            OCR-ready image
        """
        if region is None or region.size == 0:
            logger.warning("Empty region provided for OCR preprocessing")
            return region
        
        processed = region.copy()
        
        # Upscale for better OCR
        if resize_factor > 1.0:
            processed = self._upscale(processed, resize_factor)
        
        # Denoise
        if denoise:
            processed = self._denoise(processed)
        
        # Convert to grayscale for binarization
        if binarize:
            processed = self._binarize(processed)
        
        # Deskew text
        if deskew:
            processed = self._deskew(processed)
        
        return processed
    
    def resize(
        self,
        image: np.ndarray,
        target_size: Tuple[int, int],
        keep_aspect: bool = True,
        interpolation: int = cv2.INTER_LINEAR
    ) -> np.ndarray:
        """
        Resize image to target size.
        
        Args:
            image: Input image
            target_size: Target (width, height)
            keep_aspect: Maintain aspect ratio with padding
            interpolation: OpenCV interpolation method
            
        Returns:
            Resized image
        """
        if not keep_aspect:
            return cv2.resize(image, target_size, interpolation=interpolation)
        
        # Calculate scaling to fit within target size
        h, w = image.shape[:2]
        target_w, target_h = target_size
        
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
        
        # Create canvas and center the image
        if len(image.shape) == 3:
            canvas = np.zeros((target_h, target_w, image.shape[2]), dtype=image.dtype)
        else:
            canvas = np.zeros((target_h, target_w), dtype=image.dtype)
        
        y_offset = (target_h - new_h) // 2
        x_offset = (target_w - new_w) // 2
        
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
        
        return canvas
    
    def _upscale(
        self,
        image: np.ndarray,
        factor: float
    ) -> np.ndarray:
        """Upscale image by a factor."""
        if factor <= 1.0:
            return image
        
        h, w = image.shape[:2]
        new_size = (int(w * factor), int(h * factor))
        return cv2.resize(image, new_size, interpolation=cv2.INTER_CUBIC)
    
    def _denoise(self, image: np.ndarray, fast: bool = True) -> np.ndarray:
        """Apply denoising to image.
        
        Args:
            image: Input image
            fast: Use fast bilateral filter (~2ms) instead of 
                  NlMeans (~264ms). Fast mode is 130x faster.
        """
        if fast:
            # Bilateral filter: fast edge-preserving denoising (~2ms vs ~264ms)
            return cv2.bilateralFilter(image, 9, 75, 75)
        else:
            # NlMeans: highest quality but extremely slow (~264ms)
            if len(image.shape) == 3 and image.shape[2] == 3:
                return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
            else:
                return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
    
    def _auto_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Apply automatic contrast enhancement using CLAHE.
        """
        # Convert to LAB color space
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l_channel, a, b = cv2.split(lab)
            
            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_enhanced = clahe.apply(l_channel)
            
            # Merge channels
            enhanced_lab = cv2.merge([l_enhanced, a, b])
            enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        else:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(image)
        
        return enhanced
    
    def _binarize(
        self,
        image: np.ndarray,
        method: str = "adaptive"
    ) -> np.ndarray:
        """
        Binarize image for better OCR.
        
        Args:
            image: Input image
            method: Binarization method (adaptive, otsu)
            
        Returns:
            Binarized image
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        if method == "adaptive":
            binary = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11, 2
            )
        elif method == "otsu":
            _, binary = cv2.threshold(
                gray, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
        else:
            binary = gray
        
        return binary
    
    def _deskew(
        self,
        image: np.ndarray,
        max_angle: float = 15.0
    ) -> np.ndarray:
        """
        Correct skew in text images.
        
        Args:
            image: Input image
            max_angle: Maximum rotation angle to correct
            
        Returns:
            Deskewed image
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Detect lines using Hough transform
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=100)
        
        if lines is None:
            return image
        
        # Calculate median angle
        angles = []
        for line in lines:
            rho, theta = line[0]
            angle = np.degrees(theta) - 90
            if abs(angle) < max_angle:
                angles.append(angle)
        
        if not angles:
            return image
        
        median_angle = np.median(angles)
        
        # Rotate image
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        rotated = cv2.warpAffine(
            image, rotation_matrix, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        
        return rotated
    
    @staticmethod
    def normalize_image(
        image: np.ndarray,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    ) -> np.ndarray:
        """
        Normalize image using ImageNet statistics.
        
        Args:
            image: Input image (0-255 range)
            mean: Channel means
            std: Channel standard deviations
            
        Returns:
            Normalized image (float32)
        """
        normalized = image.astype(np.float32) / 255.0
        normalized = (normalized - np.array(mean)) / np.array(std)
        return normalized
    
    @staticmethod
    def correct_lighting(
        image: np.ndarray,
        gamma: float = 1.0
    ) -> np.ndarray:
        """
        Apply gamma correction for lighting adjustment.
        
        Args:
            image: Input image
            gamma: Gamma value (< 1 brightens, > 1 darkens)
            
        Returns:
            Corrected image
        """
        if gamma == 1.0:
            return image
        
        # Build lookup table
        inv_gamma = 1.0 / gamma
        table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in range(256)
        ]).astype(np.uint8)
        
        return cv2.LUT(image, table)
    
    def __repr__(self) -> str:
        return (
            f"ImagePreprocessor(target_size={self.target_size}, "
            f"normalize={self.normalize}, denoise={self.denoise})"
        )
