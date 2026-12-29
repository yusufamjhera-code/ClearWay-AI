# -*- coding: utf-8 -*-
"""
ClearWay AI - Text Extractor Module
=====================================
OCR pipeline for extracting text from detected sign regions.

Supports both EasyOCR (primary) and Tesseract (fallback) engines
with configurable preprocessing and confidence filtering.

Author: ClearWay AI Team
License: MIT
"""

import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.detection.preprocessor import ImagePreprocessor
from src.utils.logger import get_logger

logger = get_logger(__name__)


class OCRResult:
    """
    Data class representing OCR extraction result.
    
    Attributes:
        text: Extracted text string
        confidence: OCR confidence score (0-1)
        bbox: Bounding box of text in the region (x1, y1, x2, y2)
        language: Detected language code
    """
    
    def __init__(
        self,
        text: str,
        confidence: float,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        language: str = "en"
    ):
        self.text = text
        self.confidence = confidence
        self.bbox = bbox
        self.language = language
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format."""
        return {
            "text": self.text,
            "confidence": self.confidence,
            "bbox": self.bbox,
            "language": self.language
        }
    
    def __repr__(self) -> str:
        return f"OCRResult(text='{self.text[:30]}...', conf={self.confidence:.2f})"


class TextExtractor:
    """
    Multi-engine OCR text extractor.
    
    This class provides text extraction using EasyOCR as the primary
    engine with optional Tesseract fallback. It handles region
    preprocessing, multi-language support, and confidence filtering.
    
    Example:
        >>> extractor = TextExtractor(engine="easyocr", languages=["en"])
        >>> results = extractor.extract(image_region)
        >>> for result in results:
        ...     print(result.text, result.confidence)
    """
    
    def __init__(
        self,
        engine: str = "easyocr",
        languages: List[str] = None,
        gpu: bool = True,
        min_confidence: float = 0.3,
        preprocess: bool = True,
        **engine_kwargs
    ):
        """
        Initialize the text extractor.
        
        Args:
            engine: OCR engine to use ("easyocr" or "tesseract")
            languages: List of language codes (default: ["en"])
            gpu: Use GPU acceleration (EasyOCR only)
            min_confidence: Minimum confidence threshold for results
            preprocess: Apply preprocessing before OCR
            **engine_kwargs: Additional engine-specific arguments
        """
        self.engine_name = engine.lower()
        self.languages = languages or ["en"]
        self.gpu = gpu
        self.min_confidence = min_confidence
        self.preprocess = preprocess
        self.engine_kwargs = engine_kwargs
        
        # Initialize preprocessor
        self.preprocessor = ImagePreprocessor()
        
        # Initialize OCR engine
        self._engine = None
        self._init_engine()
        
        # Performance tracking
        self._extraction_times: List[float] = []
        self._extraction_count = 0
        
        logger.info(
            f"TextExtractor initialized with {self.engine_name}, "
            f"languages={self.languages}, gpu={self.gpu}"
        )
    
    def _init_engine(self) -> None:
        """Initialize the selected OCR engine."""
        if self.engine_name == "easyocr":
            self._init_easyocr()
        elif self.engine_name == "tesseract":
            self._init_tesseract()
        else:
            raise ValueError(f"Unsupported OCR engine: {self.engine_name}")
    
    def _init_easyocr(self) -> None:
        """Initialize EasyOCR reader."""
        try:
            import easyocr
            
            self._engine = easyocr.Reader(
                self.languages,
                gpu=self.gpu,
                verbose=False
            )
            logger.info("EasyOCR engine initialized successfully")
            
        except ImportError:
            logger.error("EasyOCR not installed. Install with: pip install easyocr")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize EasyOCR: {e}")
            raise
    
    def _init_tesseract(self) -> None:
        """Initialize Tesseract OCR."""
        try:
            import pytesseract
            
            # Test Tesseract availability
            pytesseract.get_tesseract_version()
            self._engine = pytesseract
            logger.info("Tesseract OCR initialized successfully")
            
        except ImportError:
            logger.error("pytesseract not installed. Install with: pip install pytesseract")
            raise
        except Exception as e:
            logger.error(
                f"Tesseract not found. Install Tesseract-OCR: "
                f"https://github.com/tesseract-ocr/tesseract"
            )
            raise
    
    def extract(
        self,
        image: np.ndarray,
        detail: int = 1,
        paragraph: bool = False,
        multi_scale: bool = True
    ) -> List[OCRResult]:
        """
        Extract text from an image region using multi-scale OCR.
        
        Tries the original image first, then upscaled version if needed.
        Takes the result with highest confidence across scales.
        
        Args:
            image: Input image (BGR or grayscale)
            detail: Detail level for EasyOCR (0 or 1)
            paragraph: Combine text into paragraphs (EasyOCR)
            multi_scale: Try multiple scales for better accuracy
            
        Returns:
            List of OCRResult objects
        """
        if image is None or image.size == 0:
            logger.warning("Empty image provided for OCR")
            return []
        
        self._extraction_count += 1
        start_time = time.perf_counter()
        
        try:
            # Scale 1: Original image (with optional preprocessing)
            if self.preprocess:
                processed = self.preprocessor.prepare_for_ocr(
                    image,
                    resize_factor=1.0,  # No resize on first pass
                    binarize=False,
                    denoise=True
                )
            else:
                processed = image
            
            # Run OCR on original
            if self.engine_name == "easyocr":
                results = self._extract_easyocr(processed, detail, paragraph)
            else:
                results = self._extract_tesseract(processed)
            
            # Filter by confidence
            results = [r for r in results if r.confidence >= self.min_confidence]
            
            # Scale 2: Try 2× upscaled if no results or low confidence
            if multi_scale:
                best_conf = max((r.confidence for r in results), default=0)
                
                if not results or best_conf < 0.7:
                    h, w = image.shape[:2]
                    # Only upscale small images (saves time on large ones)
                    if w < 600 or h < 200:
                        upscaled = cv2.resize(image, None, fx=2, fy=2, 
                                              interpolation=cv2.INTER_CUBIC)
                        
                        if self.preprocess:
                            upscaled = self.preprocessor.prepare_for_ocr(
                                upscaled, resize_factor=1.0,
                                binarize=False, denoise=True
                            )
                        
                        if self.engine_name == "easyocr":
                            results_2x = self._extract_easyocr(upscaled, detail, paragraph)
                        else:
                            results_2x = self._extract_tesseract(upscaled)
                        
                        results_2x = [r for r in results_2x if r.confidence >= self.min_confidence]
                        
                        # Take whichever scale gave higher confidence
                        max_2x_conf = max((r.confidence for r in results_2x), default=0)
                        if max_2x_conf > best_conf:
                            results = results_2x
                            logger.debug(f"Multi-scale OCR: 2× scale was better ({max_2x_conf:.2f} vs {best_conf:.2f})")
            
            # Track timing
            extraction_time = time.perf_counter() - start_time
            self._extraction_times.append(extraction_time)
            
            if len(self._extraction_times) > 100:
                self._extraction_times = self._extraction_times[-100:]
            
            logger.debug(
                f"OCR extracted {len(results)} text regions in "
                f"{extraction_time*1000:.1f}ms"
            )
            
            return results
            
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return []
    
    def _extract_easyocr(
        self,
        image: np.ndarray,
        detail: int = 1,
        paragraph: bool = False
    ) -> List[OCRResult]:
        """
        Extract text using EasyOCR.
        
        Args:
            image: Preprocessed image
            detail: 0 for text only, 1 for full details
            paragraph: Combine into paragraphs
            
        Returns:
            List of OCRResult objects
        """
        # EasyOCR expects RGB or grayscale
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        
        # Run inference
        raw_results = self._engine.readtext(
            image_rgb,
            detail=detail,
            paragraph=paragraph,
            **self.engine_kwargs.get("easyocr", {})
        )
        
        results = []
        
        if detail == 0:
            # Simple output: list of strings
            for text in raw_results:
                if text.strip():
                    results.append(OCRResult(
                        text=text.strip(),
                        confidence=1.0,  # No confidence in simple mode
                        bbox=None
                    ))
        else:
            # Detailed output: (bbox, text, confidence)
            for bbox, text, confidence in raw_results:
                if text.strip():
                    # Convert bbox to (x1, y1, x2, y2)
                    pts = np.array(bbox)
                    x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
                    x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
                    
                    results.append(OCRResult(
                        text=text.strip(),
                        confidence=float(confidence),
                        bbox=(x1, y1, x2, y2)
                    ))
        
        return results
    
    def _extract_tesseract(self, image: np.ndarray) -> List[OCRResult]:
        """
        Extract text using Tesseract OCR.
        
        Args:
            image: Preprocessed image
            
        Returns:
            List of OCRResult objects
        """
        import pytesseract
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Get detailed data
        config = self.engine_kwargs.get("tesseract", {}).get(
            "config", "--psm 6 --oem 3"
        )
        lang = "+".join(self.languages)
        
        # Get word-level data
        data = pytesseract.image_to_data(
            gray,
            lang=lang,
            config=config,
            output_type=pytesseract.Output.DICT
        )
        
        results = []
        n_boxes = len(data["text"])
        
        for i in range(n_boxes):
            text = data["text"][i].strip()
            conf = int(data["conf"][i])
            
            if text and conf > 0:
                x = data["left"][i]
                y = data["top"][i]
                w = data["width"][i]
                h = data["height"][i]
                
                results.append(OCRResult(
                    text=text,
                    confidence=conf / 100.0,
                    bbox=(x, y, x + w, y + h)
                ))
        
        return results
    
    def extract_batch(
        self,
        images: List[np.ndarray]
    ) -> List[List[OCRResult]]:
        """
        Extract text from multiple images.
        
        Args:
            images: List of image regions
            
        Returns:
            List of lists of OCRResult objects
        """
        return [self.extract(img) for img in images]
    
    def get_combined_text(
        self,
        results: List[OCRResult],
        separator: str = " "
    ) -> str:
        """
        Combine multiple OCR results into a single string.
        
        Args:
            results: List of OCRResult objects
            separator: String to join text fragments
            
        Returns:
            Combined text string
        """
        texts = [r.text for r in results if r.text]
        return separator.join(texts)
    
    @property
    def avg_extraction_time_ms(self) -> float:
        """Get average extraction time in milliseconds."""
        if not self._extraction_times:
            return 0.0
        return (sum(self._extraction_times) / len(self._extraction_times)) * 1000
    
    def reset_metrics(self) -> None:
        """Reset performance tracking metrics."""
        self._extraction_times.clear()
        self._extraction_count = 0
    
    def switch_engine(self, engine: str) -> None:
        """
        Switch to a different OCR engine.
        
        Args:
            engine: New engine name ("easyocr" or "tesseract")
        """
        if engine.lower() == self.engine_name:
            return
        
        self.engine_name = engine.lower()
        self._engine = None
        self._init_engine()
        logger.info(f"Switched OCR engine to: {self.engine_name}")
    
    def __repr__(self) -> str:
        return (
            f"TextExtractor(engine={self.engine_name}, "
            f"languages={self.languages}, "
            f"min_conf={self.min_confidence})"
        )
