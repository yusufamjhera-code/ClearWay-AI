# -*- coding: utf-8 -*-
"""
ClearWay AI - Source Package
============================
AI-Based Real-Time Sign Detection for Visually Impaired Navigation.

This package contains all core modules for the sign detection pipeline:
- detection: YOLO-based sign detection
- ocr: Text extraction from detected regions
- tts: Text-to-Speech audio output
- utils: Logging, visualization, and utilities
"""

__version__ = "1.0.0"
__author__ = "ClearWay AI Team"
__license__ = "MIT"

from src.detection import SignDetector, ImagePreprocessor
from src.ocr import TextExtractor, TextPostprocessor
from src.tts import Speaker
from src.utils import get_logger, load_config

__all__ = [
    "SignDetector",
    "ImagePreprocessor",
    "TextExtractor",
    "TextPostprocessor",
    "Speaker",
    "get_logger",
    "load_config",
]
