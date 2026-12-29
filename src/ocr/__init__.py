# -*- coding: utf-8 -*-
"""
ClearWay AI - OCR Package
==========================
Text extraction module using EasyOCR and Tesseract.
"""

from src.ocr.text_extractor import TextExtractor
from src.ocr.postprocessor import TextPostprocessor

__all__ = ["TextExtractor", "TextPostprocessor"]
