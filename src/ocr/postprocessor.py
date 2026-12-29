# -*- coding: utf-8 -*-
"""
ClearWay AI - Text Postprocessor Module
=========================================
Text cleaning, filtering, and formatting for TTS output.

Features:
- Text normalization and cleaning
- Abbreviation expansion
- Duplicate filtering
- Priority phrase detection
- Language-aware formatting

Author: ClearWay AI Team
License: MIT
"""

import re
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Set, Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)


class TextPostprocessor:
    """
    Text postprocessor for cleaning and formatting OCR output.
    
    This class handles text normalization, filtering, and preparation
    for text-to-speech output.
    
    Example:
        >>> postprocessor = TextPostprocessor()
        >>> clean_text = postprocessor.process("STOP  SIGN!!")
        >>> print(clean_text)  # "Stop Sign"
    """
    
    # Default abbreviation expansions
    DEFAULT_ABBREVIATIONS = {
        "st": "street",
        "st.": "street",
        "ave": "avenue",
        "ave.": "avenue",
        "blvd": "boulevard",
        "blvd.": "boulevard",
        "rd": "road",
        "rd.": "road",
        "dr": "drive",
        "dr.": "drive",
        "ln": "lane",
        "ln.": "lane",
        "ct": "court",
        "ct.": "court",
        "pl": "place",
        "pl.": "place",
        "hwy": "highway",
        "pkwy": "parkway",
        "km": "kilometers",
        "kmph": "kilometers per hour",
        "kph": "kilometers per hour",
        "mph": "miles per hour",
        "mi": "miles",
        "ft": "feet",
        "m": "meters",
        "no": "number",
        "no.": "number",
        "nr": "number",
        "dept": "department",
        "dept.": "department",
        "bldg": "building",
        "bldg.": "building",
        "apt": "apartment",
        "apt.": "apartment",
    }
    
    # Default priority phrases (always speak immediately)
    DEFAULT_PRIORITY_PHRASES = {
        "stop", "danger", "warning", "caution", "emergency",
        "exit", "fire", "help", "police", "hospital",
        "no entry", "do not enter", "wrong way"
    }
    
    def __init__(
        self,
        expand_abbreviations: bool = True,
        abbreviations: Optional[Dict[str, str]] = None,
        priority_phrases: Optional[Set[str]] = None,
        min_text_length: int = 2,
        max_text_length: int = 200,
        remove_special_chars: bool = True,
        ignore_patterns: Optional[List[str]] = None
    ):
        """
        Initialize the text postprocessor.
        
        Args:
            expand_abbreviations: Expand known abbreviations
            abbreviations: Custom abbreviation mappings
            priority_phrases: Phrases that should be prioritized
            min_text_length: Minimum text length to keep
            max_text_length: Maximum text length to keep
            remove_special_chars: Remove special characters
            ignore_patterns: Regex patterns to ignore
        """
        self.expand_abbreviations = expand_abbreviations
        self.abbreviations = {
            **self.DEFAULT_ABBREVIATIONS,
            **(abbreviations or {})
        }
        self.priority_phrases = priority_phrases or self.DEFAULT_PRIORITY_PHRASES
        self.min_text_length = min_text_length
        self.max_text_length = max_text_length
        self.remove_special_chars = remove_special_chars
        self.ignore_patterns = [re.compile(p) for p in (ignore_patterns or [])]
        
        # Track recently processed texts for duplicate detection
        self._recent_texts: List[Tuple[str, float]] = []
        self._max_recent = 50
    
    def process(
        self,
        text: str,
        capitalize: bool = True
    ) -> str:
        """
        Process raw OCR text for TTS output.
        
        Args:
            text: Raw text from OCR
            capitalize: Apply title case formatting
            
        Returns:
            Cleaned and formatted text
        """
        if not text:
            return ""
        
        # Basic cleaning
        cleaned = self._basic_clean(text)
        
        # Check if should be ignored
        if self._should_ignore(cleaned):
            return ""
        
        # Expand abbreviations
        if self.expand_abbreviations:
            cleaned = self._expand_abbreviations(cleaned)
        
        # Remove special characters
        if self.remove_special_chars:
            cleaned = self._remove_special_chars(cleaned)
        
        # Normalize whitespace
        cleaned = self._normalize_whitespace(cleaned)
        
        # Check length constraints
        if len(cleaned) < self.min_text_length:
            return ""
        if len(cleaned) > self.max_text_length:
            cleaned = cleaned[:self.max_text_length] + "..."
        
        # Apply capitalization
        if capitalize:
            cleaned = self._smart_capitalize(cleaned)
        
        return cleaned
    
    def process_batch(
        self,
        texts: List[str],
        remove_duplicates: bool = True,
        similarity_threshold: float = 0.8
    ) -> List[str]:
        """
        Process multiple texts and optionally remove duplicates.
        
        Args:
            texts: List of raw texts
            remove_duplicates: Filter out similar texts
            similarity_threshold: Similarity threshold for duplicates
            
        Returns:
            List of processed, unique texts
        """
        processed = []
        seen: Set[str] = set()
        
        for text in texts:
            clean = self.process(text)
            
            if not clean:
                continue
            
            # Check for duplicates
            if remove_duplicates:
                is_duplicate = False
                lower_clean = clean.lower()
                
                for seen_text in seen:
                    similarity = SequenceMatcher(
                        None, lower_clean, seen_text.lower()
                    ).ratio()
                    
                    if similarity >= similarity_threshold:
                        is_duplicate = True
                        break
                
                if is_duplicate:
                    continue
                
                seen.add(clean)
            
            processed.append(clean)
        
        return processed
    
    def _basic_clean(self, text: str) -> str:
        """Apply basic text cleaning."""
        # Strip whitespace
        cleaned = text.strip()
        
        # Remove newlines and tabs
        cleaned = cleaned.replace("\n", " ").replace("\t", " ")
        
        # Remove multiple spaces
        cleaned = re.sub(r"\s+", " ", cleaned)
        
        return cleaned
    
    def _should_ignore(self, text: str) -> bool:
        """Check if text matches ignore patterns."""
        for pattern in self.ignore_patterns:
            if pattern.match(text):
                return True
        return False
    
    def _expand_abbreviations(self, text: str) -> str:
        """Expand known abbreviations in text."""
        words = text.split()
        expanded = []
        
        for word in words:
            # Check lowercase version
            lower_word = word.lower().rstrip(".,;:")
            
            if lower_word in self.abbreviations:
                # Preserve case of first letter
                expansion = self.abbreviations[lower_word]
                if word[0].isupper():
                    expansion = expansion.capitalize()
                expanded.append(expansion)
            else:
                expanded.append(word)
        
        return " ".join(expanded)
    
    def _remove_special_chars(self, text: str) -> str:
        """Remove special characters, keeping alphanumerics and basic punctuation."""
        # Keep letters, numbers, spaces, and basic punctuation
        cleaned = re.sub(r"[^\w\s.,!?'-]", "", text)
        return cleaned
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace in text."""
        # Replace multiple spaces with single space
        text = re.sub(r"\s+", " ", text)
        
        # Remove space before punctuation
        text = re.sub(r"\s+([.,!?])", r"\1", text)
        
        # Add space after punctuation if missing
        text = re.sub(r"([.,!?])([A-Za-z])", r"\1 \2", text)
        
        return text.strip()
    
    def _smart_capitalize(self, text: str) -> str:
        """Apply intelligent capitalization."""
        # Don't modify if already has mixed case (likely intentional)
        if not text.isupper() and not text.islower():
            return text
        
        # Apply title case for all-caps or all-lowercase
        words = text.split()
        capitalized = []
        
        # Small words that shouldn't be capitalized mid-sentence
        small_words = {"a", "an", "the", "and", "but", "or", "for", "nor",
                       "on", "at", "to", "from", "by", "of", "in"}
        
        for i, word in enumerate(words):
            lower_word = word.lower()
            
            # Always capitalize first word
            if i == 0:
                capitalized.append(word.capitalize())
            # Don't capitalize small words mid-sentence
            elif lower_word in small_words:
                capitalized.append(lower_word)
            # Capitalize other words
            else:
                capitalized.append(word.capitalize())
        
        return " ".join(capitalized)
    
    def is_priority(self, text: str) -> bool:
        """
        Check if text contains priority phrases.
        
        Args:
            text: Text to check
            
        Returns:
            True if text contains priority phrase
        """
        lower_text = text.lower()
        
        for phrase in self.priority_phrases:
            if phrase in lower_text:
                return True
        
        return False
    
    def is_duplicate(
        self,
        text: str,
        threshold: float = 0.8,
        time_window: float = 10.0
    ) -> bool:
        """
        Check if text is a duplicate of recently processed text.
        
        Args:
            text: Text to check
            threshold: Similarity threshold
            time_window: Time window in seconds
            
        Returns:
            True if text is a duplicate
        """
        import time
        current_time = time.time()
        lower_text = text.lower()
        
        # Clean old entries
        self._recent_texts = [
            (t, ts) for t, ts in self._recent_texts
            if current_time - ts <= time_window
        ]
        
        # Check against recent texts
        for recent_text, _ in self._recent_texts:
            similarity = SequenceMatcher(
                None, lower_text, recent_text.lower()
            ).ratio()
            
            if similarity >= threshold:
                return True
        
        # Add to recent texts
        self._recent_texts.append((text, current_time))
        
        # Limit size
        if len(self._recent_texts) > self._max_recent:
            self._recent_texts = self._recent_texts[-self._max_recent:]
        
        return False
    
    def clear_history(self) -> None:
        """Clear the recent texts history."""
        self._recent_texts.clear()
    
    @staticmethod
    def format_for_speech(text: str) -> str:
        """
        Format text specifically for speech synthesis.
        
        Adds pauses and improves pronunciation.
        
        Args:
            text: Input text
            
        Returns:
            Speech-optimized text
        """
        # Add pauses after periods
        formatted = text.replace(". ", "... ")
        
        # Spell out common symbols
        formatted = formatted.replace("&", " and ")
        formatted = formatted.replace("@", " at ")
        formatted = formatted.replace("+", " plus ")
        formatted = formatted.replace("=", " equals ")
        formatted = formatted.replace("/", " or ")
        
        # Numbers with units
        formatted = re.sub(r"(\d+)\s*km", r"\1 kilometers", formatted)
        formatted = re.sub(r"(\d+)\s*mi", r"\1 miles", formatted)
        formatted = re.sub(r"(\d+)\s*m\b", r"\1 meters", formatted)
        formatted = re.sub(r"(\d+)\s*ft", r"\1 feet", formatted)
        
        return formatted.strip()
    
    def __repr__(self) -> str:
        return (
            f"TextPostprocessor("
            f"expand_abbrev={self.expand_abbreviations}, "
            f"min_len={self.min_text_length}, "
            f"max_len={self.max_text_length})"
        )
