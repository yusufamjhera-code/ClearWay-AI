# -*- coding: utf-8 -*-
"""
ClearWay AI - Speaker Module
==============================
Text-to-Speech engine for audio feedback to visually impaired users.

Features:
- Asynchronous speech output
- Queue management with priority support
- Rate and volume control
- Engine abstraction (pyttsx3, gTTS)
- Interrupt and resume support

Author: ClearWay AI Team
License: MIT
"""

import queue
import threading
import time
from typing import Callable, List, Optional, Set

from src.utils.logger import get_logger

logger = get_logger(__name__)


class Speaker:
    """
    Text-to-Speech engine with async queue management.
    
    This class provides audio feedback for detected sign text,
    with support for priority phrases and duplicate filtering.
    
    Example:
        >>> speaker = Speaker(rate=150, volume=1.0)
        >>> speaker.speak("Stop sign ahead")
        >>> speaker.speak_async("Warning: Construction zone")
    """
    
    def __init__(
        self,
        engine: str = "pyttsx3",
        rate: int = 150,
        volume: float = 1.0,
        voice_index: int = 0,
        max_queue_size: int = 10,
        speak_interval: float = 2.0,
        priority_phrases: Optional[Set[str]] = None,
        enabled: bool = True
    ):
        """
        Initialize the speaker.
        
        Args:
            engine: TTS engine to use ("pyttsx3" or "gtts")
            rate: Speech rate (words per minute)
            volume: Volume level (0.0 to 1.0)
            voice_index: Voice selection index
            max_queue_size: Maximum number of queued messages
            speak_interval: Minimum seconds between speeches
            priority_phrases: Phrases to prioritize
            enabled: Enable/disable speech output
        """
        self.engine_name = engine.lower()
        self.rate = rate
        self.volume = volume
        self.voice_index = voice_index
        self.max_queue_size = max_queue_size
        self.speak_interval = speak_interval
        self.priority_phrases = priority_phrases or {
            "stop", "danger", "warning", "emergency", "caution"
        }
        self.enabled = enabled
        
        # Speech queue and threading
        self._speech_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self._priority_queue: queue.Queue = queue.Queue(maxsize=5)
        self._worker_thread: Optional[threading.Thread] = None
        self._running = False
        self._last_speak_time = 0.0
        self._current_speech: Optional[str] = None
        self._lock = threading.Lock()
        
        # Initialize engine
        self._engine = None
        self._init_engine()
        
        # Start worker thread
        self._start_worker()
        
        logger.info(
            f"Speaker initialized with {self.engine_name}, "
            f"rate={rate}, volume={volume}"
        )
    
    def _init_engine(self) -> None:
        """Initialize the TTS engine."""
        if self.engine_name == "pyttsx3":
            self._init_pyttsx3()
        elif self.engine_name == "gtts":
            # gTTS doesn't need initialization
            logger.info("gTTS engine selected (online TTS)")
        else:
            raise ValueError(f"Unsupported TTS engine: {self.engine_name}")
    
    def _init_pyttsx3(self) -> None:
        """Initialize pyttsx3 engine."""
        try:
            import pyttsx3
            
            self._engine = pyttsx3.init()
            
            # Set properties
            self._engine.setProperty("rate", self.rate)
            self._engine.setProperty("volume", self.volume)
            
            # Set voice if available
            voices = self._engine.getProperty("voices")
            if voices and 0 <= self.voice_index < len(voices):
                self._engine.setProperty("voice", voices[self.voice_index].id)
                logger.debug(f"Using voice: {voices[self.voice_index].name}")
            
            logger.info("pyttsx3 engine initialized successfully")
            
        except ImportError:
            logger.error("pyttsx3 not installed. Install with: pip install pyttsx3")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize pyttsx3: {e}")
            raise
    
    def _start_worker(self) -> None:
        """Start the background speech worker thread."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        
        self._running = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name="SpeakerWorker"
        )
        self._worker_thread.start()
        logger.debug("Speaker worker thread started")
    
    def _worker_loop(self) -> None:
        """Background worker loop for processing speech queue."""
        while self._running:
            try:
                # Check priority queue first
                text = None
                
                try:
                    text = self._priority_queue.get_nowait()
                except queue.Empty:
                    pass
                
                # Then check regular queue
                if text is None:
                    try:
                        # Wait with timeout to allow clean shutdown
                        text = self._speech_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                
                if text:
                    self._speak_now(text)
                    
            except Exception as e:
                logger.error(f"Error in speaker worker: {e}")
                time.sleep(0.1)
    
    def speak(self, text: str) -> None:
        """
        Speak text synchronously (blocking).
        
        Args:
            text: Text to speak
        """
        if not self.enabled or not text:
            return
        
        self._speak_now(text)
    
    def speak_async(
        self,
        text: str,
        priority: bool = False
    ) -> bool:
        """
        Queue text for asynchronous speech.
        
        Args:
            text: Text to speak
            priority: If True, use priority queue
            
        Returns:
            True if text was queued, False if queue was full
        """
        if not self.enabled or not text:
            return False
        
        # Check for priority keywords
        if not priority:
            lower_text = text.lower()
            for phrase in self.priority_phrases:
                if phrase in lower_text:
                    priority = True
                    break
        
        try:
            if priority:
                self._priority_queue.put_nowait(text)
            else:
                self._speech_queue.put_nowait(text)
            
            logger.debug(f"Queued for speech{'(priority)' if priority else ''}: {text[:50]}")
            return True
            
        except queue.Full:
            logger.warning(f"Speech queue full, dropping: {text[:50]}")
            return False
    
    def _speak_now(self, text: str) -> None:
        """
        Speak text immediately.
        
        Args:
            text: Text to speak
        """
        # Check speak interval
        current_time = time.time()
        elapsed = current_time - self._last_speak_time
        
        if elapsed < self.speak_interval:
            time.sleep(self.speak_interval - elapsed)
        
        with self._lock:
            self._current_speech = text
        
        try:
            if self.engine_name == "pyttsx3":
                self._speak_pyttsx3(text)
            else:
                self._speak_gtts(text)
            
            self._last_speak_time = time.time()
            
        except Exception as e:
            logger.error(f"Speech failed: {e}")
        
        finally:
            with self._lock:
                self._current_speech = None
    
    def _speak_pyttsx3(self, text: str) -> None:
        """Speak using platform-native TTS (cross-platform)."""
        import subprocess
        import platform
        
        try:
            safe_text = text.replace('"', '\\"').replace("'", "\\'")
            
            if platform.system() == "Darwin":  # macOS
                subprocess.Popen(
                    ["say", "-r", "200", text],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
            elif platform.system() == "Windows":
                ps_command = f'''
                Add-Type -AssemblyName System.Speech
                $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
                $synth.Rate = 2
                $synth.Speak("{safe_text}")
                '''
                subprocess.Popen(
                    ["powershell", "-WindowStyle", "Hidden", "-Command", ps_command],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW
                )
            else:  # Linux
                subprocess.Popen(
                    ["espeak", text],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
            
            logger.debug(f"Spoke: {text[:50]}")
            
        except Exception as e:
            logger.error(f"Speech error: {e}")
    
    def _speak_gtts(self, text: str) -> None:
        """Speak using gTTS (Google Text-to-Speech)."""
        import io
        import tempfile
        
        from gtts import gTTS
        import pygame
        
        # Generate speech
        tts = gTTS(text=text, lang="en")
        
        # Save to temp file and play
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
            tts.save(fp.name)
            
            # Initialize pygame mixer if needed
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            
            # Play audio
            pygame.mixer.music.load(fp.name)
            pygame.mixer.music.play()
            
            # Wait for completion
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
    
    def stop(self) -> None:
        """Stop current speech and clear queues."""
        # Clear queues
        while not self._speech_queue.empty():
            try:
                self._speech_queue.get_nowait()
            except queue.Empty:
                break
        
        while not self._priority_queue.empty():
            try:
                self._priority_queue.get_nowait()
            except queue.Empty:
                break
        
        # Stop current speech
        if self.engine_name == "pyttsx3" and self._engine:
            try:
                self._engine.stop()
            except Exception:
                pass
        
        logger.debug("Speech stopped and queues cleared")
    
    def set_rate(self, rate: int) -> None:
        """
        Set speech rate.
        
        Args:
            rate: Words per minute
        """
        self.rate = rate
        
        if self.engine_name == "pyttsx3" and self._engine:
            self._engine.setProperty("rate", rate)
        
        logger.debug(f"Speech rate set to {rate}")
    
    def set_volume(self, volume: float) -> None:
        """
        Set speech volume.
        
        Args:
            volume: Volume level (0.0 to 1.0)
        """
        self.volume = max(0.0, min(1.0, volume))
        
        if self.engine_name == "pyttsx3" and self._engine:
            self._engine.setProperty("volume", self.volume)
        
        logger.debug(f"Speech volume set to {self.volume}")
    
    def set_voice(self, index: int) -> None:
        """
        Set voice by index.
        
        Args:
            index: Voice index
        """
        if self.engine_name != "pyttsx3" or self._engine is None:
            return
        
        voices = self._engine.getProperty("voices")
        if voices and 0 <= index < len(voices):
            self._engine.setProperty("voice", voices[index].id)
            self.voice_index = index
            logger.debug(f"Voice set to: {voices[index].name}")
    
    def get_available_voices(self) -> List[str]:
        """
        Get list of available voice names.
        
        Returns:
            List of voice names
        """
        if self.engine_name != "pyttsx3" or self._engine is None:
            return []
        
        voices = self._engine.getProperty("voices")
        return [v.name for v in voices] if voices else []
    
    @property
    def is_speaking(self) -> bool:
        """Check if currently speaking."""
        with self._lock:
            return self._current_speech is not None
    
    @property
    def queue_size(self) -> int:
        """Get current queue size."""
        return self._speech_queue.qsize() + self._priority_queue.qsize()
    
    def enable(self) -> None:
        """Enable speech output."""
        self.enabled = True
        logger.info("Speech enabled")
    
    def disable(self) -> None:
        """Disable speech output."""
        self.enabled = False
        self.stop()
        logger.info("Speech disabled")
    
    def shutdown(self) -> None:
        """Shutdown the speaker and cleanup resources."""
        self._running = False
        self.stop()
        
        if self._worker_thread:
            self._worker_thread.join(timeout=1.0)
        
        if self.engine_name == "pyttsx3" and self._engine:
            try:
                self._engine.stop()
            except Exception:
                pass
        
        logger.info("Speaker shutdown complete")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.shutdown()
    
    def __repr__(self) -> str:
        return (
            f"Speaker(engine={self.engine_name}, "
            f"rate={self.rate}, volume={self.volume}, "
            f"enabled={self.enabled})"
        )
