# -*- coding: utf-8 -*-
"""
ClearWay AI - Logger Module
=============================
Centralized logging configuration using loguru.

Features:
- Console and file logging
- Log rotation and compression
- Color-coded output
- Context-aware logging
- Performance logging

Author: ClearWay AI Team
License: MIT
"""

import sys
from pathlib import Path
from typing import Optional

from loguru import logger

# Remove default handler
logger.remove()

# Global logger instance
_initialized = False
_log_dir: Optional[Path] = None


def setup_logging(
    log_level: str = "INFO",
    log_dir: str = "logs",
    log_file: str = "clearway.log",
    console: bool = True,
    rotation: str = "10 MB",
    retention: str = "7 days",
    compression: str = "zip"
) -> None:
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files
        log_file: Log filename
        console: Enable console output
        rotation: Log file rotation size/time
        retention: How long to keep old logs
        compression: Compression format for rotated logs
    """
    global _initialized, _log_dir
    
    if _initialized:
        return
    
    # Create log directory
    _log_dir = Path(log_dir)
    _log_dir.mkdir(parents=True, exist_ok=True)
    
    # Console format with colors
    console_format = (
        "<green>{time:HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )
    
    # File format (no colors)
    file_format = (
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
        "{level: <8} | "
        "{name}:{function}:{line} | "
        "{message}"
    )
    
    # Add console handler
    if console:
        logger.add(
            sys.stderr,
            format=console_format,
            level=log_level,
            colorize=True,
            backtrace=True,
            diagnose=True
        )
    
    # Add file handler
    log_path = _log_dir / log_file
    logger.add(
        str(log_path),
        format=file_format,
        level=log_level,
        rotation=rotation,
        retention=retention,
        compression=compression,
        backtrace=True,
        diagnose=True,
        enqueue=True  # Thread-safe
    )
    
    # Add error-only file
    error_log_path = _log_dir / "errors.log"
    logger.add(
        str(error_log_path),
        format=file_format,
        level="ERROR",
        rotation=rotation,
        retention=retention,
        compression=compression,
        backtrace=True,
        diagnose=True,
        enqueue=True
    )
    
    _initialized = True
    logger.info(f"Logging initialized. Log directory: {_log_dir}")


def get_logger(name: str = None):
    """
    Get a logger instance.
    
    Args:
        name: Logger name (usually __name__)
        
    Returns:
        Logger instance bound to the given name
    """
    global _initialized
    
    if not _initialized:
        # Default initialization
        setup_logging()
    
    if name:
        return logger.bind(name=name)
    
    return logger


class LoggerContext:
    """
    Context manager for temporary logging context.
    
    Example:
        >>> with LoggerContext(request_id="123"):
        ...     logger.info("Processing request")
    """
    
    def __init__(self, **context):
        """
        Initialize with context variables.
        
        Args:
            **context: Key-value pairs for logging context
        """
        self.context = context
        self._token = None
    
    def __enter__(self):
        """Enter the logging context."""
        self._token = logger.configure(extra=self.context)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit the logging context."""
        logger.configure(extra={})


def log_performance(func=None, *, name: str = None, threshold_ms: float = 100):
    """
    Decorator to log function performance.
    
    Args:
        func: Function to wrap
        name: Custom name for logging
        threshold_ms: Only log if execution exceeds this threshold
        
    Returns:
        Wrapped function
    """
    import functools
    import time
    
    def decorator(fn):
        fn_name = name or fn.__name__
        
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            
            if elapsed_ms >= threshold_ms:
                logger.debug(f"{fn_name} took {elapsed_ms:.2f}ms")
            
            return result
        
        return wrapper
    
    if func is not None:
        return decorator(func)
    
    return decorator


def log_exceptions(func=None, *, reraise: bool = True, level: str = "ERROR"):
    """
    Decorator to log exceptions.
    
    Args:
        func: Function to wrap
        reraise: Re-raise exception after logging
        level: Logging level for exceptions
        
    Returns:
        Wrapped function
    """
    import functools
    
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                log_fn = getattr(logger, level.lower())
                log_fn(f"Exception in {fn.__name__}: {type(e).__name__}: {e}")
                
                if reraise:
                    raise
                
                return None
        
        return wrapper
    
    if func is not None:
        return decorator(func)
    
    return decorator


# Convenience exports
debug = logger.debug
info = logger.info
warning = logger.warning
error = logger.error
critical = logger.critical
exception = logger.exception
