# -*- coding: utf-8 -*-
"""
ClearWay AI - Config Loader Module
====================================
YAML configuration loading and management.

Author: ClearWay AI Team
License: MIT
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Global config storage
_config: Optional[Dict[str, Any]] = None
_config_path: Optional[Path] = None


def load_config(
    config_path: Union[str, Path] = "config.yaml",
    reload: bool = False
) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        reload: Force reload even if already loaded
        
    Returns:
        Configuration dictionary
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config file is invalid
    """
    global _config, _config_path
    
    config_path = Path(config_path)
    
    # Return cached config if available
    if _config is not None and not reload and _config_path == config_path:
        return _config
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            _config = yaml.safe_load(f)
        
        _config_path = config_path
        logger.info(f"Configuration loaded from: {config_path}")
        
        return _config
        
    except yaml.YAMLError as e:
        logger.error(f"Invalid YAML in configuration file: {e}")
        raise


def get_config(
    *keys: str,
    default: Any = None
) -> Any:
    """
    Get a configuration value by dot-separated keys.
    
    Args:
        *keys: Configuration keys (e.g., "detection", "confidence_threshold")
        default: Default value if key not found
        
    Returns:
        Configuration value or default
        
    Example:
        >>> conf_threshold = get_config("detection", "confidence_threshold")
        >>> ocr_engine = get_config("ocr", "engine", default="easyocr")
    """
    global _config
    
    if _config is None:
        try:
            load_config()
        except FileNotFoundError:
            logger.warning("No configuration file found, using defaults")
            return default
    
    value = _config
    
    for key in keys:
        if isinstance(value, dict):
            value = value.get(key)
            if value is None:
                return default
        else:
            return default
    
    return value


def get_section(section: str) -> Dict[str, Any]:
    """
    Get an entire configuration section.
    
    Args:
        section: Section name (top-level key)
        
    Returns:
        Section dictionary or empty dict
    """
    global _config
    
    if _config is None:
        try:
            load_config()
        except FileNotFoundError:
            return {}
    
    return _config.get(section, {})


def save_config(
    config_path: Union[str, Path] = None,
    config: Dict[str, Any] = None
) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config_path: Output path (uses original path if None)
        config: Configuration to save (uses current config if None)
    """
    global _config, _config_path
    
    save_path = Path(config_path) if config_path else _config_path
    save_data = config if config is not None else _config
    
    if save_path is None:
        raise ValueError("No configuration path specified")
    
    if save_data is None:
        raise ValueError("No configuration data to save")
    
    with open(save_path, "w", encoding="utf-8") as f:
        yaml.dump(save_data, f, default_flow_style=False, sort_keys=False)
    
    logger.info(f"Configuration saved to: {save_path}")


def update_config(**kwargs) -> None:
    """
    Update configuration values in memory.
    
    Args:
        **kwargs: Key-value pairs to update (use __ for nested keys)
        
    Example:
        >>> update_config(detection__confidence_threshold=0.6)
    """
    global _config
    
    if _config is None:
        _config = {}
    
    for key, value in kwargs.items():
        # Handle nested keys with double underscore
        parts = key.split("__")
        
        target = _config
        for part in parts[:-1]:
            if part not in target:
                target[part] = {}
            target = target[part]
        
        target[parts[-1]] = value
    
    logger.debug(f"Configuration updated: {list(kwargs.keys())}")


class ConfigNamespace:
    """
    Configuration namespace for attribute-style access.
    
    Example:
        >>> config = ConfigNamespace(load_config())
        >>> print(config.detection.confidence_threshold)
    """
    
    def __init__(self, config_dict: Dict[str, Any]):
        """
        Initialize from configuration dictionary.
        
        Args:
            config_dict: Configuration dictionary
        """
        for key, value in config_dict.items():
            if isinstance(value, dict):
                setattr(self, key, ConfigNamespace(value))
            else:
                setattr(self, key, value)
    
    def __getattr__(self, name: str) -> Any:
        """Return None for missing attributes."""
        return None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert back to dictionary."""
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, ConfigNamespace):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result


def get_config_namespace() -> ConfigNamespace:
    """
    Get configuration as namespace for attribute access.
    
    Returns:
        ConfigNamespace object
    """
    global _config
    
    if _config is None:
        load_config()
    
    return ConfigNamespace(_config)


# Default configuration values
DEFAULT_CONFIG = {
    "project": {
        "name": "ClearWay AI",
        "version": "1.0.0",
        "log_level": "INFO",
        "debug_mode": False
    },
    "camera": {
        "source": 0,
        "width": 1280,
        "height": 720,
        "fps": 30
    },
    "detection": {
        "model_path": "yolov8n.pt",
        "confidence_threshold": 0.5,
        "iou_threshold": 0.45,
        "device": "auto"
    },
    "ocr": {
        "engine": "easyocr",
        "languages": ["en"],
        "min_confidence": 0.3
    },
    "tts": {
        "engine": "pyttsx3",
        "rate": 150,
        "volume": 1.0,
        "enabled": True
    }
}


def get_default_config() -> Dict[str, Any]:
    """Get default configuration dictionary."""
    return DEFAULT_CONFIG.copy()
