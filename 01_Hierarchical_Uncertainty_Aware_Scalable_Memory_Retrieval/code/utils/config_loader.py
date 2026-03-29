"""
Configuration loading utilities.
"""

import yaml
import os
from typing import Dict, Any, Optional
from pathlib import Path


def _resolve_config_path(config_path: Path) -> Optional[Path]:
    """Resolve config paths robustly across different working directories."""
    if config_path.exists():
        return config_path

    # Optional env override.
    env_path = os.getenv("LLMRESEARCH_CONFIG")
    if env_path:
        p = Path(env_path).expanduser()
        if p.exists():
            return p

    code_dir = Path(__file__).resolve().parents[1]  # .../code
    rel = config_path
    if not config_path.is_absolute():
        # Common bug: callers pass "code/config.yaml" while running from code/evaluation.
        rel_posix = config_path.as_posix()
        if rel_posix.startswith("code/"):
            rel = Path(rel_posix[len("code/"):])

    candidates = [
        code_dir / rel,
        code_dir / config_path.name,
        code_dir.parent / "code" / "config.yaml",
        code_dir.parent / "config.yaml",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    resolved = _resolve_config_path(Path(config_path))
    if resolved is None:
        # Keep runs from crashing; callers should handle missing config via defaults.
        return {
            "models": {"embedding": "BAAI/bge-large-en-v1.5"},
            "experiment": {"batch_size": 32, "num_epochs": 10, "learning_rate": 1e-4, "retrieval_k": 10},
            "datasets": {},
        }
    
    with open(resolved, 'r') as f:
        config = yaml.safe_load(f)

    if config is None:
        return {}
    
    # Resolve environment variables
    config = _resolve_env_vars(config)
    
    return config


def _resolve_env_vars(obj: Any) -> Any:
    """Recursively resolve environment variables in config."""
    if isinstance(obj, dict):
        return {k: _resolve_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_env_vars(item) for item in obj]
    elif isinstance(obj, str) and obj.startswith("${") and obj.endswith("}"):
        # Extract environment variable name
        env_var = obj[2:-1]
        return os.getenv(env_var, "")
    else:
        return obj


def get_config_value(config: Dict[str, Any], key_path: str, default: Any = None) -> Any:
    """
    Get nested config value using dot notation.
    
    Args:
        config: Configuration dictionary
        key_path: Dot-separated path (e.g., "models.embedding")
        default: Default value if not found
        
    Returns:
        Config value or default
    """
    keys = key_path.split('.')
    value = config
    
    for key in keys:
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return default
    
    return value
