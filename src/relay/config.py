"""Configuration management for The Relay.

Provides secure environment variable loading, configuration validation,
path resolution, and credential protection.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union
from dotenv import load_dotenv

# Resolve project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

# Disallowed placeholder values
PLACEHOLDER_API_KEYS = {
    "your_api_key_here",
    "<your_api_key_here>",
    "your-api-key-here",
    "placeholder",
    "xxx",
}

# Load environment variables on module import without overriding existing environment
if DEFAULT_ENV_PATH.is_file():
    load_dotenv(dotenv_path=DEFAULT_ENV_PATH, override=False)


class ConfigurationError(ValueError):
    """Raised when application configuration is missing or invalid."""
    pass


@dataclass(frozen=True)
class RelayConfig:
    """Immutable application configuration with safe credential masking."""

    groq_api_key: str
    groq_model: str
    project_root: Path
    data_dir: Path
    raw_data_dir: Path
    processed_data_dir: Path
    results_data_dir: Path
    papers_dir: Path
    reports_dir: Path
    docs_dir: Path

    def __repr__(self) -> str:
        """Prevent sensitive credential exposure in debug logs or interactive shells."""
        masked_key = "***" if self.groq_api_key else "<empty>"
        return (
            f"RelayConfig(groq_model='{self.groq_model}', "
            f"groq_api_key='{masked_key}', "
            f"project_root='{self.project_root}')"
        )

    def __str__(self) -> str:
        return self.__repr__()


def validate_api_key(api_key: Optional[str]) -> str:
    """Validate GROQ_API_KEY without exposing any secret values in error messages.

    Args:
        api_key: The API key candidate string.

    Returns:
        The validated API key string.

    Raises:
        ConfigurationError: If the key is missing, empty, or a known placeholder.
    """
    if api_key is None or not api_key.strip():
        raise ConfigurationError(
            "Missing required environment variable: GROQ_API_KEY. "
            "Please configure GROQ_API_KEY in your .env file or environment."
        )

    cleaned = api_key.strip()
    if cleaned.lower() in PLACEHOLDER_API_KEYS:
        raise ConfigurationError(
            "GROQ_API_KEY is set to a placeholder value. "
            "Please configure a valid Groq API key in your .env file or environment."
        )

    return cleaned


def is_groq_configured() -> bool:
    """Check whether GROQ_API_KEY is configured without raising an exception.

    Returns:
        True if GROQ_API_KEY is present and not a placeholder, False otherwise.
    """
    key = os.getenv("GROQ_API_KEY")
    if not key or not key.strip():
        return False
    return key.strip().lower() not in PLACEHOLDER_API_KEYS


def load_config(
    env_path: Optional[Union[str, Path]] = None,
    reload_env: bool = False,
    require_api_key: bool = True,
) -> RelayConfig:
    """Load and validate application configuration.

    Args:
        env_path: Optional custom path to a .env file.
        reload_env: Whether to reload environment variables from the file.
        require_api_key: Whether to enforce that GROQ_API_KEY is present and valid.

    Returns:
        An immutable RelayConfig instance.

    Raises:
        ConfigurationError: If required configuration is missing or invalid.
    """
    if env_path is not None:
        target_env = Path(env_path).resolve()
        if target_env.is_file():
            load_dotenv(dotenv_path=target_env, override=reload_env)
    elif reload_env and DEFAULT_ENV_PATH.is_file():
        load_dotenv(dotenv_path=DEFAULT_ENV_PATH, override=True)

    raw_key = os.getenv("GROQ_API_KEY")
    raw_model = os.getenv("GROQ_MODEL")

    if require_api_key:
        validated_key = validate_api_key(raw_key)
    else:
        validated_key = (raw_key or "").strip()

    model = raw_model.strip() if (raw_model and raw_model.strip()) else DEFAULT_GROQ_MODEL

    return RelayConfig(
        groq_api_key=validated_key,
        groq_model=model,
        project_root=PROJECT_ROOT,
        data_dir=PROJECT_ROOT / "data",
        raw_data_dir=PROJECT_ROOT / "data" / "raw",
        processed_data_dir=PROJECT_ROOT / "data" / "processed",
        results_data_dir=PROJECT_ROOT / "data" / "results",
        papers_dir=PROJECT_ROOT / "papers",
        reports_dir=PROJECT_ROOT / "reports",
        docs_dir=PROJECT_ROOT / "docs",
    )


def get_config(reload_env: bool = False, require_api_key: bool = True) -> RelayConfig:
    """Convenience alias for load_config."""
    return load_config(reload_env=reload_env, require_api_key=require_api_key)

