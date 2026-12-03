"""Tests for configuration management and credential safety."""

import pytest
from src.relay.config import (
    ConfigurationError,
    RelayConfig,
    get_config,
    is_groq_configured,
    load_config,
    validate_api_key,
)


def test_config_module_imports_successfully():
    """Verify that configuration module can be imported cleanly without exceptions."""
    import src.relay.config as config

    assert hasattr(config, "load_config")
    assert hasattr(config, "get_config")
    assert hasattr(config, "RelayConfig")
    assert hasattr(config, "ConfigurationError")


def test_missing_api_key_raises_configuration_error(monkeypatch):
    """Verify missing GROQ_API_KEY raises a clean ConfigurationError."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ConfigurationError) as exc_info:
        load_config(require_api_key=True)

    err_msg = str(exc_info.value)
    assert "GROQ_API_KEY" in err_msg
    assert "Missing required environment variable" in err_msg


def test_empty_api_key_raises_configuration_error(monkeypatch):
    """Verify empty or whitespace GROQ_API_KEY raises ConfigurationError."""
    monkeypatch.setenv("GROQ_API_KEY", "   ")

    with pytest.raises(ConfigurationError) as exc_info:
        load_config(require_api_key=True)

    err_msg = str(exc_info.value)
    assert "GROQ_API_KEY" in err_msg
    assert "Missing required environment variable" in err_msg


def test_placeholder_api_key_raises_configuration_error(monkeypatch):
    """Verify placeholder value from .env.example raises ConfigurationError."""
    monkeypatch.setenv("GROQ_API_KEY", "your_api_key_here")

    with pytest.raises(ConfigurationError) as exc_info:
        load_config(require_api_key=True)

    err_msg = str(exc_info.value)
    assert "placeholder" in err_msg.lower()


def test_secret_values_never_included_in_error_messages(monkeypatch):
    """Verify that sensitive secret values are NEVER leaked in exception messages."""
    sensitive_token = "gsk_super_secret_production_credential_token_9999"
    monkeypatch.setenv("GROQ_API_KEY", sensitive_token)

    # When testing validation error scenarios
    try:
        # Simulate any validation failure
        validate_api_key("")
    except ConfigurationError as e:
        assert sensitive_token not in str(e)

    # Even with an invalid placeholder, ensure the user input is not echoed unsafely
    try:
        validate_api_key("your_api_key_here")
    except ConfigurationError as e:
        assert sensitive_token not in str(e)


def test_secret_masked_in_repr_and_str(monkeypatch):
    """Verify that printing or logging RelayConfig masks the API key."""
    secret_key = "gsk_dummy_test_key_abc123"
    monkeypatch.setenv("GROQ_API_KEY", secret_key)
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    cfg = load_config(require_api_key=True)
    repr_str = repr(cfg)
    str_val = str(cfg)

    assert secret_key not in repr_str
    assert secret_key not in str_val
    assert "***" in repr_str
    assert cfg.groq_model == "llama-3.3-70b-versatile"


def test_valid_mock_configuration(monkeypatch):
    """Verify that configuration loads properly with mock environment variables."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_valid_mock_format_for_testing_only")
    monkeypatch.setenv("GROQ_MODEL", "custom-model-id")

    cfg = get_config(require_api_key=True)
    assert isinstance(cfg, RelayConfig)
    assert cfg.groq_model == "custom-model-id"
    assert cfg.project_root.is_dir()
    assert cfg.data_dir.name == "data"


def test_default_model_fallback_when_unset(monkeypatch):
    """Verify fallback to default model when GROQ_MODEL is empty."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_valid_key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    cfg = load_config(require_api_key=True)
    assert cfg.groq_model == "llama-3.3-70b-versatile"


def test_is_groq_configured_helper(monkeypatch):
    """Verify is_groq_configured returns accurate boolean flags safely."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert not is_groq_configured()

    monkeypatch.setenv("GROQ_API_KEY", "")
    assert not is_groq_configured()

    monkeypatch.setenv("GROQ_API_KEY", "your_api_key_here")
    assert not is_groq_configured()

    monkeypatch.setenv("GROQ_API_KEY", "gsk_real_looking_mock_key")
    assert is_groq_configured()


def test_gitignore_contains_security_exclusions():
    """Verify that .gitignore excludes sensitive files and virtual environments."""
    from src.relay.config import PROJECT_ROOT

    gitignore_path = PROJECT_ROOT / ".gitignore"
    assert gitignore_path.is_file(), ".gitignore must exist"

    content = gitignore_path.read_text(encoding="utf-8")
    lines = [line.strip() for line in content.splitlines()]

    # Critical security exclusions
    assert ".env" in lines
    assert any(".venv" in line for line in lines)
    assert any("__pycache__" in line for line in lines)
    assert any(".pytest_cache" in line for line in lines)

    # Must preserve example and documentation/results
    assert "!.env.example" in lines
    assert "!requirements.txt" in lines


def test_env_example_has_no_hardcoded_secrets():
    """Verify that .env.example contains only placeholders and no real secrets."""
    from src.relay.config import PROJECT_ROOT

    example_path = PROJECT_ROOT / ".env.example"
    assert example_path.is_file(), ".env.example must exist"

    content = example_path.read_text(encoding="utf-8")
    for line in content.splitlines():
        line = line.strip()
        if line.startswith("GROQ_API_KEY="):
            val = line.split("=", 1)[1].strip()
            assert val in ("", "your_api_key_here")

