"""Milestone 1 tests: settings load from env, and secrets never leak via repr/str."""

from scout.config import (
    ConfidenceThresholds,
    credential_status,
    load_settings,
)

FAKE_KEY = "fake-secret-value-123"


def _clear(monkeypatch):
    for name in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GROQ_API_KEY", "GROQ_MODEL"):
        monkeypatch.delenv(name, raising=False)


def test_missing_credentials_reported_as_not_set(monkeypatch, tmp_path):
    _clear(monkeypatch)
    settings = load_settings(env_file=tmp_path / "missing.env")
    assert credential_status(settings) == {
        "ADZUNA_APP_ID": False,
        "ADZUNA_APP_KEY": False,
        "GROQ_API_KEY": False,
    }


def test_credentials_loaded_from_env_file(monkeypatch, tmp_path):
    _clear(monkeypatch)
    env = tmp_path / ".env"
    env.write_text(
        f"ADZUNA_APP_ID=abc\nADZUNA_APP_KEY={FAKE_KEY}\nGROQ_API_KEY={FAKE_KEY}\n"
    )
    settings = load_settings(env_file=env)
    assert all(credential_status(settings).values())
    assert settings.groq_api_key.get_secret_value() == FAKE_KEY


def test_secrets_never_appear_in_repr_or_str(monkeypatch, tmp_path):
    _clear(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    monkeypatch.setenv("ADZUNA_APP_KEY", FAKE_KEY)
    settings = load_settings(env_file=tmp_path / "missing.env")
    assert FAKE_KEY not in repr(settings)
    assert FAKE_KEY not in str(settings)
    assert FAKE_KEY not in settings.model_dump_json()


def test_blank_values_count_as_missing(monkeypatch, tmp_path):
    _clear(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "   ")
    settings = load_settings(env_file=tmp_path / "missing.env")
    assert credential_status(settings)["GROQ_API_KEY"] is False


def test_confidence_thresholds_are_configurable():
    custom = ConfidenceThresholds(high_min_support=50, medium_min_support=15)
    assert custom.high_min_support == 50
    assert ConfidenceThresholds().high_min_support == 30  # default unchanged
