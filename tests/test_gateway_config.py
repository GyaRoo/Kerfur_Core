import pytest

from kerfur_core import config
from kerfur_core.gateway import KEY_NAME, Gateway, load_key, parse_json_reply


def test_parse_plain_and_fenced_json():
    assert parse_json_reply('{"utterance": "hi"}') == {"utterance": "hi"}
    assert parse_json_reply('```json\n{"utterance": "hi"}\n```') == {"utterance": "hi"}
    assert parse_json_reply('```\n{"utterance": "hi"}\n```') == {"utterance": "hi"}


def test_parse_rejects_non_object():
    with pytest.raises(ValueError):
        parse_json_reply("[1, 2]")


@pytest.mark.parametrize("line", [
    f"{KEY_NAME}=sk-abc",
    f"export {KEY_NAME}=sk-abc",
    f'export {KEY_NAME}="sk-abc"',
    f"{KEY_NAME}='sk-abc'",
])
def test_key_from_secrets_file(tmp_path, monkeypatch, line):
    monkeypatch.delenv(KEY_NAME, raising=False)
    f = tmp_path / "secrets.env"
    f.write_text(f"OTHER=1\n{line}\n", encoding="utf-8")
    assert load_key(f) == "sk-abc"


def test_environment_wins_over_file(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_NAME, "from-env")
    f = tmp_path / "secrets.env"
    f.write_text(f"{KEY_NAME}=from-file\n", encoding="utf-8")
    assert load_key(f) == "from-env"


def test_missing_key_fails_the_call_and_is_counted(tmp_path, monkeypatch):
    monkeypatch.delenv(KEY_NAME, raising=False)
    g = Gateway("http://127.0.0.1:1/v1", "m", tmp_path / "nope.env")
    with pytest.raises(RuntimeError):
        g.call("sys", "user")
    s = g.status()
    assert s["calls"] == 1 and s["failures"] == 1 and "RuntimeError" in s["last_error"]


def test_config_defaults_and_overlay(tmp_path, monkeypatch):
    monkeypatch.setenv("KERFUR_HOME", str(tmp_path))
    cfg = config.load()
    assert cfg.memory_db_path == tmp_path / "memory.db"
    assert cfg.decay_tau_sec == 25.0

    (tmp_path / "core.toml").write_text(
        'port = 9000\n[affect]\ndecay_tau_sec = 40\n[llm]\nllm_model = "kerfur-local"\n'
        '[paths]\npersona_dir = "/srv/persona"\n',
        encoding="utf-8",
    )
    cfg = config.load()
    assert cfg.port == 9000
    assert cfg.decay_tau_sec == 40.0
    assert cfg.llm_model == "kerfur-local"
    assert str(cfg.persona_dir) == "/srv/persona"


def test_config_rejects_unknown_and_mistyped_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("KERFUR_HOME", str(tmp_path))
    (tmp_path / "core.toml").write_text("decay_tau = 40\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown setting"):
        config.load()
    (tmp_path / "core.toml").write_text('port = "9000"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="wrong type"):
        config.load()
