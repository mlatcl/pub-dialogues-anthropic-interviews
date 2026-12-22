import os
import re
from pathlib import Path

import pytest

from dialogue_interviews import extract, secrets


def test_term_matching_follows_dods_rule():
    assert extract.find_term("relies on ChatGPT answers", extract.PRODUCT_WORDS) == "chatgpt"
    assert extract.find_term("what people said", ["ai"]) is None          # word boundary
    assert extract.find_term("carbon-capture costs", ["carbon capture"]) == "carbon capture"


def test_key_var_for_models():
    assert secrets.key_var_for("gpt-4o-mini") == "OPENAI_API_KEY"
    assert secrets.key_var_for("text-embedding-3-large") == "OPENAI_API_KEY"


def test_ensure_api_key_never_returns_the_key(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TEST_KEY_VAR", raising=False)
    monkeypatch.setattr(secrets, "getpass", lambda prompt: "sk-secret-value")
    src = secrets.ensure_api_key("TEST_KEY_VAR")
    assert src == "prompt" and "sk-" not in src
    assert os.environ["TEST_KEY_VAR"] == "sk-secret-value"
    assert secrets.ensure_api_key("TEST_KEY_VAR") == "environment"


def test_ensure_api_key_without_prompt_raises(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TEST_KEY_VAR2", raising=False)
    with pytest.raises(RuntimeError):
        secrets.ensure_api_key("TEST_KEY_VAR2", prompt=False)


def test_no_keys_in_repo():
    """Guard against a key ever being pasted into tracked files."""
    root = Path(__file__).resolve().parent.parent
    pat = re.compile(r"sk-(proj-)?[A-Za-z0-9_\-]{20,}|sk-ant-[A-Za-z0-9_\-]{20,}")
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".ipynb", ".yml", ".yaml", ".md", ".toml", ".json"} \
                and not any(part in {"results", "data", ".git"} for part in p.parts):
            assert not pat.search(p.read_text(errors="ignore")), f"possible API key in {p}"
