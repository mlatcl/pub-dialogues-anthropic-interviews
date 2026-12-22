"""API key handling. Keys are never written in code, config or notebook output.

Order of lookup:
1. the environment variable (e.g. ``OPENAI_API_KEY``) if already set;
2. a ``.env`` file in the working directory or a parent (gitignored), if
   python-dotenv is installed;
3. an interactive ``getpass`` prompt, which does not echo what you type.

The key is placed in ``os.environ`` for the current process only, so the
OpenAI client can find it. Nothing here prints, logs or returns the key itself.
"""

from __future__ import annotations

import os
from getpass import getpass

PROVIDER_KEY_VARS = {
    "claude": "ANTHROPIC_API_KEY",
    "gemini": "GOOGLE_API_KEY",
}


def key_var_for(model: str) -> str:
    """Environment variable holding the key for a model name."""
    for prefix, var in PROVIDER_KEY_VARS.items():
        if model.startswith(prefix) or model.startswith(f"{prefix}/"):
            return var
    return "OPENAI_API_KEY"


def ensure_api_key(var: str = "OPENAI_API_KEY", *, prompt: bool = True) -> str:
    """Make sure ``var`` is set in the environment; return where it came from.

    Returns one of ``"environment"``, ``".env"`` or ``"prompt"`` — never the key.
    Raises ``RuntimeError`` if no key is available and ``prompt`` is False.
    """
    if os.environ.get(var):
        return "environment"

    try:
        from dotenv import find_dotenv, load_dotenv

        path = find_dotenv(usecwd=True)
        if path:
            load_dotenv(path, override=False)
            if os.environ.get(var):
                return ".env"
    except ImportError:
        pass

    if not prompt:
        raise RuntimeError(f"{var} is not set (environment or .env).")

    value = getpass(f"Enter {var} (input hidden): ").strip()
    if not value:
        raise RuntimeError(f"No value entered for {var}.")
    os.environ[var] = value
    return "prompt"
