from __future__ import annotations

import os
from pathlib import Path


def refresh_vault_token_from_file() -> None:
    """Refresh Arclith's Vault token from the renewable pod-agent sink."""

    token_file = os.getenv("REKIPE_VAULT_TOKEN_FILE")
    if not token_file:
        return
    token = Path(token_file).read_text(encoding="utf-8").strip()
    if not token:
        raise RuntimeError("Le fichier de token Vault est vide")
    os.environ["VAULT_TOKEN"] = token
