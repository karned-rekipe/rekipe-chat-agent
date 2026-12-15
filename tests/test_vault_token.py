import os

from infrastructure.vault_token import refresh_vault_token_from_file


def test_refresh_vault_token_from_agent_sink(tmp_path, monkeypatch) -> None:
    token_file = tmp_path / "token"
    token_file.write_text("renewable-token\n", encoding="utf-8")
    monkeypatch.setenv("REKIPE_VAULT_TOKEN_FILE", str(token_file))
    monkeypatch.delenv("VAULT_TOKEN", raising=False)

    refresh_vault_token_from_file()

    assert os.environ["VAULT_TOKEN"] == "renewable-token"
