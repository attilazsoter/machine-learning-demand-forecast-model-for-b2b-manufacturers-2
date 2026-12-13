"""Unit tests for the connection helper's environment handling - no database needed."""

import os

from demand_forecast import data_io


class TestLoadDotenv:
    def test_parses_key_value_pairs(self, tmp_path, monkeypatch):
        env_file = tmp_path / ".env"
        env_file.write_text(
            "# comment line\n"
            "TEST_DF_HOST=db.example.com\n"
            "TEST_DF_PORT=5432\n"
            'TEST_DF_PASS="quoted pass"\n'
            "\n"
            "broken line without equals\n"
        )
        for key in ("TEST_DF_HOST", "TEST_DF_PORT", "TEST_DF_PASS"):
            monkeypatch.delenv(key, raising=False)
        loaded = data_io.load_dotenv(env_file)
        assert loaded["TEST_DF_HOST"] == "db.example.com"
        assert loaded["TEST_DF_PORT"] == "5432"
        assert loaded["TEST_DF_PASS"] == "quoted pass"  # quotes stripped
        assert os.environ["TEST_DF_HOST"] == "db.example.com"

    def test_real_environment_wins_over_file(self, tmp_path, monkeypatch):
        env_file = tmp_path / ".env"
        env_file.write_text("TEST_DF_HOST=from-file\n")
        monkeypatch.setenv("TEST_DF_HOST", "from-shell")
        data_io.load_dotenv(env_file)
        assert os.environ["TEST_DF_HOST"] == "from-shell"  # CI-safe precedence

    def test_no_env_file_anywhere_is_silent(self, tmp_path, monkeypatch):
        # the find-flow: no .env in cwd or any parent -> empty result, no error
        monkeypatch.chdir(tmp_path)
        assert data_io.load_dotenv() == {}

    def test_find_env_file_walks_upward(self, tmp_path, monkeypatch):
        (tmp_path / ".env").write_text("TEST_DF_HOST=found\n")
        nested = tmp_path / "a" / "b"
        nested.mkdir(parents=True)
        found = data_io.find_env_file(nested)
        assert found == tmp_path / ".env"


class TestConnectValidation:
    def test_missing_variables_raise_keyerror(self, tmp_path, monkeypatch):
        for var in data_io._REQUIRED_VARS:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.chdir(tmp_path)  # no .env anywhere upward (tmp has no parents with .env)
        import pytest

        with pytest.raises(KeyError, match="SUPABASE_"):
            data_io.connect()
