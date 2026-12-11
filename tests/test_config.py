import os
import tempfile
import unittest

from predictions.config import Settings


class SettingsTest(unittest.TestCase):
    def test_no_secret_defaults(self):
        settings = Settings.from_env(environ={}, env_files=[])
        self.assertIsNone(settings.sgo_api_key)
        self.assertEqual(settings.log_level, "INFO")

    def test_environment_beats_env_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env")
            with open(path, "w") as f:
                f.write("# comment\nSGO_API_KEY='from-file'\n")
            settings = Settings.from_env(
                environ={"SGO_API_KEY": "from-env", "NBA_LOG_LEVEL": "debug"}, env_files=[path]
            )
        self.assertEqual(settings.sgo_api_key, "from-env")
        self.assertEqual(settings.log_level, "DEBUG")

    def test_cache_dir_default_and_relative_resolve_from_repo_root(self):
        from predictions import config

        default = Settings.from_env(environ={}, env_files=[])
        self.assertEqual(default.cache_dir, os.path.join(config.PREDICTIONS_DIR, "cache"))
        rel = Settings.from_env(environ={"NBA_CACHE_DIR": "data/cache"}, env_files=[])
        self.assertEqual(rel.cache_dir, os.path.join(config.REPO_ROOT, "data", "cache"))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(Settings.from_env(environ={"NBA_CACHE_DIR": tmp}, env_files=[]).cache_dir, tmp)

    def test_clients_use_nba_cache_dir(self):
        from unittest import mock

        from predictions import kalshi_client, nba_fetcher, sgo_client

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"NBA_CACHE_DIR": tmp}):
            self.assertEqual(kalshi_client.KalshiClient().cache_dir, os.path.join(tmp, "kalshi"))
            self.assertEqual(sgo_client.SGOClient(api_key="dummy").cache_dir, os.path.join(tmp, "sgo"))
            try:
                fetcher = nba_fetcher.NBAFetcher()
            except ImportError:  # nba_api not installed
                fetcher = None
            if fetcher is not None:
                self.assertEqual(fetcher.cache_dir, tmp)

    def test_cache_dir_constant_and_readers_follow_env(self):
        import json
        import subprocess
        import sys

        from predictions import config

        code = (
            "import json, sys\n"
            "from predictions import config, market_signal, train_current_lines\n"
            "print(json.dumps([config.CACHE_DIR, len(market_signal.MarketSignal('2026-01-01').props),"
            " train_current_lines.CACHE_DIR, train_current_lines.MODEL_DIR]))\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "sgo"))
            with open(os.path.join(tmp, "sgo", "props_2026-01-01.json"), "w") as f:
                json.dump([{"player": "A", "stat": "pts", "line": 10.5}], f)
            env = {**os.environ, "NBA_CACHE_DIR": tmp}
            out = subprocess.run([sys.executable, "-c", code], cwd=config.REPO_ROOT, env=env,
                                 capture_output=True, text=True, check=True).stdout
        cache_dir, n_props, reader_dir, model_dir = json.loads(out.splitlines()[-1])
        self.assertEqual(cache_dir, tmp)
        self.assertEqual(n_props, 1)
        self.assertEqual(reader_dir, tmp)
        self.assertEqual(model_dir, os.path.join(config.PREDICTIONS_DIR, "cache"))

    def test_missing_cache_dir_is_a_clear_error(self):
        from unittest import mock

        from predictions import train_current_lines

        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "nope")
            with mock.patch.object(train_current_lines, "CACHE_DIR", missing):
                with self.assertRaisesRegex(FileNotFoundError, "NBA cache directory not found.*NBA_CACHE_DIR"):
                    train_current_lines._load_gamelog(123)

    def test_clear_cache_removes_only_fetcher_files(self):
        from predictions import nba_fetcher

        with tempfile.TemporaryDirectory() as tmp:
            for name in ("gamelog_1_2025-26.parquet", "team_rankings_2025-26.json", "keep.json"):
                open(os.path.join(tmp, name), "w").close()
            os.makedirs(os.path.join(tmp, "sgo"))
            fetcher = nba_fetcher.NBAFetcher.__new__(nba_fetcher.NBAFetcher)
            fetcher.cache_dir = tmp
            fetcher.clear_cache()
            self.assertEqual(sorted(os.listdir(tmp)), ["keep.json", "sgo"])


if __name__ == "__main__":
    unittest.main()


def test_provider_example_is_inert_in_environment_and_client():
    import pytest

    from predictions.sgo_client import SGOClient

    assert Settings.from_env(environ={"SGO_API_KEY": " API_ key "}, env_files=[]).sgo_api_key is None
    with pytest.raises(ValueError, match="No SGO API key"):
        SGOClient(api_key="API_ key")
