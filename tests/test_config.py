import os
import tempfile
import unittest

from predictions.config import Settings


class SettingsTest(unittest.TestCase):
    def test_no_secret_defaults(self):
        settings = Settings.from_env(environ={}, env_files=[])
        self.assertIsNone(settings.sgo_api_key)
        self.assertIsNone(settings.kalshi_api_key)
        self.assertEqual(settings.log_level, "INFO")

    def test_environment_beats_env_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env")
            with open(path, "w") as f:
                f.write("# comment\nSGO_API_KEY='from-file'\nKALSHI_API_KEY=file-kalshi\n")
            settings = Settings.from_env(
                environ={"SGO_API_KEY": "from-env", "NBA_LOG_LEVEL": "debug"}, env_files=[path]
            )
        self.assertEqual(settings.sgo_api_key, "from-env")
        self.assertEqual(settings.kalshi_api_key, "file-kalshi")
        self.assertEqual(settings.log_level, "DEBUG")


if __name__ == "__main__":
    unittest.main()
