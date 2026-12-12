"""Typed runtime settings read from environment variables.

Copy ``.env.example`` to ``.env`` (never commit it) or export the variables.
Nothing here has a secret default: a missing key stays ``None``.
"""

import logging
import os
from dataclasses import dataclass

PREDICTIONS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(PREDICTIONS_DIR)


def _env_file_values(paths):
    """Parse simple KEY=VALUE lines from the first existing .env file."""
    for path in paths:
        if os.path.exists(path):
            values = {}
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, value = line.split("=", 1)
                        values[key.strip()] = value.strip().strip('"').strip("'")
            return values
    return {}


def usable_api_key(value):
    """Treat the documented example value as unconfigured."""
    value = (value or "").strip()
    return value if value and value != "API_ key" else None


@dataclass(frozen=True)
class Settings:
    sgo_api_key: str | None = None
    cache_dir: str = os.path.join(PREDICTIONS_DIR, "cache")
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, environ=None, env_files=None):
        environ = os.environ if environ is None else environ
        if env_files is None:
            env_files = [os.path.join(PREDICTIONS_DIR, ".env"), os.path.join(PREDICTIONS_DIR, "..", ".env")]
        file_values = _env_file_values(env_files)

        def get(name, default=None):
            return environ.get(name) or file_values.get(name) or default

        return cls(
            sgo_api_key=usable_api_key(get("SGO_API_KEY")),
            # A relative NBA_CACHE_DIR is taken from the repo root, not the CWD.
            cache_dir=os.path.join(REPO_ROOT, get("NBA_CACHE_DIR", cls.cache_dir)),
            log_level=get("NBA_LOG_LEVEL", cls.log_level).upper(),
        )


# Where fetched data (game logs, team rankings, SGO and Kalshi responses) is
# cached: NBA_CACHE_DIR, relative values from the repo root, default
# predictions/cache. Model files are not cache and stay in predictions/cache.
CACHE_DIR = Settings.from_env().cache_dir


def configure_logging(settings=None):
    """Plain message-only logging for the command-line scripts."""
    settings = settings or Settings.from_env()
    logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO), format="%(message)s")
