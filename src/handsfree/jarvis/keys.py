"""API keys for cloud backends: read from the git-ignored .env file in the project root
(or from the environment). Keys never appear in code, logs or error messages."""
import os

from dotenv import load_dotenv

from .. import config

ENV_FILE = config.PROJECT_ROOT / ".env"


def get_key(name):
    load_dotenv(ENV_FILE, override=False)
    key = os.environ.get(name, "").strip()
    if not key or key.startswith("your-"):
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and put your key "
                           f"after {name}= (the .env file is git-ignored).")
    return key
