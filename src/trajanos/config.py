"""Deployment settings, read once from the environment."""

import os
from pathlib import Path

DATABASE_URL = os.environ.get("TRAJANOS_DATABASE_URL", "postgresql://localhost/trajanos")
STORE_URL = os.environ.get("TRAJANOS_STORE_URL", "memory://")  # memory:// or postgresql://
STORAGE_URL = os.environ.get("TRAJANOS_STORAGE_URL", "file://data/artifacts")  # file:// or s3://
DATA_DIR = Path(os.environ.get("TRAJANOS_DATA_DIR", "data"))
MODEL_DIR = DATA_DIR / "models"
REAL_DATA_DIR = os.environ.get("TRAJANOS_REAL_DATA")  # Unset -> real-data tests are skipped
PRODUCT_MODE = os.environ.get("TRAJANOS_PRODUCT_MODE", "1") == "1"  # Licence firewall on
LLM_PROVIDER = os.environ.get("TRAJANOS_LLM_PROVIDER", "anthropic")  # Note: decided in OD-08
LLM_REPLAY = os.environ.get("TRAJANOS_LLM_REPLAY", "off")  # off | record | replay (llm gateway)
AUTH_MODE = os.environ.get("TRAJANOS_AUTH_MODE", "oidc")  # dev (HS256, AUTH_SECRET) | oidc
AUTH_SECRET = os.environ.get("TRAJANOS_AUTH_SECRET")  # HS256 key of dev tokens; unset in oidc
OIDC_ISSUER = os.environ.get("TRAJANOS_OIDC_ISSUER")  # Expected "iss" of OIDC access tokens
OIDC_AUDIENCE = os.environ.get("TRAJANOS_OIDC_AUDIENCE")  # Expected "aud"
OIDC_JWKS_URL = os.environ.get("TRAJANOS_OIDC_JWKS_URL")  # Signing keys of the issuer
