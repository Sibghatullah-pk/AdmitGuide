"""Test-run settings shared by every test module."""

import os

# Tests never download models. If the embedding model is not cached, retrieval
# fails closed (exact fallback) instead of fetching about 130 MB mid-test.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
