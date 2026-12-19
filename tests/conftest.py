"""Test-run settings shared by every test module.

Unit tests run offline: model providers are disabled, provider keys are blanked
before src.agent loads .env (which never overrides explicit settings), and any
network connection other than loopback raises. The separate live smoke test
(tests/test_live_llm.py) runs only with ADMITGUIDE_LIVE_LLM=1.
"""

import os
import socket

import pytest

LIVE = os.getenv("ADMITGUIDE_LIVE_LLM") == "1"

# Tests never download models. If the embedding model is not cached, retrieval
# fails closed (exact fallback) instead of fetching about 130 MB mid-test.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

if not LIVE:
    os.environ["ADMITGUIDE_OFFLINE"] = "1"
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    for _key in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY",
                 "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
        os.environ[_key] = ""

    _LOOPBACK = {"127.0.0.1", "::1", "localhost", "0.0.0.0", "::"}
    _real_connect = socket.socket.connect
    _real_connect_ex = socket.socket.connect_ex

    def _check(sock: socket.socket, address: object) -> None:
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            host = address[0] if isinstance(address, tuple) else address
            if host not in _LOOPBACK:
                raise RuntimeError(f"Unit tests must not open network connections (to {host}).")

    def _guarded_connect(self, address):
        _check(self, address)
        return _real_connect(self, address)

    def _guarded_connect_ex(self, address):
        _check(self, address)
        return _real_connect_ex(self, address)

    socket.socket.connect = _guarded_connect
    socket.socket.connect_ex = _guarded_connect_ex


@pytest.fixture
def documents_only(monkeypatch):
    """Skip the verified-facts step, to test the document search and quote path itself."""
    import src.agent as agent

    monkeypatch.setattr(agent, "answer_from_facts", lambda *_args, **_kwargs: None)
