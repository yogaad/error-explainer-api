"""Tests for error-explainer-api. Run: pip install pytest httpx && pytest.

The LLM endpoint is tested with a mocked llm_chat and with no API key
(clean 503). The /patterns endpoint is fully offline.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.pop("LLM_API_KEY", None)

from fastapi.testclient import TestClient

import app as app_module
from app import app

client = TestClient(app)


def test_root_and_health():
    assert client.get("/").json()["service"] == "error-explainer-api"
    assert client.get("/health").json()["status"] == "ok"


def test_explain_without_key_is_503():
    r = client.post("/explain", json={"error": "boom"})
    assert r.status_code == 503
    assert "LLM_API_KEY" in r.json()["error"]


def test_explain_with_mocked_llm(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    fake = (
        '{"explanation": "A None value was used as an object.", '
        '"likely_cause": "A variable is None.", '
        '"fix_steps": ["Check the assignment", "Add a None guard"], '
        '"severity": "high"}'
    )
    monkeypatch.setattr(app_module, "llm_chat", lambda system, user: (fake, None))
    r = client.post("/explain", json={"error": "AttributeError: 'NoneType' object has no attribute 'name'"})
    assert r.status_code == 200
    body = r.json()
    assert body["severity"] == "high"
    assert body["fix_steps"][0] == "Check the assignment"


# ---------------------------------------------------------------- new: /patterns
def test_patterns_module_not_found():
    body = client.post("/patterns", json={
        "error": "ModuleNotFoundError: No module named 'requests'",
    }).json()
    assert body["matched"] is True
    assert body["pattern"] == "module-not-found"
    assert body["severity"] == "medium"
    assert len(body["fix_steps"]) >= 2


def test_patterns_connection_refused():
    body = client.post("/patterns", json={
        "error": "requests.exceptions.ConnectionError: [Errno 111] Connection refused",
    }).json()
    assert body["matched"] is True
    assert body["pattern"] == "connection-refused"


def test_patterns_permission_and_keyerror():
    body = client.post("/patterns", json={"error": "PermissionError: [Errno 13] Permission denied: '/etc/x'"}).json()
    assert body["pattern"] == "permission-denied"
    body = client.post("/patterns", json={"error": "KeyError: 'user_id'"}).json()
    assert body["pattern"] == "key-error"


def test_patterns_specific_beats_generic():
    # NoneType errors also contain "object has no attribute" — must match
    # null-reference, not fall through to anything else.
    body = client.post("/patterns", json={
        "error": "AttributeError: 'NoneType' object has no attribute 'name'",
    }).json()
    assert body["pattern"] == "null-reference"


def test_patterns_no_match():
    body = client.post("/patterns", json={
        "error": "Something completely bespoke went wrong in module ZQX-9",
    }).json()
    assert body["matched"] is False
    assert body["pattern"] is None


def test_patterns_needs_no_llm_key():
    # LLM_API_KEY is unset for the whole module; /patterns must still work.
    assert not os.getenv("LLM_API_KEY")
    r = client.post("/patterns", json={"error": "ZeroDivisionError: division by zero"})
    assert r.status_code == 200
    assert r.json()["pattern"] == "division-by-zero"
