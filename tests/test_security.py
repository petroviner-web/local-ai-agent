"""Security rules: SSRF protection for MCP index_url, the API key, and files never indexed."""

import socket

import pytest
from app.auth import ApiKeyMiddleware
from app.config import settings
from app.loaders import is_secret
from app.mcp_server import _public_url_problem
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:6333/collections",       # Qdrant on this machine
    "http://localhost:11434/api/tags",         # Ollama
    "http://192.168.1.1/",                     # the home router
    "http://10.0.0.5/",
    "http://169.254.169.254/latest/meta-data/",  # cloud metadata service (AWS keys!)
    "http://[::1]/",
])
def test_internal_addresses_are_refused(url):
    assert _public_url_problem(url) is not None


@pytest.mark.parametrize("url", ["ftp://example.com/file", "file:///etc/passwd", "http:///nohost"])
def test_only_http_with_a_host(url):
    assert "only http" in _public_url_problem(url)


def test_public_address_is_allowed(monkeypatch):
    # No real DNS in a test: pretend the name resolves to a public address.
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("93.184.215.14", 443))])
    assert _public_url_problem("https://example.com/page") is None


def test_dns_name_pointing_inside_is_refused(monkeypatch):
    # A public-looking name can resolve to an internal address ("DNS rebinding"): the IP decides.
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("10.1.2.3", 80))])
    assert _public_url_problem("http://looks-public.example/") is not None


# ------------------------------------------------------------------ API key

def _client() -> TestClient:
    app = FastAPI()

    @app.get("/")
    def page():
        return {"page": True}

    @app.get("/api/sources")
    def sources():
        return {"sources": []}

    app.add_middleware(ApiKeyMiddleware)
    return TestClient(app)


def test_without_a_configured_key_everything_is_open(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "")
    assert _client().get("/api/sources").status_code == 200


def test_with_a_key_the_api_needs_it(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "s3cret-test-key")
    client = _client()
    assert client.get("/api/sources").status_code == 401
    assert client.get("/api/sources", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/sources", headers={"Authorization": "Bearer s3cret-test-key"}).status_code == 200
    assert client.get("/").status_code == 200          # the page itself stays open


# ------------------------------------------------------------------ never indexed

@pytest.mark.parametrize("name", [".env", ".env.local", "id_rsa", "server.pem", "my-secret.txt",
                                  "credentials.json", "tokens.json", "vault.kdbx"])
def test_secret_files_are_skipped(name):
    assert is_secret(name)


@pytest.mark.parametrize("name", ["main.py", "README.md", "token_counter.py", "environment.md"])
def test_normal_files_are_indexed(name):
    assert not is_secret(name)
