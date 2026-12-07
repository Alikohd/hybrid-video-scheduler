import httpx
import pytest

from hvs import worker


def test_retrying_survives_short_connection_breaks(monkeypatch):
    monkeypatch.setattr(worker.time, "sleep", lambda s: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return "ok"

    assert worker.retrying(flaky) == "ok" and len(calls) == 3


def test_retrying_gives_up_after_attempts(monkeypatch):
    monkeypatch.setattr(worker.time, "sleep", lambda s: None)

    def broken():
        raise httpx.ReadError("connection reset")

    with pytest.raises(httpx.ReadError):
        worker.retrying(broken, attempts=2)
