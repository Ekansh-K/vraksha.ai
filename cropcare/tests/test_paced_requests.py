from types import SimpleNamespace

import pytest
import requests
from cropcare.paced_requests import PacedSession, RequestPacer


def test_shared_pacing_honors_429_and_does_not_read_failure_body(monkeypatch):
    current = [0.0]
    sleeps = []
    closed = []
    calls = []

    def sleep(seconds):
        sleeps.append(seconds)
        current[0] += seconds

    monkeypatch.setattr("cropcare.paced_requests.time.monotonic", lambda: current[0])
    monkeypatch.setattr("cropcare.paced_requests.time.sleep", sleep)
    results = iter(
        [
            SimpleNamespace(
                status_code=429,
                headers={"Retry-After": "60"},
                close=lambda: closed.append(True),
            ),
            SimpleNamespace(status_code=206),
            SimpleNamespace(status_code=206),
        ]
    )

    def get(*a, **kw):
        calls.append(current[0])
        return next(results)

    monkeypatch.setattr(requests.Session, "get", get)
    pacer = RequestPacer(1.0)
    with PacedSession(pacer) as first, PacedSession(pacer) as second:
        assert first.get("https://example.org/a").status_code == 206
        assert second.get("https://example.org/b").status_code == 206
    assert calls == [0.0, 60.0, 61.0]
    assert sleeps == [60.0, 1.0] and closed == [True]


def test_retry_is_bounded_and_200_is_returned_for_range_reader_to_reject(monkeypatch):
    monkeypatch.setattr("cropcare.paced_requests.time.sleep", lambda *a: None)
    monkeypatch.setattr(
        requests.Session, "get", lambda *a, **kw: SimpleNamespace(status_code=200)
    )
    with PacedSession(RequestPacer(0)) as session:
        assert session.get("url").status_code == 200
    calls = []

    def unavailable(*a, **kw):
        calls.append(1)
        return SimpleNamespace(
            status_code=429, headers={"Retry-After": "0"}, close=lambda: None
        )

    monkeypatch.setattr(requests.Session, "get", unavailable)
    with (
        PacedSession(RequestPacer(0)) as session,
        pytest.raises(requests.HTTPError, match="429"),
    ):
        session.get("url")
    assert len(calls) == 4
