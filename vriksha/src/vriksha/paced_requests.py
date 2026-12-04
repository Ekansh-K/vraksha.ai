"""Share a request pace across independent public-archive download sessions."""

import threading
import time

import requests


class RequestPacer:
    def __init__(self, interval=1.0):
        self.interval = interval
        self.next_request = 0.0
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            remaining = self.next_request - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            self.next_request = time.monotonic() + self.interval

    def cooldown(self, seconds):
        with self.lock:
            self.next_request = max(self.next_request, time.monotonic() + seconds)


class PacedSession(requests.Session):
    def __init__(self, pacer):
        super().__init__()
        self.pacer = pacer

    def get(self, url, **kwargs):
        for attempt in range(4):
            self.pacer.wait()
            response = super().get(url, **kwargs)
            if response.status_code not in {429, 502, 503, 504}:
                return response
            retry = response.headers.get("Retry-After", "")
            try:
                delay = max(0, float(retry))
            except ValueError:
                delay = 60.0 if response.status_code == 429 else 2.0 ** (attempt + 1)
            status = response.status_code
            response.close()
            if attempt == 3:
                raise requests.HTTPError(
                    f"Public archive returned HTTP {status} after bounded retries"
                )
            self.pacer.cooldown(delay)
        raise AssertionError("Unreachable retry branch")
