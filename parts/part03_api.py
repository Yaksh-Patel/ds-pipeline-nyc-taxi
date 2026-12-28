"""Part 3d: pulling a paginated API politely. Runs against a fake server, so no network is needed.

python parts/part03_api.py
"""

from __future__ import annotations

import random
import time
from collections.abc import Iterator

import httpx

from taxi.data import save_result

RETRY = {429, 500, 502, 503, 504}  # "slow down" and "try again": anything else is our bug


def get(client: httpx.Client, url: str, params: dict, tries: int = 5) -> httpx.Response:
    for attempt in range(tries):
        try:
            r = client.get(url, params=params, timeout=30)
            if r.status_code not in RETRY:
                return r.raise_for_status()  # a 400 or 401 will not fix itself: fail now
            after = r.headers.get("Retry-After", "")
            # seconds, or sometimes an HTTP date: for a date, fall back to the backoff below
            wait = float(after) if after.replace(".", "", 1).isdigit() else 0.0
        except httpx.TransportError:  # dropped connection or timeout
            wait = 0.0
        if attempt < tries - 1:
            time.sleep(max(wait, random.uniform(0, 0.1 * 2**attempt)))  # use 1.0, not 0.1, for a real API
    raise RuntimeError(f"gave up on {url} {params} after {tries} tries")


def pages(client: httpx.Client, url: str, since: str, size: int = 1000) -> Iterator[list[dict]]:
    """Cursor pagination: ask for what comes after the last id seen, never for 'page 7'."""
    after = 0
    while True:
        batch = get(client, url, {"since": since, "after_id": after, "limit": size}).json()
        if not batch:
            return
        yield batch  # save each page raw before parsing it
        after = batch[-1]["id"]


def fake_server(rows: int):
    calls = {"n": 0}

    def handle(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 2:
            return httpx.Response(429, headers={"Retry-After": "0.2"})
        if calls["n"] == 4:
            return httpx.Response(503)
        a, n = int(req.url.params["after_id"]), int(req.url.params["limit"])
        return httpx.Response(200, json=[{"id": i} for i in range(a + 1, min(a + n, rows) + 1)])

    return httpx.MockTransport(handle), calls


if __name__ == "__main__":
    transport, calls = fake_server(rows=3500)
    with httpx.Client(transport=transport) as c:
        got = [
            row["id"]
            for page in pages(c, "https://api.example.com/trips", since="2024-01-01")
            for row in page
        ]
    assert got == list(range(1, 3501))  # nothing lost, nothing twice, despite two failures
    r = {"rows": len(got), "calls": calls["n"], "failed_calls": 2}
    save_result(3, {"api": r})
    print(r)
