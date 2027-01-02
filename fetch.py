"""Download one web page, with limits and retries."""
import time

import httpx

MAX_BYTES = 5_000_000
ATTEMPTS = 3  # total tries, including the first
TIMEOUT_S = 10


class FetchError(Exception):
    pass


def make_client():
    return httpx.Client(timeout=TIMEOUT_S, follow_redirects=True,
                        headers={"User-Agent": "college-rag-ingest/1.0"})


def fetch_html(client, url, sleep=time.sleep):
    """Return (body_bytes, declared_encoding). Raise FetchError on failure."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with client.stream("GET", url) as response:
                status = response.status_code
                if status == 429 or status >= 500:
                    problem = f"HTTP {status}"  # temporary: retry
                elif status != 200:
                    raise FetchError(f"HTTP {status}")  # retrying won't help
                else:
                    kind = response.headers.get("content-type", "").split(";")[0]
                    if kind.strip().lower() not in ("text/html",
                                                    "application/xhtml+xml"):
                        raise FetchError(f"unsupported content type: {kind!r}")
                    body = bytearray()
                    for part in response.iter_bytes():
                        body += part
                        if len(body) > MAX_BYTES:
                            raise FetchError(f"page exceeds {MAX_BYTES} bytes")
                    return bytes(body), response.charset_encoding
        except httpx.TransportError as error:  # timeouts, resets, DNS
            problem = f"{type(error).__name__}: {error}"
        if attempt < ATTEMPTS:
            sleep(2 ** (attempt - 1))
    raise FetchError(f"{problem} after {ATTEMPTS} attempts")
