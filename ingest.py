"""Text and HTML ingestion: sources.toml -> chunks.jsonl + ingest_report.json"""
import hashlib
import json
import logging
import os
import tomllib
from datetime import datetime, timezone
from pathlib import Path

from blocks import chunk_blocks, text_blocks
from extract_html import extract_html
from fetch import fetch_html, make_client

log = logging.getLogger("rag.ingest")

MAX_FILE_BYTES = 5_000_000
MIN_PAGE_CHARS = 80  # less than this is likely an error page or needs JavaScript
LOW_COVERAGE = 0.5
SUFFIXES = (".txt", ".html", ".htm")


class ConfigError(ValueError):
    """The manifest is wrong. Only a person can fix it, so startup must stop."""


def load_sources(manifest):
    """Return the URLs and files named by the manifest, in order, without duplicates."""
    manifest = Path(manifest)
    try:
        entries = tomllib.loads(manifest.read_text(encoding="utf-8")).get("source")
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"cannot read {manifest.name}: {error}") from error
    if not isinstance(entries, list) or not entries:
        raise ConfigError("manifest needs at least one [[source]] entry")

    files = {}  # a dict keeps order and removes duplicates
    for entry in entries:
        location = entry.get("location") if isinstance(entry, dict) else None
        if not isinstance(location, str) or not location.strip():
            raise ConfigError(f"source without a location: {entry!r}")
        if location.lower().startswith(("http://", "https://")):
            files[location] = None
            continue
        path = (manifest.parent / location).resolve()
        if path.is_dir():
            found = []
            for p in sorted(path.rglob("*")):
                if p.is_file() and p.suffix.lower() in SUFFIXES:
                    found.append(p)
                elif p.is_file():
                    log.warning("skipped unsupported file %s", p.name)
        elif path.is_file() and path.suffix.lower() in SUFFIXES:
            found = [path]
        else:
            raise ConfigError(f"not a URL, folder, or {'/'.join(SUFFIXES)} file: {location}")
        files.update(dict.fromkeys(found))
    return list(files)


def read_file(path):
    with open(path, "rb") as f:
        data = f.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"file exceeds {MAX_FILE_BYTES} bytes")
    return data


def _extract(source, client):
    """Return (title, blocks, extra_report_fields) for a URL or a file."""
    is_url = isinstance(source, str)
    if not is_url and source.suffix.lower() == ".txt":
        data = read_file(source)
        if b"\x00" in data:
            raise ValueError("file looks binary")
        return source.stem, list(text_blocks(data.decode("utf-8-sig"))), {}

    data, encoding = (fetch_html(client, source) if is_url
                      else (read_file(source), None))
    page = extract_html(data, encoding)
    size = sum(len(item) for block in page.blocks for item in block.items)
    if size < MIN_PAGE_CHARS:
        raise ValueError("too little text: error page or JavaScript-rendered?")
    extra = {"root": page.root, "coverage": page.coverage,
             "skipped_lists": page.skipped_lists}
    return page.title or (source if is_url else source.stem), page.blocks, extra


def _write_atomic(path, content):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def ingest(manifest, chunks_path, report_path, count_tokens, client=None):
    """Rebuild the chunk file from scratch. A failed source is left out."""
    manifest = Path(manifest)
    root = manifest.parent.resolve()
    chunks, report = {}, []

    sources = load_sources(manifest)
    client = client or make_client()
    for item in sources:
        source = (item if isinstance(item, str)
                  else Path(os.path.relpath(item, root)).as_posix())  # no home dirs
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            title, blocks, extra = _extract(item, client)
            texts = list(chunk_blocks(blocks, count_tokens))
            if not texts:
                raise ValueError("no usable text")
        except Exception as error:  # isolation: one bad source must not stop the rest
            log.warning("source=%s failed", source, exc_info=True)
            report.append({"source": source, "status": "failed",
                           "reason": f"{type(error).__name__}: {error}", "at": now})
            continue
        for text in texts:
            key = hashlib.sha256(text.encode("utf-8")).hexdigest()
            record = chunks.setdefault(key, {"text": text, "origins": []})
            if all(o["source"] != source for o in record["origins"]):
                record["origins"].append(
                    {"source": source, "title": title, "fetched_at": now})
        if extra.get("coverage", 1) < LOW_COVERAGE:
            log.warning("source=%s low coverage=%s", source, extra["coverage"])
        report.append({"source": source, "status": "ok",
                       "chunks": len(texts), "at": now, **extra})
    client.close()

    _write_atomic(Path(chunks_path), "".join(
        json.dumps(c, ensure_ascii=False) + "\n" for c in chunks.values()))
    _write_atomic(Path(report_path), json.dumps(report, indent=2))
    failed = sum(r["status"] == "failed" for r in report)
    log.info("ingest sources=%d failed=%d chunks=%d", len(report), failed, len(chunks))
    return len(chunks), failed
