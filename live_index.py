"""A search index that follows changes to its source file while the app runs."""
import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np

log = logging.getLogger("rag.index")


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class LiveIndex:
    def __init__(self, source, embedder, model_name, cache_path):
        self.source = Path(source)
        self.embedder = embedder
        self.model_name = model_name  # vectors from different models can't be mixed
        self.cache_path = Path(cache_path)
        self._version = None
        self._snapshot = None  # (ids, records, vectors), always replaced together
        self.refresh()
        if self._snapshot is None:
            raise RuntimeError(f"Could not build an index from {self.source}")

    def refresh(self):
        """Rebuild if the source changed. On failure, keep serving the old index."""
        try:
            text = self.source.read_text(encoding="utf-8")
            version = _digest(text)
            if version == self._version:
                return
            snapshot = self._build(text)
        except Exception:
            log.exception("refresh failed, keeping previous index")
            return
        self._snapshot, self._version = snapshot, version

    def search(self, query, top_k):
        """Return (chunk_id, chunk_text, score, origins) tuples, best first."""
        self.refresh()
        ids, records, vectors = self._snapshot
        if not ids:
            return []
        scores = vectors @ self.embedder.encode(query, normalize_embeddings=True)
        best = scores.argsort()[::-1][:top_k]
        return [(ids[i][:8], records[i]["text"], float(scores[i]), records[i]["origins"])
                for i in best]

    def _build(self, text):
        # Keyed by content hash, so duplicates collapse and unchanged chunks are reused.
        # Split on "\n" only: JSON strings may contain other Unicode line breaks.
        records = (json.loads(line) for line in text.split("\n") if line.strip())
        by_id = {_digest(r["text"]): r for r in records}
        if not by_id:  # validly empty: serve nothing rather than stale data
            return [], [], None

        cache = self._load_cache()
        new = [i for i in by_id if i not in cache]
        if new:
            vectors = self.embedder.encode([by_id[i]["text"] for i in new],
                                           normalize_embeddings=True)
            cache.update(zip(new, vectors))

        ids = list(by_id)
        matrix = np.stack([cache[i] for i in ids])
        self._save_cache(ids, matrix)
        log.info("index built chunks=%d embedded=%d", len(ids), len(new))
        return ids, [by_id[i] for i in ids], matrix

    def _load_cache(self):
        try:
            with np.load(self.cache_path) as data:
                if str(data["model"]) != self.model_name:
                    return {}
                return dict(zip(data["ids"].tolist(), data["vectors"]))
        except FileNotFoundError:
            return {}
        except Exception:
            log.warning("cache unreadable, re-embedding", exc_info=True)
            return {}

    def _save_cache(self, ids, matrix):
        tmp = self.cache_path.with_suffix(".tmp")
        try:
            with open(tmp, "wb") as f:
                np.savez(f, model=self.model_name, ids=np.array(ids), vectors=matrix)
            os.replace(tmp, self.cache_path)  # atomic: never a half-written cache
        except OSError:
            log.warning("could not save cache", exc_info=True)