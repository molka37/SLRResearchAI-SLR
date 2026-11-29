"""Cache disque des vecteurs d'embedding et des scores de reranking (SQLite, bibliothèque standard).

Encoder un article avec un modèle dense ou noter des paires avec un cross-encoder coûte des secondes de
CPU ; le même texte revient d'une RQ à l'autre, d'un run à l'autre et dans le banc d'évaluation. Une base
SQLite par modèle (`.cache/embeddings/<modèle>.sqlite`) garde ces résultats : clé = hachage du texte (et de
la requête pour un score). SQLite gère seul l'accès concurrent : pas de `os.replace` sous Windows.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
from array import array
from pathlib import Path


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "model"


class VectorCache:
    def __init__(self, directory: str | Path, model_name: str):
        self.path = Path(directory) / f"{_slug(model_name)}.sqlite"
        self._lock = threading.Lock()
        self._connection: sqlite3.Connection | None = None  # ouverte au premier accès
        self.hits = 0
        self.misses = 0

    @property
    def _db(self) -> sqlite3.Connection:
        if self._connection is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(self.path, check_same_thread=False)
            self._connection.execute("CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, value BLOB NOT NULL)")
            self._connection.commit()
        return self._connection

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()

    def get_many(self, keys: list[str]) -> dict[str, list[float]]:
        found: dict[str, list[float]] = {}
        with self._lock:
            for start in range(0, len(keys), 500):
                batch = keys[start:start + 500]
                marks = ",".join("?" * len(batch))
                for key, blob in self._db.execute(f"SELECT key, value FROM entries WHERE key IN ({marks})", batch):
                    values = array("f")
                    values.frombytes(blob)
                    found[key] = values.tolist()
        self.hits += len(found)
        self.misses += len(set(keys)) - len(found)
        return found

    def set_many(self, items: dict[str, list[float]]) -> None:
        if not items:
            return
        with self._lock:
            self._db.executemany("INSERT OR REPLACE INTO entries (key, value) VALUES (?, ?)",
                                 [(key, array("f", values).tobytes()) for key, values in items.items()])
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
