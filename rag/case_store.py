"""Layer 4 RAG: MiniLM embeddings + FAISS cosine index persisted together with aligned case metadata.

Files in the store dir: index.faiss, cases.json, manifest.json (count, dim, encoder, sha256 of both files).
load() refuses any store whose files disagree, so a restart can never misalign or duplicate vector IDs.
Usage: python -m rag.case_store [--limit N]   (EMBEDDING_BACKEND=tfidf by default: offline; minilm needs the HF model)
"""
import argparse
import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol

import faiss
import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

MANIFEST_VERSION = 1


class CaseStoreError(RuntimeError):
    pass


class Encoder(Protocol):
    name: str
    dim: int

    def encode(self, texts: List[str]) -> np.ndarray: ...


class MiniLMEncoder:
    """sentence-transformers all-MiniLM-L6-v2 (384-dim). Loads lazily; raises if the model cannot be loaded."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # heavy import kept off the sync scoring path
        self.name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, batch_size=64).astype("float32")


class TfidfEncoder:
    """Offline default (EMBEDDING_BACKEND=tfidf): TF-IDF + TruncatedSVD, fitted on the case corpus, no downloads.

    shortcut: lexical/latent-semantic similarity only; set EMBEDDING_BACKEND=minilm for neural embeddings.
    """
    name = "tfidf-svd"

    def __init__(self, n_components: int = 128):
        self.n_components, self.vectorizer, self.svd, self.dim = n_components, None, None, 0

    def fit(self, texts: List[str]) -> "TfidfEncoder":
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        X = vectorizer.fit_transform(texts)
        k = min(self.n_components, X.shape[1] - 1, X.shape[0] - 1)
        if k < 2:
            raise CaseStoreError("need at least 3 diverse cases to fit the tfidf encoder")
        self.vectorizer, self.svd, self.dim = vectorizer, TruncatedSVD(n_components=k, random_state=42).fit(X), k
        return self

    def encode(self, texts: List[str]) -> np.ndarray:
        if self.svd is None:
            raise CaseStoreError("tfidf encoder is not fitted")
        return self.svd.transform(self.vectorizer.transform(texts)).astype("float32")

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "TfidfEncoder":
        return joblib.load(path)  # only called after the file's sha256 matched the manifest


def make_encoder(backend: str, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Encoder:
    if backend == "tfidf":
        return TfidfEncoder()
    if backend == "minilm":
        return MiniLMEncoder(model_name)
    raise ValueError(f"EMBEDDING_BACKEND must be 'tfidf' or 'minilm', got {backend!r}")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any():
        raise CaseStoreError("encoder returned a zero vector")
    return vectors / norms


class CaseStore:
    def __init__(self, directory: Path, encoder: Encoder, index: faiss.Index, cases: List[Dict[str, Any]]):
        self.dir, self.encoder, self.index, self.cases = Path(directory), encoder, index, cases
        self._ids = {c["case_id"] for c in cases}
        self._lock = threading.Lock()

    # ---- lifecycle
    @classmethod
    def create(cls, directory: Path, encoder: Encoder, cases: List[Dict[str, Any]]) -> "CaseStore":
        if hasattr(encoder, "fit") and getattr(encoder, "svd", True) is None:
            encoder.fit([c["text"] for c in cases])
        store = cls(directory, encoder, faiss.IndexFlatIP(encoder.dim), [])
        store.add(cases)
        if not cases:
            store._persist()
        return store

    @classmethod
    def load(cls, directory: Path, encoder: Optional[Encoder] = None) -> "CaseStore":
        d = Path(directory)
        paths = {n: d / n for n in ("index.faiss", "cases.json", "manifest.json")}
        missing = [n for n, p in paths.items() if not p.exists()]
        if missing:
            raise CaseStoreError(f"case store at {d} is missing {missing}; run: python -m rag.case_store")
        try:
            m = json.loads(paths["manifest.json"].read_text())
            if m["version"] != MANIFEST_VERSION:
                raise ValueError("unsupported manifest version")
            if _sha(paths["index.faiss"]) != m["index_sha256"] or _sha(paths["cases.json"]) != m["cases_sha256"]:
                raise ValueError("checksum mismatch (partial write or manual edit)")
            cases = json.loads(paths["cases.json"].read_text())
            ids = {row["case_id"] for row in cases}
            if (not isinstance(cases, list) or not len(ids) == len(cases) == m["count"]
                    or any(not isinstance(row["case_id"], str) or not isinstance(row["text"], str) for row in cases)):
                raise ValueError("case metadata is incomplete, duplicated, or misaligned")
            enc_path = d / "encoder.joblib"
            if m.get("encoder_sha256") and (not enc_path.is_file() or _sha(enc_path) != m["encoder_sha256"]):
                raise ValueError("encoder.joblib missing or checksum mismatch")
            if encoder is None:
                encoder = TfidfEncoder.load(enc_path) if m.get("encoder_sha256") else MiniLMEncoder(m["encoder"])
            if m["encoder"] != encoder.name or m["dim"] != encoder.dim:
                raise ValueError("encoder does not match manifest")
            # Local, trusted artifacts only. Hashes detect accidental corruption, not malicious replacements.
            index = faiss.read_index(str(paths["index.faiss"]))
            if (not isinstance(index, faiss.IndexFlatIP) or index.d != encoder.dim or index.ntotal != len(cases)):
                raise ValueError("index type, dimensionality, or count does not match manifest")
        except (KeyError, TypeError, ValueError, AttributeError, RuntimeError) as exc:
            raise CaseStoreError(f"refusing to load case store: {exc}") from exc
        return cls(d, encoder, index, cases)

    def _persist(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp_index, tmp_cases = self.dir / "index.faiss.tmp", self.dir / "cases.json.tmp"
        faiss.write_index(self.index, str(tmp_index))
        tmp_cases.write_text(json.dumps(self.cases))
        tmp_enc = self.dir / "encoder.joblib.tmp"
        if hasattr(self.encoder, "save"):
            self.encoder.save(tmp_enc)
        manifest = {"version": MANIFEST_VERSION, "count": len(self.cases), "dim": self.encoder.dim,
                    "encoder": self.encoder.name, "index_sha256": _sha(tmp_index), "cases_sha256": _sha(tmp_cases),
                    "encoder_sha256": _sha(tmp_enc) if tmp_enc.exists() else None}
        tmp_manifest = self.dir / "manifest.json.tmp"
        tmp_manifest.write_text(json.dumps(manifest, indent=2))
        os.replace(tmp_index, self.dir / "index.faiss")
        os.replace(tmp_cases, self.dir / "cases.json")
        if tmp_enc.exists():
            os.replace(tmp_enc, self.dir / "encoder.joblib")
        os.replace(tmp_manifest, self.dir / "manifest.json")  # last: a crash before this fails the checksum on load

    # ---- operations
    def add(self, cases: List[Dict[str, Any]]) -> int:
        """Add cases not already present (by case_id). Returns how many were added."""
        with self._lock:
            seen, new = set(self._ids), []
            for c in cases:
                if c["case_id"] not in seen and "text" in c:
                    new.append(c)
                    seen.add(c["case_id"])
            if not new:
                return 0
            self.index.add(_normalize(self.encoder.encode([c["text"] for c in new])))
            self._ids = seen  # only after the vectors are in the index
            self.cases.extend(new)
            self._persist()
            return len(new)

    def retract(self, case_id: str) -> bool:
        """Remove a corrected positive from both IndexFlatIP and its aligned metadata."""
        with self._lock:
            if case_id not in self._ids:
                return False
            idx = next(i for i, row in enumerate(self.cases) if row["case_id"] == case_id)
            self.index.remove_ids(np.array([idx], dtype=np.int64))
            self.cases.pop(idx)
            self._ids.remove(case_id)
            self._persist()
            return True

    def search(self, text: str, top_k: int = 3,
               eligible: Optional[Callable[[Dict[str, Any]], bool]] = None) -> List[Dict[str, Any]]:
        with self._lock:
            count = self.index.ntotal
            params = None
            if eligible is not None:
                ids = np.array([i for i, case in enumerate(self.cases) if eligible(case)], dtype=np.int64)
                count = len(ids)
                params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(ids)) if count else None
            if count == 0 or top_k <= 0:
                return []
            scores, ids = self.index.search(_normalize(self.encoder.encode([text])), min(top_k, count), params=params)
            return [{**self.cases[i], "similarity": round(float(min(max(s, 0.0), 1.0)), 4)}
                    for s, i in zip(scores[0], ids[0]) if i >= 0]

    def __len__(self) -> int:
        return len(self.cases)


def case_from_event(event, label: int, source: str, known_at=None) -> Dict[str, Any]:
    outcome = "confirmed fraud" if label else "legitimate"
    if known_at is None:
        known_at = datetime.now(timezone.utc) if source == "feedback" else event.timestamp
    if known_at.tzinfo is not None:
        known_at = known_at.astimezone(timezone.utc).replace(tzinfo=None)
    known_at = max(known_at, event.timestamp)
    return {"case_id": f"{source}:{event.transaction_id}", "transaction_id": event.transaction_id, "label": int(label),
            "known_at": known_at.isoformat(),
            "source": source, "text": f"{event.to_context_text()} Outcome: {outcome}.",
            "amount": event.transaction_amount, "merchant_category": event.merchant_category,
            "location": event.location, "failed_transaction_count_7d": event.failed_transaction_count_7d}


def build_default_store(directory: Path, backend: str, limit: int = 2000, artifacts=None) -> CaseStore:
    """Only the generated training corpus is indexed by default, never imported customer data."""
    from config import settings
    model_dir = Path(artifacts or settings.ARTIFACTS_DIR) / "model"
    meta = json.loads((model_dir / "feature_meta.json").read_text())
    if meta["source"] != "synthetic_sessions":
        raise CaseStoreError("no approved case corpus for this data source")
    examples = json.loads((model_dir / "training_cases.json").read_text())[:limit]
    return CaseStore.create(directory, make_encoder(backend, settings.EMBEDDING_MODEL), examples)


def main(argv=None) -> None:
    from config import settings
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=2000, help="max training fraud cases to embed")
    args = ap.parse_args(argv)
    meta = json.loads((settings.ARTIFACTS_DIR / "model/feature_meta.json").read_text())
    store = build_default_store(settings.CASE_STORE_DIR / meta["dataset_sha256"], settings.EMBEDDING_BACKEND, args.limit)
    print(f"case store built: {len(store)} cases ({store.encoder.name}) at {store.dir}")


if __name__ == "__main__":
    main()
