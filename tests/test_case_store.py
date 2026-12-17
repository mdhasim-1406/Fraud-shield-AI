import hashlib
import json

import numpy as np
import pytest

from rag.case_store import CaseStore, CaseStoreError, case_from_event
from schema import TransactionEvent
from conftest import event


class FakeEncoder:
    """Deterministic bag-of-words hashing encoder standing in for MiniLM (no network in tests)."""
    name, dim = "fake-bow", 64

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for tok in t.lower().split():
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1
        return out


def cases(n, offset=0):
    return [{"case_id": f"c{i}", "label": 1, "known_at": "2024-01-01", "text": f"merchant electronics tokyo amount {i} failed attempts {i % 5}"}
            for i in range(offset, offset + n)]


def test_persist_reload_no_duplicates_and_alignment(tmp_path):
    store = CaseStore.create(tmp_path, FakeEncoder(), cases(10))
    before = store.search("merchant electronics tokyo amount 3 failed attempts 3", top_k=1)[0]
    for _ in range(3):  # simulated restarts re-adding the same history must not duplicate vectors
        store = CaseStore.load(tmp_path, FakeEncoder())
        assert store.add(cases(10)) == 0
    assert len(store) == store.index.ntotal == 10
    assert store.search("merchant electronics tokyo amount 3 failed attempts 3", top_k=1)[0] == before
    assert before["case_id"] == "c3"
    assert store.add(cases(5, offset=10)) == 5
    reloaded = CaseStore.load(tmp_path, FakeEncoder())
    assert len(reloaded) == reloaded.index.ntotal == 15
    assert reloaded.search(cases(1, offset=12)[0]["text"], top_k=1)[0]["case_id"] == "c12"


def test_similarity_is_absolute_cosine_in_unit_range(tmp_path):
    store = CaseStore.create(tmp_path, FakeEncoder(), cases(5))
    hits = store.search(cases(1, offset=2)[0]["text"], top_k=5)
    assert hits[0]["similarity"] == pytest.approx(1.0, abs=1e-4)
    assert all(0 <= h["similarity"] <= 1 for h in hits)
    assert hits == sorted(hits, key=lambda h: -h["similarity"])


@pytest.mark.parametrize("corrupt", ["cases", "manifest_count", "encoder", "missing"])
def test_corrupt_or_mismatched_store_refuses_to_load(tmp_path, corrupt):
    CaseStore.create(tmp_path, FakeEncoder(), cases(4))
    if corrupt == "cases":
        data = json.loads((tmp_path / "cases.json").read_text())
        (tmp_path / "cases.json").write_text(json.dumps(data[:-1]))
    elif corrupt == "manifest_count":
        m = json.loads((tmp_path / "manifest.json").read_text())
        (tmp_path / "manifest.json").write_text(json.dumps({**m, "count": 99}))
    elif corrupt == "missing":
        (tmp_path / "index.faiss").unlink()
    enc = FakeEncoder()
    if corrupt == "encoder":
        enc.name = "other-model"
    with pytest.raises(CaseStoreError):
        CaseStore.load(tmp_path, enc)


def test_zero_vectors_are_rejected_not_silently_indexed(tmp_path):
    class Zero(FakeEncoder):
        def encode(self, texts):
            return np.zeros((len(texts), self.dim), dtype="float32")
    with pytest.raises(CaseStoreError):
        CaseStore.create(tmp_path, Zero(), cases(1))


def test_case_from_event_uses_canonical_text():
    c = case_from_event(TransactionEvent.model_validate(event()), 1, "history")
    assert c["case_id"] == "history:T_BASE" and "User USER_NEW_1" in c["text"] and "confirmed fraud" in c["text"]


# ---- offline tfidf backend (the default; must never touch the network or import torch)

def tfidf_cases(n=30):
    places = ["Tokyo", "London", "Mumbai", "Sydney", "New York"]
    cats = ["Electronics", "Travel", "Clothing", "Groceries", "Restaurants"]
    return [{"case_id": f"h{i}", "label": 1,
             "text": f"user u{i} online transaction in {places[i % 5]} at a {cats[i % 5]} merchant, {i % 5} failed attempts"}
            for i in range(n)]


def test_tfidf_store_roundtrip_without_passing_an_encoder(tmp_path):
    import sys
    from rag.case_store import TfidfEncoder, make_encoder
    store = CaseStore.create(tmp_path, make_encoder("tfidf"), tfidf_cases())
    assert isinstance(store.encoder, TfidfEncoder) and (tmp_path / "encoder.joblib").exists()
    q = tfidf_cases()[7]["text"]
    before = store.search(q, top_k=3)
    reloaded = CaseStore.load(tmp_path)  # encoder restored from the store itself
    assert reloaded.search(q, top_k=3) == before and before[0]["case_id"] == "h7"
    assert all(0 <= h["similarity"] <= 1 for h in before) and before[0]["similarity"] == pytest.approx(1.0, abs=1e-3)
    assert reloaded.add(tfidf_cases()) == 0 and len(reloaded) == reloaded.index.ntotal == 30
    assert "sentence_transformers" not in sys.modules and "torch" not in sys.modules


def test_tfidf_encoder_file_tamper_is_refused(tmp_path):
    from rag.case_store import make_encoder
    CaseStore.create(tmp_path, make_encoder("tfidf"), tfidf_cases())
    (tmp_path / "encoder.joblib").write_bytes(b"not the real encoder")
    with pytest.raises(CaseStoreError):
        CaseStore.load(tmp_path)


def test_backend_validation_and_too_few_cases(tmp_path):
    from rag.case_store import make_encoder
    with pytest.raises(ValueError):
        make_encoder("unsupported")
    with pytest.raises(CaseStoreError):
        CaseStore.create(tmp_path, make_encoder("tfidf"), tfidf_cases(2))


def test_failed_encode_does_not_poison_case_ids(tmp_path):
    class Flaky(FakeEncoder):
        fail = False
        def encode(self, texts):
            if self.fail:
                raise RuntimeError("encoder down")
            return super().encode(texts)
    enc = Flaky()
    store = CaseStore.create(tmp_path, enc, cases(3))
    enc.fail = True
    with pytest.raises(RuntimeError):
        store.add(cases(1, offset=10))
    enc.fail = False
    assert store.add(cases(1, offset=10)) == 1 and len(store) == store.index.ntotal == 4


def test_digest_mismatch_stops_before_faiss_decoder(tmp_path, monkeypatch):
    import faiss
    CaseStore.create(tmp_path, FakeEncoder(), cases(4))
    (tmp_path / "index.faiss").write_bytes(b"partial local write")

    def never(*_):
        pytest.fail("damaged case store must not reach FAISS decoder")

    monkeypatch.setattr(faiss, "read_index", never)
    with pytest.raises(CaseStoreError, match="checksum mismatch"):
        CaseStore.load(tmp_path, FakeEncoder())


def test_valid_digest_does_not_hide_mismatched_vector_dimensions(tmp_path):
    import faiss
    CaseStore.create(tmp_path, FakeEncoder(), cases(4))
    idx = faiss.IndexFlatIP(2)
    idx.add(np.ones((4, 2), dtype=np.float32))
    index_path = tmp_path / "index.faiss"
    faiss.write_index(idx, str(index_path))
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()),
                                "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest()}))
    with pytest.raises(CaseStoreError, match="dimensionality"):
        CaseStore.load(tmp_path, FakeEncoder())
