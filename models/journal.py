"""Single-writer local decision log. No payment side effects. Keep this directory private."""
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from models.scorer import DuplicateTransaction


class Journal:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS decisions (
            tx TEXT PRIMARY KEY, request_key TEXT UNIQUE, response TEXT NOT NULL)""")

        self.db.execute("""CREATE TABLE IF NOT EXISTS outcomes (
            tx TEXT NOT NULL, known_at TEXT NOT NULL, label INTEGER NOT NULL)""")

        self.db.execute("""CREATE INDEX IF NOT EXISTS outcomes_by_tx ON outcomes (tx)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS label_requests (
            request_key TEXT PRIMARY KEY, payload TEXT NOT NULL)""")

    def confirm(self, tx, label, key, payload):
        now = datetime.now(timezone.utc)
        with self.db:
            if key:
                row = self.db.execute("SELECT payload FROM label_requests WHERE request_key=?", (key,)).fetchone()
                if row:
                    if row[0] != payload:
                        raise DuplicateTransaction("feedback key already used with different content")
                    return None
            previous = self.db.execute("SELECT label FROM outcomes WHERE tx=? ORDER BY rowid DESC LIMIT 1",
                                       (tx,)).fetchone()
            if key:
                self.db.execute("INSERT INTO label_requests VALUES (?,?)", (key, payload))
            if previous == (label,):
                return None
            self.db.execute("INSERT INTO outcomes VALUES (?,?,?)", (tx, now.isoformat(), label))
        return now

    def outcomes(self):
        query = "SELECT response, known_at, label FROM outcomes JOIN decisions USING (tx) ORDER BY outcomes.rowid"
        for response, at, label in self.db.execute(query):
            yield json.loads(response)["event"], label, datetime.fromisoformat(at)

    def records(self):
        for (response,) in self.db.execute("SELECT response FROM decisions ORDER BY rowid"):
            yield json.loads(response)

    def replay(self, key, event):
        if key is None:
            return None
        row = self.db.execute("SELECT response FROM decisions WHERE request_key=?", (self.digest(key),)).fetchone()
        if row:
            response = json.loads(row[0])
            if response["event"] != event.model_dump(mode="json"):
                raise DuplicateTransaction("idempotency key already used with a different payload")
            return response

    @staticmethod
    def digest(key):
        return hashlib.sha256(key.encode()).hexdigest() if key else None

    def append(self, key, result):
        response = result.to_dict()
        response["investigation_status"] = "PENDING" if result.decision != "ALLOW" or result.graph_alert else None
        with self.db:
            self.db.execute("INSERT INTO decisions VALUES (?,?,?)",
                            (result.transaction_id, self.digest(key), json.dumps(response, allow_nan=False)))
