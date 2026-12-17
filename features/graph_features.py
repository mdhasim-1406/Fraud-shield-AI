"""Time-bounded account -> token -> peer associations. Never equate categories with identity."""
from bisect import bisect_left, insort
from collections import defaultdict

from features.velocity_store import epoch
from schema import TOKEN_FIELDS

ENTITY_ATTRIBUTES = ("device_type", "location", "merchant_category", "card_type")
GRAPH_FEATURES = ["graph_user_degree", "graph_new_attr_count"]
# Each type has a distinct namespace. A merchant and a recipient can use the same opaque string.
LINKS = {field: (field.split("_")[0], 1 if field == "terminal_id" else 24) for field in TOKEN_FIELDS}
ENTITY_FEATURES = ["entity_new_device"] + [f"entity_{kind}_other_users_{hours}h" for kind, hours in LINKS.values()]
CONFIRMED_FEATURES = [f"entity_{kind}_confirmed_{metric}" for kind, _ in LINKS.values()
                      for metric in ("users", "density")]


def evidence(values):
    """Readable aggregate evidence only, never a token, customer ID or inferred accusation."""
    lines = []
    for kind, hours in LINKS.values():
        total = values.get(f"entity_{kind}_other_users_{hours}h")
        confirmed = values.get(f"entity_{kind}_confirmed_users")
        if total and confirmed is not None:
            lines.append(f"Shared {kind} token in {hours}h: {confirmed:g} of {total:g} other accounts "
                         "had confirmed fraud. Association only.")
    return lines


class EntityGraph:
    def __init__(self, attributes=ENTITY_ATTRIBUTES):
        self.attributes = tuple(attributes)
        self.first = defaultdict(dict)
        self.tokens = defaultdict(list)
        self.outcomes = defaultdict(dict)

    def _attrs(self, event):
        return {(a, event[a]) for a in self.attributes if event.get(a) is not None}

    def _labels(self, user, now):
        for timeline in self.outcomes.get(user, {}).values():
            position = bisect_left(timeline, (now,))
            if position:
                yield timeline[position - 1][2]  # most recent *known* outcome of this transaction

    def features(self, event, *, advisory=False, extended=False):
        # The advisory keyword is kept for compatibility with standalone replay scripts.
        user, attrs = event["user_id"], self._attrs(event)
        now = epoch(event["timestamp"])
        known = {key for key, t in self.first.get(user, {}).items() if t < now}
        result = {"graph_user_degree": float(len(known)), "graph_new_attr_count": float(len(attrs - known)),
                  "graph_attr_fraud_density": None}
        result["entity_new_device"] = float("nan")
        for field, (kind, hours) in LINKS.items():
            # The external replay contains only devices; do not add columns for unavailable entity types.
            if not extended and field not in ("device_id", "terminal_id"):
                continue
            degree = f"entity_{kind}_other_users_{hours}h"
            hits, density = f"entity_{kind}_confirmed_users", f"entity_{kind}_confirmed_density"
            result[degree] = float("nan")
            if extended:
                result[hits] = result[density] = float("nan")
            if not event.get(field):
                continue
            rows = self.tokens.get((field, event[field]), [])
            stop = bisect_left(rows, (now,))
            recent = rows[bisect_left(rows, (now - hours * 3600,)):stop]
            peers = {other for _, other in recent if other != user}
            result[degree] = float(len(peers))
            if field == "device_id":
                result["entity_new_device"] = float(not any(u == user for _, u in rows[:stop]))
            if extended:
                n = sum(any(self._labels(peer, now)) for peer in peers)
                result[hits] = float(n)
                if peers:
                    result[density] = n / len(peers)
        return result

    def observe(self, event):
        user = event["user_id"]
        t = epoch(event["timestamp"])
        for attr in self._attrs(event):
            self.first[user][attr] = min(self.first[user].get(attr, t), t)
        for key in LINKS:
            if event.get(key):
                insort(self.tokens[(key, event[key])], (t, user))

    def add_label(self, event, label, known_at):
        observed = max(epoch(known_at), epoch(event["timestamp"]))
        history = self.outcomes[event["user_id"]].setdefault(event["transaction_id"], [])
        insort(history, (observed, len(history), int(label)))
