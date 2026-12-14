"""Layer 3b: user <-> attribute graph features (networkx).

The dataset's only real entity ID is user_id (see CLAUDE.md). The other link columns are low-cardinality
categories, so the graph is bipartite user <-> attribute value. Shared device / IP / card rings are not
derivable and are not faked; attributes missing from an event are skipped.
"""
from typing import Any, Dict, Iterable, Optional

import networkx as nx

ENTITY_ATTRIBUTES = ("device_type", "location", "merchant_category", "card_type")
GRAPH_FEATURES = ["graph_user_degree", "graph_new_attr_count", "graph_attr_fraud_density"]
PRIOR_STRENGTH = 20.0  # Laplace-style smoothing toward the global fraud rate for rarely labelled nodes


class EntityGraph:
    def __init__(self, attributes: Iterable[str] = ENTITY_ATTRIBUTES):
        self.attributes = tuple(attributes)
        self.g = nx.Graph()
        self.labelled = 0
        self.frauds = 0

    def _nodes(self, event: Dict[str, Any]):
        user = f"user:{event['user_id']}"
        attrs = [f"{a}:{event[a]}" for a in self.attributes if event.get(a) is not None]
        return user, attrs

    def features(self, event: Dict[str, Any]) -> Dict[str, float]:
        user, attrs = self._nodes(event)
        known = set(self.g.neighbors(user)) if user in self.g else set()
        prior = self.frauds / self.labelled if self.labelled else 0.0
        densities = []
        for node in attrs:
            data = self.g.nodes[node] if node in self.g else {}
            n, f = data.get("n", 0), data.get("fraud", 0)
            densities.append((f + PRIOR_STRENGTH * prior) / (n + PRIOR_STRENGTH))
        return {
            "graph_user_degree": float(len(known)),
            "graph_new_attr_count": float(sum(node not in known for node in attrs)),
            "graph_attr_fraud_density": sum(densities) / len(densities) if densities else prior,
        }

    def observe(self, event: Dict[str, Any], label: Optional[int] = None) -> None:
        user, attrs = self._nodes(event)
        self.g.add_node(user, kind="user")
        for node in attrs:
            if node not in self.g:
                self.g.add_node(node, kind="attribute", n=0, fraud=0)
            self.g.add_edge(user, node)
        if label is not None:
            self.add_label(event, label)

    def add_label(self, event: Dict[str, Any], label: int) -> None:
        """Attach a known outcome (training history or analyst feedback) to the event's attribute nodes."""
        _, attrs = self._nodes(event)
        for node in attrs:
            if node in self.g:
                self.g.nodes[node]["n"] += 1
                self.g.nodes[node]["fraud"] += int(label)
        self.labelled += 1
        self.frauds += int(label)
