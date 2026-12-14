"""Layer 2: per-user sliding-window velocity features behind a store interface (in-memory now, Redis later)."""
import math
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from datetime import datetime
from typing import Deque, Dict, Tuple

WINDOWS = {"10m": 600, "1h": 3_600, "24h": 86_400, "7d": 604_800}
HORIZON = max(WINDOWS.values())
VELOCITY_FEATURES = ([f"vel_count_{w}" for w in WINDOWS] + [f"vel_sum_{w}" for w in WINDOWS]
                     + ["secs_since_last_tx", "user_prior_tx_count", "amount_to_user_mean"])


class VelocityStore(ABC):
    """Contract for any backend. features() must only see events strictly before `ts`; record() appends."""

    @abstractmethod
    def features(self, user_id: str, ts: datetime, amount: float) -> Dict[str, float]: ...

    @abstractmethod
    def record(self, user_id: str, ts: datetime, amount: float) -> None: ...


class InMemoryVelocityStore(VelocityStore):
    # shortcut: single-process dict; swap for a Redis sorted-set implementation of VelocityStore for multi-worker serving
    def __init__(self) -> None:
        self._events: Dict[str, Deque[Tuple[float, float]]] = defaultdict(deque)
        self._totals: Dict[str, Tuple[int, float]] = defaultdict(lambda: (0, 0.0))

    def features(self, user_id: str, ts: datetime, amount: float) -> Dict[str, float]:
        now = ts.timestamp()
        past = [(t, a) for t, a in self._events.get(user_id, ()) if t < now]
        out: Dict[str, float] = {}
        for name, secs in WINDOWS.items():
            in_window = [a for t, a in past if t >= now - secs]
            out[f"vel_count_{name}"] = float(len(in_window))
            out[f"vel_sum_{name}"] = float(sum(in_window))
        count, total = self._totals.get(user_id, (0, 0.0))
        out["secs_since_last_tx"] = now - max(t for t, _ in past) if past else math.nan
        out["user_prior_tx_count"] = float(count)
        out["amount_to_user_mean"] = amount / (total / count) if count and total > 0 else math.nan
        return out

    def record(self, user_id: str, ts: datetime, amount: float) -> None:
        now = ts.timestamp()
        events = self._events[user_id]
        events.append((now, amount))
        latest = max(t for t, _ in events)
        while events and events[0][0] < latest - HORIZON:
            events.popleft()
        count, total = self._totals[user_id]
        self._totals[user_id] = (count + 1, total + amount)
