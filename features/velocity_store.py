"""Strict event-time windows for training and serving. Naive times mean UTC."""
import math
from abc import ABC, abstractmethod
from bisect import bisect_left, insort
from collections import defaultdict
from datetime import datetime, timezone

WINDOWS = {"10m": 600, "1h": 3_600, "24h": 86_400, "7d": 604_800, "30d": 2_592_000}
VELOCITY_FEATURES = ([f"vel_count_{w}" for w in WINDOWS] + [f"vel_sum_{w}" for w in WINDOWS]
                     + ["secs_since_last_tx", "user_prior_tx_count", "amount_to_user_mean", "amount_to_mean_30d"])


def epoch(ts: datetime) -> float:
    return (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).timestamp()


class VelocityStore(ABC):
    """Projection of a local journal. Backends must include all and only rows with timestamp < ts."""

    @abstractmethod
    def prior(self, user_id: str, now: float) -> list[tuple[float, float]]: ...

    @abstractmethod
    def record(self, user_id: str, ts: datetime, amount: float) -> None: ...

    def features(self, user_id: str, ts: datetime, amount: float) -> dict[str, float]:
        now = epoch(ts)
        past = self.prior(user_id, now)
        count, total = len(past), math.fsum(a for _, a in past)
        out = {"secs_since_last_tx": now - past[-1][0] if past else math.nan,
               "user_prior_tx_count": float(count),
               "amount_to_user_mean": amount * count / total if total else math.nan}
        for name, width in WINDOWS.items():
            start = bisect_left(past, (now - width,))
            out[f"vel_count_{name}"] = float(count - start)
            out[f"vel_sum_{name}"] = math.fsum(a for _, a in past[start:])
        out["amount_to_mean_30d"] = (amount * out["vel_count_30d"] / out["vel_sum_30d"]
                                      if out["vel_sum_30d"] else math.nan)
        return out


class InMemoryVelocityStore(VelocityStore):
    def __init__(self):
        self.events = defaultdict(list)

    def prior(self, user_id, now):
        rows = self.events.get(user_id, [])
        return rows[:bisect_left(rows, (now,))]

    def record(self, user_id, ts, amount):
        insort(self.events[user_id], (epoch(ts), amount))


class RedisVelocityStore(VelocityStore):
    """Optional local projection. A fresh namespace per boot avoids double-counting on journal replay."""

    def __init__(self, client):
        from uuid import uuid4
        self.redis = client
        self.prefix = f"fraudshield:{uuid4().hex}:"
        self.counts = defaultdict(int)

    def prior(self, user_id, now):
        key = self.prefix + user_id
        pipe = self.redis.pipeline()
        size, rows = pipe.zcard(key).zrangebyscore(key, "-inf", f"({now}", withscores=True).execute()
        if size != self.counts[user_id]:
            raise RuntimeError("velocity projection incomplete; restart to replay journal")
        return [(t, float(member.split(b":", 1)[1])) for member, t in rows]

    def record(self, user_id, ts, amount):
        key = self.prefix + user_id
        self.redis.zadd(key, {f"{self.counts[user_id]}:{amount}": epoch(ts)})
        self.counts[user_id] += 1

    def close(self):
        for user in self.counts:
            self.redis.unlink(self.prefix + user)
        self.redis.close()
