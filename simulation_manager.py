"""Transaction simulator: generates canonical TransactionEvents and posts them to the real sync API.

It is a plain HTTP client. It never scores locally and never invents verdicts when the API fails; it logs the error.
Run standalone: python simulation_manager.py   (uses API_BASE_URL, SIMULATOR_INTERVAL)
"""
import asyncio
import logging
import random
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from schema import TransactionEvent, load_dataset

logger = logging.getLogger("fraudshield.simulator")
FRAUD_SHARE = 0.2


class TransactionSimulator:
    def __init__(self, api_base_url: str, dataset_path: Path, interval: float = 3.0, seed: Optional[int] = None,
                 n_personas: int = 200, transport: Optional[httpx.AsyncBaseTransport] = None):
        self.url = api_base_url.rstrip("/") + "/api/v1/analyze"
        self.interval, self.transport = interval, transport
        self.rng = random.Random(seed)
        df = load_dataset(dataset_path)
        last = df.groupby("user_id").tail(1)
        self.personas: List[Dict[str, Any]] = last.sample(min(n_personas, len(last)), random_state=seed).to_dict("records")
        self.clock = datetime.now(timezone.utc).replace(microsecond=0)
        self.sent = 0

    # ---- event generation (always schema-valid)
    def _base(self, persona: Dict[str, Any]) -> Dict[str, Any]:
        self.clock += timedelta(seconds=self.rng.randint(5, 90))
        fields = [f for f in TransactionEvent.model_fields if f not in ("risk_score", "fraud_label", "is_weekend")]
        event = {f: persona[f] for f in fields if f in persona}
        event.update(transaction_id=f"SIM-{uuid.uuid4().hex[:12]}", timestamp=self.clock.isoformat(),
                     transaction_amount=round(max(1.0, persona["avg_transaction_amount_7d"] * self.rng.uniform(0.3, 1.6)), 2),
                     failed_transaction_count_7d=self.rng.choice([0, 0, 1, 1, 2, 3]))
        return event

    def normal(self, persona) -> List[Dict[str, Any]]:
        return [self._base(persona)]

    def failed_attempts(self, persona) -> List[Dict[str, Any]]:
        return [{**self._base(persona), "failed_transaction_count_7d": 4, "authentication_method": "Password"}]

    def velocity_burst(self, persona) -> List[Dict[str, Any]]:
        events = []
        for _ in range(self.rng.randint(3, 5)):
            e = self._base(persona)
            events.append({**e, "transaction_type": "Online", "transaction_amount": round(self.rng.uniform(10, 150), 2)})
            self.clock -= timedelta(seconds=self.rng.randint(0, 60))  # keep the burst within minutes
        return events

    def account_drain(self, persona) -> List[Dict[str, Any]]:
        e = self._base(persona)
        return [{**e, "transaction_type": "Bank Transfer", "transaction_amount": round(e["account_balance"] * 0.95, 2),
                 "card_age": self.rng.randint(1, 20), "ip_address_flag": 1}]

    def impossible_travel(self, persona) -> List[Dict[str, Any]]:
        e = self._base(persona)
        other = [loc for loc in ("London", "Mumbai", "New York", "Sydney", "Tokyo") if loc != e["location"]]
        return [{**e, "location": self.rng.choice(other), "transaction_distance": round(self.rng.uniform(4000, 5000), 2),
                 "device_type": self.rng.choice(["Laptop", "Mobile", "Tablet"]), "ip_address_flag": 1}]

    def next_events(self) -> List[Dict[str, Any]]:
        persona = self.rng.choice(self.personas)
        if self.rng.random() < FRAUD_SHARE:
            scenario = self.rng.choice([self.failed_attempts, self.velocity_burst, self.account_drain, self.impossible_travel])
        else:
            scenario = self.normal
        events = scenario(persona)
        for e in events:
            TransactionEvent.model_validate(e)  # the simulator must never send a payload the API would reject
        return events

    # ---- transport
    async def send(self, client: httpx.AsyncClient, event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            resp = await client.post(self.url, json=event)
            resp.raise_for_status()
            result = resp.json()
        except (httpx.HTTPError, ValueError) as e:
            logger.error("simulator: API call failed for %s: %s", event["transaction_id"], e)
            return None
        self.sent += 1
        logger.info("simulator: %s %s p=%.3f %.1fms", result["transaction_id"], result["decision"],
                    result["probability"], result["latency_ms"])
        return result

    async def run(self, max_cycles: Optional[int] = None) -> None:
        async with httpx.AsyncClient(timeout=10.0, transport=self.transport, trust_env=False) as client:
            cycle = 0
            while max_cycles is None or cycle < max_cycles:
                await asyncio.sleep(self.interval)
                try:
                    for event in self.next_events():
                        await self.send(client, event)
                except Exception:  # noqa: BLE001 - one bad cycle must not kill the stream; the error is logged loudly
                    logger.exception("simulator: cycle failed")
                cycle += 1


if __name__ == "__main__":
    from config import settings
    logging.basicConfig(level=settings.LOG_LEVEL, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    asyncio.run(TransactionSimulator(settings.API_BASE_URL, settings.DATASET_PATH, settings.SIMULATOR_INTERVAL).run())
