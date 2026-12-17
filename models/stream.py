"""Seeded, deliberately synthetic payment histories. No threshold on a feature defines the label."""
import random
from datetime import datetime, timedelta

import pandas as pd

from schema import canonical_frame


def simulate(seed=42, days=240, sessions=150):
    rng = random.Random(seed)
    pick = rng.choice
    cities = ["Tokyo", "London", "Sydney", "Mumbai", "New York"]
    devices = ["Mobile", "Laptop", "Tablet"]
    categories = ["Groceries", "Travel", "Clothing", "Restaurants", "Electronics"]
    profiles = [(pick(cities), pick(devices), rng.lognormvariate(4, 0.9), rng.uniform(1200, 18000),
                 pick(["Amex", "Mastercard", "Visa", "Discover"])) for _ in range(500)]
    rows = []
    for day in range(days):
        start = datetime(2023, 1, 1) + timedelta(days=day)
        for _ in range(sessions):
            user = rng.randrange(len(profiles))
            home, usual, typical, balance, card = profiles[user]
            # Sample a latent compromised session first. Travel, new devices, group purchases
            # and legitimate bursts deliberately overlap. Later sessions shift toward mobile.
            fraud = rng.random() < 0.009
            burst = rng.random() < (0.54 if fraud else 0.08)
            away = rng.random() < (0.56 if fraud else 0.07)
            device = rng.random() < (0.67 if fraud else 0.09)
            shared = rng.random() < (0.35 if fraud else 0.025)
            token = (day % 28 + 500 if shared else rng.randrange(1500) if device else user)
            city = pick(cities) if away else home
            kind = pick(devices) if device else usual
            terminal = rng.randrange(160)
            minute = start + timedelta(seconds=rng.randrange(86400))
            for j in range(rng.randint(2, 5) if burst else 1):
                amount = rng.lognormvariate(0, 0.72) * typical
                if rng.random() < (0.52 if fraud else 0.045):
                    amount *= rng.uniform(2, 7)
                rows.append(dict(
                    transaction_id=f"S{len(rows)}", user_id=f"U{user}",
                    timestamp=minute + timedelta(seconds=j * rng.randint(10, 180)),
                    transaction_amount=round(amount, 2), transaction_type=pick(["POS", "Online"]),
                    account_balance=round(balance, 2), device_type="Mobile" if day > 180 and rng.random() < .2 else kind,
                    location=city, merchant_category=pick(categories), card_type=card, card_age=100 + day,
                    transaction_distance=round(rng.expovariate(0.012), 2),
                    device_id=f"D{token}" if rng.random() > .1 else None, terminal_id=f"M{terminal}",
                    ip_address_flag=int(rng.random() < (.14 if fraud else .04)),
                    authentication_method=pick(["OTP", "Biometric", "PIN", "Password"]),
                    previous_fraudulent_activity=0, daily_transaction_count=j + 1,
                    avg_transaction_amount_7d=round(typical, 2),
                    failed_transaction_count_7d=rng.randint(0, 4) if rng.random() < (.22 if fraud else .035) else 0,
                    fraud_label=int(fraud)))
    return canonical_frame(pd.DataFrame(rows))
