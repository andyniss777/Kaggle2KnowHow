"""Generate a small synthetic credit-risk style demo dataset."""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def main():
    random.seed(42)
    output_dir = Path(__file__).parent / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "demo_train.csv"

    rows = []
    tags = ["train"] * 320 + ["test"] * 80 + ["oot"] * 120
    months = [202401, 202402, 202403, 202404, 202405, 202406]
    user_types = ["new", "repeat", "premium"]

    for idx, tag in enumerate(tags, 1):
        mon = random.choice(months[:-1] if tag != "oot" else months[-2:])
        user_type = random.choices(user_types, weights=[0.45, 0.4, 0.15])[0]
        age = random.randint(21, 58)
        income = random.randint(6000, 45000)
        credit_limit = random.randint(3000, 80000)
        spend_30d = random.randint(1000, min(credit_limit, 30000))
        util_ratio = round(spend_30d / max(credit_limit, 1), 4)
        delinquency_3m = random.choices([0, 1, 2, 3], weights=[0.72, 0.18, 0.07, 0.03])[0]
        repay_ratio = round(random.uniform(0.15, 1.0), 4)
        risk_score = round(
            0.8 * util_ratio + 0.55 * delinquency_3m - 0.35 * repay_ratio - 0.000012 * income,
            4,
        )

        user_bias = {"new": 0.35, "repeat": 0.0, "premium": -0.45}[user_type]
        oot_bias = 0.12 if tag == "oot" else 0.0
        logit = -1.0 + 2.0 * util_ratio + 0.6 * delinquency_3m - 1.4 * repay_ratio + user_bias + oot_bias
        prob = sigmoid(logit)
        label = 1 if random.random() < prob else 0

        rows.append(
            {
                "user_id": f"U{idx:05d}",
                "mon": mon,
                "tag": tag,
                "user_type": user_type,
                "age": age,
                "income": income,
                "credit_limit": credit_limit,
                "util_ratio": util_ratio,
                "delinquency_3m": delinquency_3m,
                "spend_30d": spend_30d,
                "repay_ratio": repay_ratio,
                "risk_score": risk_score,
                "label": label,
            }
        )

    fieldnames = list(rows[0].keys())
    with open(output_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"demo data written to: {output_path}")
    print(f"rows={len(rows)}")


if __name__ == "__main__":
    main()
