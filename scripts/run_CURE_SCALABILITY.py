import csv
import time
from pathlib import Path

import numpy as np

code = Path("scripts/run_CURE_SENSITIVITY.py").read_text()
context = {}

exec(
    code.split("for w, script in WORKLOADS.items():", 1)[0],
    context
)

ns, models = context["load_context"](
    "run_CURE_COMPOSITE.py", 1
)

OUT = Path("results/CURE_SCALABILITY")
OUT.mkdir(parents=True, exist_ok=True)

X = ns["X"]
original_sizes = ns["sizes"].copy()
original_capacity = ns["CAPACITY"]
original_budget = ns["BUDGET"]

original_count = len(original_sizes)

SIZES = (1000, 5000, 10000, 50000, 100000)
HOURS = tuple(range(120, 144))
REPETITIONS = 3

rng = np.random.RandomState(42)
permutation = rng.permutation(original_count)

results = []

for n in SIZES:

    print("\nFILES:", n, flush=True)

    if n < original_count:
        indices = permutation[:n]
    else:
        indices = np.resize(
            np.arange(original_count), n
        )

    sizes = original_sizes[indices].copy()

    ratio = sizes.sum()/original_sizes.sum()

    ns["sizes"] = sizes
    ns["N"] = n
    ns["CAPACITY"] = int(original_capacity*ratio)
    ns["BUDGET"] = int(original_budget*ratio)
    ns["STORAGE_WEIGHT"] = 0.1

    def predict(features):

        qlo = models["q05"].predict(
            features, num_threads=4
        )

        qhi = models["q95"].predict(
            features, num_threads=4
        )

        lo = np.maximum(0, np.minimum(qlo, qhi))
        hi = np.maximum(0, np.maximum(qlo, qhi))

        return lo, hi

    def decide(rf, lo, hi):

        output = ns["execute"](
            rf.copy(), lo, hi
        )

        if isinstance(output, tuple):
            output = output[0]

        return np.asarray(output, dtype=np.int64)

    warmup = X[119, indices]

    lo, hi = predict(warmup)

    decide(
        np.full(n, 3, dtype=np.int64), lo, hi
    )

    for rep in range(1, REPETITIONS+1):

        rf = np.full(n, 3, dtype=np.int64)

        total_changes = 0

        for t in HOURS:

            features = np.ascontiguousarray(
                X[t, indices]
            )

            start = time.perf_counter()

            lo, hi = predict(features)

            predicted = time.perf_counter()

            new_rf = decide(rf, lo, hi)

            finished = time.perf_counter()

            delta = new_rf-rf

            assert new_rf.shape == rf.shape
            assert np.all((new_rf >= 2) & (new_rf <= 4))
            assert np.all(np.abs(delta) <= 1)

            assert np.sum(
                sizes*np.abs(delta)
            ) <= ns["BUDGET"]

            assert np.sum(
                sizes*new_rf
            ) <= ns["CAPACITY"]

            changes = int(
                np.count_nonzero(delta)
            )

            total_changes += changes

            results.append({
                "files": n,
                "rep": rep,
                "hour": t,
                "prediction_ms":
                    (predicted-start)*1000,
                "decision_ms":
                    (finished-predicted)*1000,
                "total_ms":
                    (finished-start)*1000,
                "changes": changes
            })

            rf = new_rf

        if n == 10000:
            assert total_changes == 5344, total_changes

        print(
            "FILES:", n,
            "| REP:", rep,
            "| Changes:", total_changes,
            "| COMPLETED",
            flush=True
        )

with (OUT/"per_window.csv").open("w", newline="") as f:

    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )

    writer.writeheader()
    writer.writerows(results)

summary = []

for n in SIZES:

    rows = [
        r for r in results
        if r["files"] == n
    ]

    assert len(rows) == 72

    prediction = np.array([
        r["prediction_ms"] for r in rows
    ])

    decision = np.array([
        r["decision_ms"] for r in rows
    ])

    total = np.array([
        r["total_ms"] for r in rows
    ])

    summary.append({
        "files": n,
        "measurements": len(rows),
        "prediction_mean_ms": prediction.mean(),
        "decision_mean_ms": decision.mean(),
        "total_mean_ms": total.mean(),
        "total_std_ms": total.std(ddof=1),
        "total_p95_ms": np.percentile(total, 95),
        "total_max_ms": total.max()
    })

with (OUT/"summary.csv").open("w", newline="") as f:

    writer = csv.DictWriter(
        f, fieldnames=list(summary[0])
    )

    writer.writeheader()
    writer.writerows(summary)

print("\nCURE SCALABILITY COMPLETED")
