import csv
from pathlib import Path
from itertools import product

import numpy as np

OUT = Path("results/CURE_CONSOLIDATED")
OUT.mkdir(parents=True, exist_ok=True)

WORKLOADS = ("W1", "W2", "W3")

METHODS = [
    "Fixed-RF2",
    "Fixed-RF3",
    "Fixed-RF4",
    "Frequency",
    "DRFC",
    "CS-Grey-Markov",
    "DLPR",
    "LightGBM-Only",
    "LightGBM-Hysteresis",
    "QR-Midpoint",
    "CURE"
]

REAL_METHODS = [
    "Fixed-RF2",
    "Fixed-RF3",
    "Fixed-RF4",
    "Frequency",
    "LightGBM-Only",
    "QR-Midpoint",
    "CURE"
]

METRICS = [
    "requested_gib",
    "remote_gib",
    "migration_gib",
    "network_gib",
    "network_gain_vs_rf3_pct",
    "storage_gib",
    "storage_saving_vs_rf3_pct",
    "total_cost",
    "changes",
    "increases",
    "decreases",
    "unprofitable",
    "unprofitable_pct",
    "bad_increases",
    "change_gib"
]


def read_csv(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    assert rows
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def normalize_method(method):
    return {
        "Point": "LightGBM-Only",
        "QR": "QR-Midpoint"
    }.get(method, method)


extra_sources = {
    "DRFC": "results/DRFC_COMPARISON/summary.csv",
    "CS-Grey-Markov":
        "results/CS_GREY_MARKOV_COMPARISON/summary.csv",
    "DLPR": "results/DLPR_COMPARISON/summary.csv",
    "LightGBM-Hysteresis":
        "results/LIGHTGBM_HYSTERESIS/summary.csv"
}

extra = {
    method: read_csv(path)
    for method, path in extra_sources.items()
}

offline = []
comparisons = []

for w in WORKLOADS:

    rows = read_csv(
        Path("results/CURE_QR_"+w)/"summary.csv"
    )

    data = {
        normalize_method(r["method"]): r
        for r in rows
    }

    for method, rows in extra.items():

        selected = [
            r for r in rows
            if r["workload"] == w
        ]

        assert len(selected) == 1, (w, method)

        data[method] = selected[0]

    assert set(data) == set(METHODS), (
        w, set(data)
    )

    cure = data["CURE"]

    requested = float(cure["requested_gib"])

    for method in METHODS:

        source = data[method]

        row = {
            "workload": w,
            "method": method
        }

        for metric in METRICS:
            row[metric] = float(source[metric])

        assert np.isclose(
            row["requested_gib"], requested
        )

        assert np.isclose(
            row["network_gib"],
            row["remote_gib"]+row["migration_gib"]
        )

        assert row["changes"] == (
            row["increases"]+row["decreases"]
        )

        row["bad_decreases"] = (
            row["unprofitable"]
            -row["bad_increases"]
        )

        assert row["bad_decreases"] >= 0

        offline.append(row)

        if method == "CURE":
            continue

        comparison = {
            "workload": w,
            "baseline": method
        }

        for metric in (
            "network_gib",
            "storage_gib",
            "total_cost",
            "migration_gib",
            "changes",
            "unprofitable",
            "bad_increases"
        ):

            baseline = float(source[metric])

            proposed = float(cure[metric])

            comparison[metric+"_reduction_pct"] = (
                100*(baseline-proposed)/baseline
                if baseline > 0 else ""
            )

        comparisons.append(comparison)

assert len(offline) == 33
assert len(comparisons) == 30

write_csv(
    OUT/"offline_summary.csv", offline
)

write_csv(
    OUT/"offline_gains.csv", comparisons
)

print(
    "OFFLINE RESULTS VERIFIED:",
    len(offline),
    flush=True
)

real = read_csv(
    "results/CURE_REAL_W1_AGGREGATED.csv"
)

assert len(real) == 21

assert sum(
    int(r["requests"]) for r in real
) == 504000

real_metrics = [
    "mean_response_ms",
    "p95_response_ms",
    "p99_response_ms",
    "mean_service_ms",
    "p95_service_ms",
    "throughput_mib_s",
    "local_pct",
    "remote_gib",
    "storage_gib",
    "changes",
    "added_gib",
    "removed_gib",
    "replication_seconds",
    "read_seconds",
    "read_and_replication_seconds"
]

real_data = {}

for method in REAL_METHODS:

    rows = sorted(
        [
            r for r in real
            if normalize_method(r["method"]) == method
        ],
        key=lambda r: int(r["rep"])
    )

    assert len(rows) == 3
    assert [int(r["rep"]) for r in rows] == [1, 2, 3]

    real_data[method] = {
        metric: np.array([
            float(r[metric]) for r in rows
        ])
        for metric in real_metrics
    }

statistics = []

for method in REAL_METHODS:

    row = {
        "method": method,
        "repetitions": 3
    }

    for metric in real_metrics:

        x = real_data[method][metric]

        row[metric+"_mean"] = x.mean()
        row[metric+"_std"] = x.std(ddof=1)
        row[metric+"_min"] = x.min()
        row[metric+"_max"] = x.max()

        row[metric+"_cv_pct"] = (
            100*x.std(ddof=1)/x.mean()
            if x.mean() > 0 else ""
        )

    statistics.append(row)

write_csv(
    OUT/"real_statistics.csv", statistics
)

real_gains = []

for method in REAL_METHODS:

    if method == "CURE":
        continue

    for metric in real_metrics:

        baseline = real_data[method][metric]
        cure = real_data["CURE"][metric]

        higher_is_better = metric in (
            "throughput_mib_s",
            "local_pct"
        )

        sign = -1 if higher_is_better else 1

        gains = [
            100*sign*(b-c)/b if b > 0 else ""
            for b, c in zip(baseline, cure)
        ]

        overall = (
            100*sign*(baseline.mean()-cure.mean())
            /baseline.mean()
            if baseline.mean() > 0 else ""
        )

        real_gains.append({
            "baseline": method,
            "metric": metric,
            "rep1_gain_pct": gains[0],
            "rep2_gain_pct": gains[1],
            "rep3_gain_pct": gains[2],
            "overall_gain_pct": overall
        })

write_csv(
    OUT/"real_gains.csv", real_gains
)


def exact_permutation_test(differences):

    differences = np.asarray(differences)

    observed = abs(differences.mean())

    values = []

    for signs in product(
        (-1, 1), repeat=len(differences)
    ):

        statistic = abs(
            (differences*np.array(signs)).mean()
        )

        values.append(statistic)

    return np.mean(
        np.array(values) >= observed-1e-10
    )


tests = []

for method in REAL_METHODS:

    if method == "CURE":
        continue

    baseline = real_data[method]["mean_response_ms"]

    cure = real_data["CURE"]["mean_response_ms"]

    difference = baseline-cure

    tests.append({
        "baseline": method,
        "metric": "mean_response_ms",
        "n_pairs": len(difference),
        "mean_difference_ms": difference.mean(),
        "std_difference_ms": difference.std(ddof=1),
        "cure_wins": int((difference > 0).sum()),
        "cure_losses": int((difference < 0).sum()),
        "p_value": exact_permutation_test(difference)
    })

order = np.argsort([
    r["p_value"] for r in tests
])

previous = 0

for rank, index in enumerate(order):

    adjusted = min(
        1,
        (len(tests)-rank)*tests[index]["p_value"]
    )

    adjusted = max(previous, adjusted)

    tests[index]["p_holm"] = adjusted

    tests[index]["significant"] = int(
        adjusted < 0.05
    )

    previous = adjusted

write_csv(
    OUT/"statistical_tests.csv", tests
)

print("HDFS REPETITIONS VERIFIED: 21")
print("HDFS REQUESTS VERIFIED: 504000")
print("STATISTICAL COMPARISONS:", len(tests))
print("OUTPUT DIRECTORY:", OUT)
print("CURE RESULTS CONSOLIDATED")
