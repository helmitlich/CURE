import csv
from pathlib import Path

import numpy as np

OUT = Path("results/CURE_WEIGHT_SENSITIVITY")
OUT.mkdir(parents=True, exist_ok=False)

WEIGHTS = (0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)

WORKLOADS = {
    "W1": 48,
    "W2": 48,
    "W3": 24
}

METHODS = (
    "Fixed-RF2",
    "Fixed-RF3",
    "Fixed-RF4",
    "Frequency",
    "LightGBM-Only",
    "QR-Midpoint",
    "CURE"
)

SOURCE = Path("scripts/run_CURE_QR.py").read_text()


def replace_once(code, old, new):

    assert code.count(old) == 1, old

    return code.replace(old, new, 1)


def read_csv(path):

    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):

    assert rows

    with Path(path).open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def run_weight(weight):

    destination = OUT/("weight_%g" % weight)

    destination.mkdir(parents=True)

    code = replace_once(
        SOURCE,
        '    original = ns["OUT"]',
        '    ns["STORAGE_WEIGHT"] = %r\n'
        '    original = ns["OUT"]' % weight
    )

    code = replace_once(
        code,
        'Path("results/CURE_QR_"+w)',
        'Path(%r)/("CURE_QR_"+w)'
        % str(destination)
    )

    print(
        "\n========== STORAGE WEIGHT:",
        weight, "==========",
        flush=True
    )

    exec(
        compile(code, "<weight-sensitivity>", "exec"),
        {"__name__": "__main__"}
    )

    return destination


def verify_reference(destination, reference):

    metrics = (
        "requested_gib",
        "remote_gib",
        "migration_gib",
        "network_gib",
        "storage_gib",
        "total_cost",
        "changes",
        "increases",
        "decreases",
        "unprofitable",
        "bad_increases",
        "change_gib"
    )

    for w in WORKLOADS:

        expected = {
            r["method"]: r
            for r in read_csv(
                reference/("CURE_QR_"+w)/"summary.csv"
            )
        }

        actual = {
            r["method"]: r
            for r in read_csv(
                destination/("CURE_QR_"+w)/"summary.csv"
            )
        }

        assert set(expected) == set(actual)

        for method in expected:

            for metric in metrics:

                a = float(actual[method][metric])
                b = float(expected[method][metric])

                assert np.isclose(
                    a, b,
                    rtol=1e-9,
                    atol=1e-6
                ), (w, method, metric, a, b)

        print(
            "REFERENCE VERIFIED:", w,
            flush=True
        )


def reduction(baseline, proposed):

    if baseline == 0:
        return ""

    return 100*(baseline-proposed)/baseline


summary = []
comparisons = []
cure_only = []

for weight in WEIGHTS:

    destination = run_weight(weight)

    if weight == 0.1:

        verify_reference(
            destination,
            Path("results")
        )

    if weight == 1.0:

        verify_reference(
            destination,
            Path(
                "results/CURE_EQUAL_WEIGHT/equal_weight"
            )
        )

    for w, windows in WORKLOADS.items():

        data = {
            r["method"]: r
            for r in read_csv(
                destination/("CURE_QR_"+w)/"summary.csv"
            )
        }

        assert set(data) == set(METHODS)

        current = {}

        for method in METHODS:

            source = data[method]

            row = {
                "workload": w,
                "method": method,
                "storage_weight": weight,
                "test_windows": windows
            }

            for key in (
                "requested_gib",
                "remote_gib",
                "migration_gib",
                "network_gib",
                "network_gain_vs_rf3_pct",
                "storage_gib",
                "storage_saving_vs_rf3_pct",
                "changes",
                "increases",
                "decreases",
                "unprofitable",
                "unprofitable_pct",
                "bad_increases",
                "change_gib"
            ):

                row[key] = float(source[key])

            row["bad_decreases"] = (
                row["unprofitable"]
                -row["bad_increases"]
            )

            network = row["network_gib"]
            storage = row["storage_gib"]*windows

            row["policy_cost"] = (
                network+weight*storage
            )

            row["common_cost_w01"] = (
                network+0.1*storage
            )

            row["common_cost_w1"] = (
                network+storage
            )

            assert np.isclose(
                row["policy_cost"],
                float(source["total_cost"])
            )

            assert np.isclose(
                network,
                row["remote_gib"]+row["migration_gib"]
            )

            assert row["changes"] == (
                row["increases"]+row["decreases"]
            )

            assert row["bad_decreases"] >= 0

            summary.append(row)

            current[method] = row

            if method == "CURE":
                cure_only.append(row)

        cure = current["CURE"]

        for baseline in METHODS:

            if baseline == "CURE":
                continue

            other = current[baseline]

            comparison = {
                "workload": w,
                "storage_weight": weight,
                "baseline": baseline
            }

            for metric in (
                "policy_cost",
                "network_gib",
                "storage_gib",
                "migration_gib",
                "changes",
                "unprofitable",
                "bad_increases",
                "bad_decreases"
            ):

                comparison[metric+"_baseline"] = other[metric]
                comparison[metric+"_cure"] = cure[metric]

                comparison[metric+"_reduction_pct"] = (
                    reduction(
                        other[metric], cure[metric]
                    )
                )

            comparisons.append(comparison)

    write_csv(OUT/"summary.csv", summary)

    write_csv(OUT/"comparisons.csv", comparisons)

    write_csv(OUT/"cure_only.csv", cure_only)


assert len(summary) == 147
assert len(comparisons) == 126
assert len(cure_only) == 21

qr_comparisons = [
    r for r in comparisons
    if r["baseline"] == "QR-Midpoint"
]

assert len(qr_comparisons) == 21

write_csv(
    OUT/"cure_vs_qr.csv",
    qr_comparisons
)

print("\n========== CURE WEIGHT SENSITIVITY ==========")

for row in cure_only:

    print(
        row["workload"],
        "| Weight:", row["storage_weight"],
        "| Network:", round(row["network_gib"], 2),
        "| Storage:", round(row["storage_gib"], 2),
        "| Changes:", int(row["changes"]),
        "| Unprofitable:", int(row["unprofitable"]),
        "| Bad removals:", int(row["bad_decreases"]),
        "| Common cost:", round(row["common_cost_w1"], 2)
    )

print("\n========== CURE VS QR-MIDPOINT ==========")

for row in qr_comparisons:

    print(
        row["workload"],
        "| Weight:", row["storage_weight"],
        "| QR bad removals:", int(row["bad_decreases_baseline"]),
        "| CURE bad removals:", int(row["bad_decreases_cure"]),
        "| Reduction:", row["bad_decreases_reduction_pct"]
    )

print("\n147 CONFIGURATIONS VERIFIED")
print("CURE WEIGHT SENSITIVITY COMPLETED")
