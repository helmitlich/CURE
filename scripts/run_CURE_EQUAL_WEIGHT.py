import csv
from pathlib import Path

import numpy as np

OUT = Path("results/CURE_EQUAL_WEIGHT")
OUT.mkdir(parents=True, exist_ok=False)

WORKLOADS = ("W1", "W2", "W3")

QR_SOURCE = Path("scripts/run_CURE_QR.py").read_text()

HYSTERESIS_SOURCE = Path(
    "scripts/run_LIGHTGBM_HYSTERESIS.py"
).read_text()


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


def run_qr(weight, destination):

    destination.mkdir(parents=True, exist_ok=True)

    code = replace_once(
        QR_SOURCE,
        '    original = ns["OUT"]',
        '    ns["STORAGE_WEIGHT"] = %s\n'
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
        compile(code, "<equal-weight-qr>", "exec"),
        {"__name__": "__main__"}
    )


def verify_reference(destination):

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

        original = {
            r["method"]: r
            for r in read_csv(
                Path("results/CURE_QR_"+w)/"summary.csv"
            )
        }

        reproduced = {
            r["method"]: r
            for r in read_csv(
                destination/("CURE_QR_"+w)/"summary.csv"
            )
        }

        assert set(original) == set(reproduced)

        for method in original:

            for metric in metrics:

                expected = float(original[method][metric])
                actual = float(reproduced[method][metric])

                assert np.isclose(
                    expected,
                    actual,
                    rtol=1e-9,
                    atol=1e-6
                ), (w, method, metric, expected, actual)

        print(
            "REFERENCE VERIFIED:",
            w, len(original), "methods",
            flush=True
        )


reference_dir = OUT/"reference_01"

run_qr(0.1, reference_dir)

verify_reference(reference_dir)

new_dir = OUT/"equal_weight"

run_qr(1.0, new_dir)

code = replace_once(
    HYSTERESIS_SOURCE,
    'Path("results/LIGHTGBM_HYSTERESIS")',
    'Path(%r)' % str(new_dir/"LIGHTGBM_HYSTERESIS")
)

code = replace_once(
    code,
    "WEIGHT = 0.1",
    "WEIGHT = 1.0"
)

code = replace_once(
    code,
    'Path("results/CURE_QR_"+w)',
    'Path(%r)/("CURE_QR_"+w)' % str(new_dir)
)

print(
    "\n========== HYSTERESIS: EQUAL WEIGHT ==========",
    flush=True
)

exec(
    compile(code, "<equal-weight-hysteresis>", "exec"),
    {"__name__": "__main__"}
)

hysteresis = {
    r["workload"]: r
    for r in read_csv(
        new_dir/"LIGHTGBM_HYSTERESIS"/"summary.csv"
    )
}

METHODS = (
    "Fixed-RF2",
    "Fixed-RF3",
    "Fixed-RF4",
    "Frequency",
    "LightGBM-Only",
    "LightGBM-Hysteresis",
    "QR-Midpoint",
    "CURE"
)

METRICS = (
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
)

summary = []
comparisons = []
diagnostics = []

for w in WORKLOADS:

    data = {
        r["method"]: r
        for r in read_csv(
            new_dir/("CURE_QR_"+w)/"summary.csv"
        )
    }

    data["LightGBM-Hysteresis"] = hysteresis[w]

    assert set(data) == set(METHODS)

    windows = 24 if w == "W3" else 48

    for method in METHODS:

        source = data[method]

        row = {
            "workload": w,
            "method": method,
            "storage_weight": 1.0
        }

        for metric in METRICS:

            row[metric] = float(source[metric])

        row["bad_decreases"] = (
            row["unprofitable"]
            -row["bad_increases"]
        )

        assert np.isclose(
            row["total_cost"],
            row["network_gib"]
            +windows*row["storage_gib"]
        )

        assert np.isclose(
            row["network_gib"],
            row["remote_gib"]+row["migration_gib"]
        )

        assert row["changes"] == (
            row["increases"]+row["decreases"]
        )

        assert row["bad_decreases"] >= 0

        summary.append(row)

        if method == "CURE":
            continue

        comparison = {
            "workload": w,
            "baseline": method
        }

        for metric in (
            "total_cost",
            "network_gib",
            "storage_gib",
            "changes",
            "unprofitable",
            "bad_increases"
        ):

            baseline = float(source[metric])
            cure = float(data["CURE"][metric])

            comparison[metric+"_reduction_pct"] = (
                100*(baseline-cure)/baseline
                if baseline > 0 else ""
            )

        comparisons.append(comparison)

    cure = data["CURE"]
    qr = data["QR-Midpoint"]

    diagnostics.append({
        "workload": w,
        "cure_cost": cure["total_cost"],
        "qr_cost": qr["total_cost"],
        "cure_changes": cure["changes"],
        "qr_changes": qr["changes"],
        "cure_increases": cure["increases"],
        "qr_increases": qr["increases"],
        "cure_unprofitable": cure["unprofitable"],
        "qr_unprofitable": qr["unprofitable"],
        "cure_bad_decreases":
            int(cure["unprofitable"])
            -int(cure["bad_increases"]),
        "qr_bad_decreases":
            int(qr["unprofitable"])
            -int(qr["bad_increases"])
    })

assert len(summary) == 24
assert len(comparisons) == 21

write_csv(OUT/"summary.csv", summary)

write_csv(OUT/"comparisons.csv", comparisons)

write_csv(OUT/"uncertainty_diagnostics.csv", diagnostics)

print("\n========== EQUAL WEIGHT RESULTS ==========")

for row in summary:

    print(
        row["workload"],
        row["method"],
        "| Cost:", round(row["total_cost"], 2),
        "| Network:", round(row["network_gib"], 2),
        "| Storage:", round(row["storage_gib"], 2),
        "| Changes:", int(row["changes"]),
        "| Unprofitable:", int(row["unprofitable"])
    )

print("\nCURE EQUAL WEIGHT EVALUATION COMPLETED")
