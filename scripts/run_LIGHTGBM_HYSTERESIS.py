import csv
from pathlib import Path

import numpy as np
import lightgbm as lgb

OUT = Path("results/LIGHTGBM_HYSTERESIS")
OUT.mkdir(parents=True, exist_ok=True)

WORKLOADS = {
    "W1": "run_CURE_COMPOSITE.py",
    "W2": "run_CURE_HOLDOUT_V2.py",
    "W3": "run_CURE_W3.py"
}

MARGINS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)

GIB = 2**30
WEIGHT = 0.1
VALIDATION_START = 96
VALIDATION_END = 120
TEST_START = 120


def write_csv(path, rows):

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def load_context(script):

    code = Path("scripts", script).read_text()

    ns = {}

    exec(code.split("models = {}", 1)[0], ns)

    model = lgb.Booster(
        model_file=str(ns["OUT"]/"models"/"point.txt")
    )

    X = ns["X"]

    prediction = np.maximum(
        0,
        model.predict(
            X.reshape(-1, X.shape[-1]),
            num_threads=4
        ).reshape(X.shape[:2])
    )

    assert np.isfinite(prediction).all()

    start = code.index("def execute(")
    end = code.index("METHODS = [", start)

    controller = code[start:end]

    marker = "    direction = np.where("

    assert controller.count(marker) == 1

    controller = controller.replace(
        marker,
        """    gain_down = np.where(
        STORAGE_WEIGHT*(1-HYSTERESIS_MARGIN)-hi/NODES > 1e-10,
        gain_down,
        -np.inf
    )

""" + marker
    )

    ns["HYSTERESIS_MARGIN"] = 0.0

    exec(controller, ns)

    return ns, prediction


def evaluate(w, ns, prediction, margin, start, end):

    ns["HYSTERESIS_MARGIN"] = margin

    ns["STORAGE_WEIGHT"] = WEIGHT
    ns["BUDGET"] = 20*GIB

    sizes = ns["sizes"]
    volumes = ns["volumes"]
    nodes = ns["NODES"]

    N = len(sizes)

    rf = np.full(N, 3, dtype=np.int64)

    remote = 0.0
    migration = 0.0
    storage_sum = 0.0

    changes = 0
    increases = 0
    decreases = 0

    unprofitable = 0
    bad_increases = 0
    bad_decreases = 0

    change_volume = 0.0

    for t in range(start, end):

        old = rf.copy()

        output = ns["execute"](
            old.copy(),
            prediction[t],
            prediction[t]
        )

        if isinstance(output, tuple):
            output = output[0]

        rf = np.asarray(output, dtype=np.int64)

        delta = rf-old

        changed = delta != 0
        added = np.maximum(delta, 0)

        current_change = np.sum(
            sizes*np.abs(delta)
        )

        current_storage = np.sum(sizes*rf)

        assert rf.shape == old.shape
        assert np.all((rf >= 2) & (rf <= 4))
        assert np.all(np.abs(delta) <= 1)
        assert current_change <= ns["BUDGET"]
        assert current_storage <= ns["CAPACITY"]

        if margin == 1.0:
            assert not np.any(delta < 0)

        changes += int(changed.sum())
        increases += int((delta > 0).sum())
        decreases += int((delta < 0).sum())

        remote += np.sum(
            volumes[t]*(1-rf/nodes)
        )

        migration += np.sum(sizes*added)
        storage_sum += current_storage
        change_volume += current_change

        realized_gain = (
            volumes[t]*delta/nodes
            -WEIGHT*sizes*delta
            -sizes*added
        )

        bad = changed & (realized_gain <= 0)

        unprofitable += int(bad.sum())

        bad_increases += int(
            (bad & (delta > 0)).sum()
        )

        bad_decreases += int(
            (bad & (delta < 0)).sum()
        )

    windows = end-start

    requested = volumes[start:end].sum()/GIB

    remote /= GIB
    migration /= GIB
    storage_sum /= GIB

    network = remote+migration
    storage = storage_sum/windows

    reference_network = requested*(1-3/nodes)
    reference_storage = 3*sizes.sum()/GIB

    total_cost = network+WEIGHT*storage_sum

    assert changes == increases+decreases
    assert unprofitable == bad_increases+bad_decreases

    return {
        "workload": w,
        "method": "LightGBM-Hysteresis",
        "margin": margin,
        "requested_gib": requested,
        "remote_gib": remote,
        "migration_gib": migration,
        "network_gib": network,
        "network_gain_vs_rf3_pct":
            100*(1-network/reference_network),
        "storage_gib": storage,
        "storage_saving_vs_rf3_pct":
            100*(1-storage/reference_storage),
        "total_cost": total_cost,
        "changes": changes,
        "increases": increases,
        "decreases": decreases,
        "unprofitable": unprofitable,
        "unprofitable_pct":
            100*unprofitable/changes if changes else 0,
        "bad_increases": bad_increases,
        "bad_decreases": bad_decreases,
        "change_gib": change_volume/GIB
    }


def verify_reference(w, row):

    path = Path("results/CURE_QR_"+w)/"summary.csv"

    with path.open() as f:

        reference = next(
            r for r in csv.DictReader(f)
            if r["method"] in ("LightGBM-Only", "Point")
        )

    for key in (
        "requested_gib",
        "network_gib",
        "storage_gib",
        "total_cost",
        "changes",
        "increases",
        "decreases",
        "unprofitable",
        "bad_increases"
    ):

        actual = float(row[key])
        expected = float(reference[key])

        assert np.isclose(
            actual, expected,
            rtol=1e-9,
            atol=1e-6
        ), (w, key, actual, expected)

    print(
        "LIGHTGBM-ONLY REFERENCE VERIFIED:", w,
        flush=True
    )


validation = []
contexts = {}

for w, script in WORKLOADS.items():

    print(
        "\n========== VALIDATION", w, "==========",
        flush=True
    )

    ns, prediction = load_context(script)

    contexts[w] = (ns, prediction)

    reference_cost = None

    for margin in MARGINS:

        row = evaluate(
            w, ns, prediction, margin,
            VALIDATION_START, VALIDATION_END
        )

        if margin == 0:
            reference_cost = row["total_cost"]

        row["normalized_cost"] = (
            row["total_cost"]/reference_cost
        )

        validation.append(row)

        print(
            w,
            "| Margin:", margin,
            "| Cost:", round(row["total_cost"], 3),
            "| Changes:", row["changes"],
            "| Unprofitable:", row["unprofitable"],
            flush=True
        )

write_csv(OUT/"validation.csv", validation)

selection = []

for margin in MARGINS:

    rows = [
        r for r in validation
        if r["margin"] == margin
    ]

    assert len(rows) == 3

    selection.append({
        "margin": margin,
        "mean_normalized_cost": np.mean([
            r["normalized_cost"] for r in rows
        ]),
        "mean_unprofitable_pct": np.mean([
            r["unprofitable_pct"] for r in rows
        ]),
        "total_changes": sum(
            r["changes"] for r in rows
        ),
        "total_unprofitable": sum(
            r["unprofitable"] for r in rows
        )
    })

best = min(
    [r for r in selection if r["margin"] > 0],
    key=lambda r: (
        r["mean_normalized_cost"],
        r["margin"]
    )
)

selected_margin = best["margin"]

for row in selection:
    row["selected"] = int(
        row["margin"] == selected_margin
    )

write_csv(OUT/"selection.csv", selection)

print(
    "\nSELECTED MARGIN:", selected_margin,
    flush=True
)

print(
    "VALIDATION NORMALIZED COST:",
    best["mean_normalized_cost"],
    flush=True
)

results = []

for w, (ns, prediction) in contexts.items():

    print(
        "\n========== TEST", w, "==========",
        flush=True
    )

    H = len(prediction)

    reference = evaluate(
        w, ns, prediction, 0,
        TEST_START, H
    )

    verify_reference(w, reference)

    result = evaluate(
        w, ns, prediction, selected_margin,
        TEST_START, H
    )

    results.append(result)

    write_csv(OUT/"summary.csv", results)

    print("RESULT:", result, flush=True)

assert len(results) == 3

print("\nLIGHTGBM-HYSTERESIS COMPARISON COMPLETED")
