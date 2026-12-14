import csv
from pathlib import Path

import numpy as np

OUT = Path("results/DRFC_COMPARISON")
OUT.mkdir(parents=True, exist_ok=True)

WORKLOADS = {
    "W1": "datasets/IBM/composite_v2",
    "W2": "datasets/IBM/composite_holdout_v2",
    "W3": "datasets/IBM/composite_w3"
}

GIB = 2**30
NODES = 10
RF_MIN = 2
RF_MAX = 4
INITIAL_RF = 3
CAPACITY = 2500*GIB
BUDGET = 20*GIB
STORAGE_WEIGHT = 0.1
TEST_START = 120
SEED = 42

results = []


def unique_nodes(counts, rng):

    remaining = counts.astype(np.int64).copy()

    distinct = np.zeros(len(counts), dtype=np.int64)

    for node in range(NODES-1):

        assigned = rng.binomial(
            remaining,
            1.0/(NODES-node)
        )

        distinct += assigned > 0

        remaining -= assigned

    distinct += remaining > 0

    assert np.all(distinct <= NODES)
    assert np.all(distinct <= counts)
    assert np.all(distinct[counts == 0] == 0)
    assert np.all(distinct[counts > 0] >= 1)

    return distinct


def execute_drfc(rf, counts, accessed_nodes, sizes):

    ratio = accessed_nodes/NODES

    weights = np.select(
        [
            ratio >= 0.75,
            ratio >= 0.50,
            ratio >= 0.25
        ],
        [4, 3, 2],
        default=1
    )

    popularity = (
        counts.astype(np.float64)
        * accessed_nodes
        * weights
        / rf
    )

    threshold = popularity.mean()/NODES

    hot = (
        (popularity >= threshold)
        & (weights >= 3)
    )

    warm = (
        ((popularity >= threshold) & (weights <= 2))
        | ((popularity < threshold) & (weights >= 3))
    )

    cold = (
        (popularity < threshold)
        & (weights <= 2)
    )

    assert np.all(hot | warm | cold)

    raw_target = (
        rf.astype(np.float64)
        * accessed_nodes
        / NODES
    )

    target = np.floor(
        raw_target+0.5
    ).astype(np.int64)

    target[cold] = 1

    target = np.clip(
        target, RF_MIN, RF_MAX
    )

    assert np.all(target <= rf)

    direction = np.sign(target-rf)

    candidates = np.argsort(
        popularity,
        kind="stable"
    )

    new_rf = rf.copy()

    budget = BUDGET

    used = int(np.sum(sizes*rf))

    for i in candidates:

        change = int(direction[i])

        if change == 0:
            continue

        size = int(sizes[i])

        if size > budget:
            continue

        if used+change*size > CAPACITY:
            continue

        new_rf[i] += change

        budget -= size

        used += change*size

    return new_rf


for w, source in WORKLOADS.items():

    print(
        "\n==========", w, "==========",
        flush=True
    )

    rng = np.random.default_rng(SEED)

    with np.load(
        Path(source)/"workload_h60.npz"
    ) as data:

        counts = data["counts"]
        volumes = data["volumes"]
        sizes = data["size_bytes"]

    H, N = counts.shape

    assert counts.shape == volumes.shape
    assert len(sizes) == N
    assert N == 10000
    assert H > TEST_START

    rf = np.full(
        N, INITIAL_RF, dtype=np.int64
    )

    remote = 0.0
    migration = 0.0
    storage_sum = 0.0

    changes = 0
    increases = 0
    decreases = 0
    unprofitable = 0
    bad_increases = 0
    change_volume = 0.0

    hourly = []

    for t in range(TEST_START, H):

        previous_counts = counts[t-1]

        accessed_nodes = unique_nodes(
            previous_counts, rng
        )

        old = rf.copy()

        rf = execute_drfc(
            old,
            previous_counts,
            accessed_nodes,
            sizes
        )

        delta = rf-old

        assert np.all(rf >= RF_MIN)
        assert np.all(rf <= RF_MAX)
        assert np.all(np.abs(delta) <= 1)

        changed = delta != 0

        added = np.maximum(delta, 0)

        current_change = np.sum(
            sizes*np.abs(delta)
        )

        current_storage = np.sum(
            sizes*rf
        )

        assert current_change <= BUDGET
        assert current_storage <= CAPACITY

        current_remote = np.sum(
            volumes[t]*(1-rf/NODES)
        )

        current_migration = np.sum(
            sizes*added
        )

        realized_gain = (
            volumes[t]*delta/NODES
            - STORAGE_WEIGHT*sizes*delta
            - sizes*added
        )

        current_bad = int(
            (changed & (realized_gain <= 0)).sum()
        )

        current_bad_up = int(
            ((delta > 0) & (realized_gain <= 0)).sum()
        )

        remote += current_remote
        migration += current_migration
        storage_sum += current_storage

        changes += int(changed.sum())
        increases += int((delta > 0).sum())
        decreases += int((delta < 0).sum())

        unprofitable += current_bad
        bad_increases += current_bad_up

        change_volume += current_change

        hourly.append({
            "hour": t,
            "requested_gib": volumes[t].sum()/GIB,
            "remote_gib": current_remote/GIB,
            "migration_gib": current_migration/GIB,
            "storage_gib": current_storage/GIB,
            "changes": int(changed.sum()),
            "increases": int((delta > 0).sum()),
            "decreases": int((delta < 0).sum()),
            "unprofitable": current_bad,
            "rf2": int((rf == 2).sum()),
            "rf3": int((rf == 3).sum()),
            "rf4": int((rf == 4).sum())
        })

        print(
            w,
            "| Hour:", t,
            "| Changes:", int(changed.sum()),
            "| Storage GiB:", round(current_storage/GIB, 2),
            "| RF2:", int((rf == 2).sum()),
            "| RF3:", int((rf == 3).sum()),
            flush=True
        )

    windows = H-TEST_START

    requested = volumes[TEST_START:].sum()/GIB

    remote /= GIB
    migration /= GIB
    storage_sum /= GIB

    network = remote+migration
    storage = storage_sum/windows

    reference_network = requested*(1-3/NODES)

    reference_storage = 3*sizes.sum()/GIB

    row = {
        "workload": w,
        "method": "DRFC",
        "requested_gib": requested,
        "remote_gib": remote,
        "migration_gib": migration,
        "network_gib": network,
        "network_gain_vs_rf3_pct":
            100*(1-network/reference_network),
        "storage_gib": storage,
        "storage_saving_vs_rf3_pct":
            100*(1-storage/reference_storage),
        "total_cost":
            network+STORAGE_WEIGHT*storage_sum,
        "changes": changes,
        "increases": increases,
        "decreases": decreases,
        "unprofitable": unprofitable,
        "unprofitable_pct":
            100*unprofitable/changes if changes else 0,
        "bad_increases": bad_increases,
        "change_gib": change_volume/GIB
    }

    with (
        Path("results/CURE_QR_"+w)/"summary.csv"
    ).open() as f:

        reference = next(
            r for r in csv.DictReader(f)
            if r["method"] == "CURE"
        )

    assert np.isclose(
        requested,
        float(reference["requested_gib"])
    )

    assert increases == 0
    assert migration == 0

    results.append(row)

    with (OUT/(w+"_hourly.csv")).open(
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(hourly[0])
        )

        writer.writeheader()
        writer.writerows(hourly)

    with (OUT/"summary.csv").open(
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )

        writer.writeheader()
        writer.writerows(results)

    print("RESULT:", row, flush=True)

assert len(results) == 3

print("\nDRFC COMPARISON COMPLETED")
