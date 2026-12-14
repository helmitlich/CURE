import csv
import math
import gzip
from pathlib import Path

import numpy as np
import lightgbm as lgb

SOURCE = Path("datasets/IBM/composite_holdout_v2")
OUT = Path("results/CURE_H4_W2")

OUT.mkdir(parents=True, exist_ok=True)
(OUT/"models").mkdir(exist_ok=True)

NODES = 10
FORECAST_HORIZON = 4
ALPHA = 0.10
STORAGE_WEIGHT = 0.1
GIB = 2**30

CAPACITY = 2500*GIB
BUDGET = 20*GIB

with np.load(SOURCE/"workload_h60.npz") as f:

    counts = f["counts"].astype(np.int64)
    volumes = f["volumes"].astype(np.int64)
    sizes = f["size_bytes"].astype(np.int64)

H, N = counts.shape

assert H == 168
assert N == 10000
assert volumes.shape == counts.shape
assert sizes.sum() == 625*GIB
assert np.all(volumes >= 0)

demand = volumes/sizes[None, :]

target = np.full_like(demand, np.nan)

for t in range(H-FORECAST_HORIZON+1):
    target[t] = demand[t:t+FORECAST_HORIZON].sum(axis=0)


FEATURES = [
    "lag1", "lag2", "lag3",
    "mean3", "mean6", "std6",
    "trend", "since_last_read",
    "size_bytes"
]

X = np.zeros(
    (H, N, len(FEATURES)),
    dtype=np.float32
)

last = np.full(N, -1, dtype=np.int32)

for t in range(H):

    if t >= 6:

        lag = demand[t-6:t]

        X[t, :, 0] = lag[-1]
        X[t, :, 1] = lag[-2]
        X[t, :, 2] = lag[-3]
        X[t, :, 3] = lag[-3:].mean(axis=0)
        X[t, :, 4] = lag.mean(axis=0)
        X[t, :, 5] = lag.std(axis=0)
        X[t, :, 6] = lag[-1]-lag[-2]
        X[t, :, 7] = np.where(
            last >= 0, t-last, -1
        )
        X[t, :, 8] = sizes

    last[counts[t] > 0] = t


def dataset(start, end):

    return (
        X[start:end-FORECAST_HORIZON+1].reshape(-1, len(FEATURES)),
        target[start:end-FORECAST_HORIZON+1].reshape(-1)
    )


Xtr, ytr = dataset(24, 72)
Xva, yva = dataset(72, 96)

print("Training samples:", len(ytr), flush=True)
print("Validation samples:", len(yva), flush=True)

models = {}

for name, alpha in (
    ("point", None),
    ("q05", 0.05),
    ("q95", 0.95)
):

    params = {
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "num_threads": 4,
        "seed": 42,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1
    }

    if alpha is None:

        params["objective"] = "regression"
        params["metric"] = "l2"

    else:

        params["objective"] = "quantile"
        params["metric"] = "quantile"
        params["alpha"] = alpha

    train = lgb.Dataset(
        Xtr, label=ytr,
        feature_name=FEATURES
    )

    valid = lgb.Dataset(
        Xva, label=yva,
        reference=train
    )

    model = lgb.train(
        params,
        train,
        num_boost_round=500,
        valid_sets=[valid],
        callbacks=[
            lgb.early_stopping(
                30, verbose=False
            )
        ]
    )

    model.save_model(
        str(OUT/"models"/(name+".txt"))
    )

    models[name] = model

    print(
        "MODEL:", name,
        "| Iterations:", model.best_iteration,
        "| Score:", model.best_score,
        flush=True
    )


def predict(model):

    result = model.predict(
        X.reshape(-1, len(FEATURES)),
        num_threads=4
    ).reshape(H, N)

    assert np.isfinite(result).all()

    return result


point = np.maximum(0, predict(models["point"]))

q05 = predict(models["q05"])
q95 = predict(models["q95"])

lower = np.maximum(0, np.minimum(q05, q95))
upper = np.maximum(0, np.maximum(q05, q95))


def groups(hi):

    return np.where(
        hi <= 0, 0,
        np.where(
            hi < NODES*STORAGE_WEIGHT*FORECAST_HORIZON, 1,
            np.where(
                hi < NODES*(1+STORAGE_WEIGHT*FORECAST_HORIZON),
                2, 3
            )
        )
    )


def conformal(scores):

    scores = np.asarray(scores)

    k = math.ceil(
        (len(scores)+1)*(1-ALPHA/2)
    )

    if k > len(scores):
        return None

    return float(
        np.partition(scores, k-1)[k-1]
    )


cal = slice(96, 120-FORECAST_HORIZON+1)

lower_error = lower[cal]-target[cal]
upper_error = target[cal]-upper[cal]

global_lo = conformal(lower_error.ravel())
global_hi = conformal(upper_error.ravel())

cal_groups = groups(upper[cal])

cure_lower = lower.copy()
cure_upper = upper.copy()

all_groups = groups(upper)

for group in range(4):

    mask = cal_groups == group

    qlo = conformal(lower_error[mask])
    qhi = conformal(upper_error[mask])

    fallback = qlo is None or qhi is None

    if fallback:
        qlo, qhi = global_lo, global_hi

    mask_all = all_groups == group

    cure_lower[mask_all] = np.maximum(
        0, lower[mask_all]-qlo
    )

    cure_upper[mask_all] = np.maximum(
        cure_lower[mask_all],
        upper[mask_all]+qhi
    )

    print(
        "CQR GROUP:", group,
        "| Samples:", int(mask.sum()),
        "| Lower correction:", qlo,
        "| Upper correction:", qhi,
        "| Fallback:", fallback,
        flush=True
    )


def prediction_metrics(name, lo, hi):

    y = target[120:H-FORECAST_HORIZON+1]

    lo = lo[120:H-FORECAST_HORIZON+1]
    hi = hi[120:H-FORECAST_HORIZON+1]

    tol = 0.5/sizes[None, :]
    covered = (lo-tol <= y) & (y <= hi+tol)

    positive = y > 0

    score = (
        hi-lo
        + 2/ALPHA*np.maximum(lo-y, 0)
        + 2/ALPHA*np.maximum(y-hi, 0)
    )

    return {
        "method": name,
        "coverage_pct": 100*covered.mean(),
        "positive_coverage_pct": (
            100*covered[positive].mean()
        ),
        "mean_width": (hi-lo).mean(),
        "interval_score": score.mean()
    }


prediction_rows = [
    prediction_metrics("QR", lower, upper),
    prediction_metrics(
        "CURE", cure_lower, cure_upper
    )
]


def execute(rf, lo, hi):

    mean = (lo+hi)/2

    gain_up = (
        mean/NODES-STORAGE_WEIGHT*FORECAST_HORIZON-1
    )

    gain_down = (
        STORAGE_WEIGHT*FORECAST_HORIZON-mean/NODES
    )

    gain_up = np.where(
        rf < 4, gain_up, -np.inf
    )

    gain_down = np.where(
        rf > 2, gain_down, -np.inf
    )

    direction = np.where(
        gain_up > gain_down, 1, -1
    )

    gain = np.maximum(gain_up, gain_down)

    order = np.argsort(
        -gain, kind="stable"
    )

    used = int(np.dot(rf, sizes))
    consumed = 0

    new_rf = rf.copy()

    for i in order:

        if gain[i] <= 1e-10:
            break

        size = int(sizes[i])

        if consumed+size > BUDGET:
            continue

        delta = int(direction[i])

        if used+delta*size > CAPACITY:
            continue

        new_rf[i] += delta
        used += delta*size
        consumed += size

    assert new_rf.min() >= 2
    assert new_rf.max() <= 4
    assert consumed <= BUDGET
    assert used <= CAPACITY

    return new_rf


METHODS = [
    "Fixed-RF2",
    "Fixed-RF3",
    "Fixed-RF4",
    "Frequency",
    "Point",
    "QR",
    "CURE"
]

reference = (
    volumes[120:168].sum()
    * (1-3/NODES)
)/GIB

requested = volumes[120:168].sum()/GIB

results = []

with gzip.open(
    OUT/"actions.csv.gz", "wt"
) as action_file:

    actions = csv.writer(action_file)

    actions.writerow([
        "method", "hour", "file_index",
        "old_rf", "new_rf"
    ])

    for method in METHODS:

        initial = (
            int(method[-1])
            if method.startswith("Fixed")
            else 3
        )

        rf = np.full(
            N, initial, dtype=np.int64
        )

        remote = 0.0
        migration = 0.0
        storage = 0.0
        changes = 0
        increases = 0
        decreases = 0
        unprofitable = 0
        change_volume = 0
        evaluated_up4 = 0
        bad_up4 = 0
        loss_up4 = 0.0

        for t in range(120, 168):

            old = rf.copy()

            if method == "Frequency":

                recent = demand[t-FORECAST_HORIZON:t].sum(axis=0)

                rf = execute(old, recent, recent)

            elif method == "Point":

                rf = execute(old, point[t], point[t])

            elif method == "QR":

                rf = execute(old, lower[t], upper[t])

            elif method == "CURE":

                rf = execute(
                    old,
                    cure_lower[t],
                    cure_upper[t]
                )

            delta = rf-old

            changed = delta != 0

            added = np.maximum(delta, 0)

            removed = np.maximum(-delta, 0)

            migration += np.dot(added, sizes)

            remote += np.sum(
                volumes[t]*(1-rf/NODES)
            )

            storage += np.dot(rf, sizes)

            changes += int(changed.sum())
            increases += int(added.sum())
            decreases += int(removed.sum())

            change_volume += np.dot(
                np.abs(delta), sizes
            )

            realized_gain = (
                volumes[t]*delta/NODES
                - STORAGE_WEIGHT*sizes*delta
                - sizes*added
            )

            unprofitable += int(
                np.count_nonzero(
                    changed & (realized_gain <= 0)
                )
            )

            if t+FORECAST_HORIZON <= H:

                future_volume = volumes[
                    t:t+FORECAST_HORIZON
                ].sum(axis=0)

                gain4 = (
                    future_volume/NODES
                    - STORAGE_WEIGHT*FORECAST_HORIZON*sizes
                    - sizes
                )

                up_mask = added > 0
                bad_mask = up_mask & (gain4 <= 0)

                evaluated_up4 += int(up_mask.sum())
                bad_up4 += int(bad_mask.sum())

                loss_up4 += np.maximum(
                    -gain4[bad_mask], 0
                ).sum()/GIB

            for i in np.flatnonzero(changed):

                actions.writerow([
                    method, t, i,
                    old[i], rf[i]
                ])

        network = (remote+migration)/GIB

        avg_storage = storage/(48*GIB)

        row = {
            "method": method,
            "requested_gib": requested,
            "remote_gib": remote/GIB,
            "migration_gib": migration/GIB,
            "network_gib": network,
            "network_gain_vs_rf3_pct": (
                100*(reference-network)/reference
            ),
            "storage_gib": avg_storage,
            "storage_saving_vs_rf3_pct": (
                100*(1875-avg_storage)/1875
            ),
            "total_cost": (
                network
                + STORAGE_WEIGHT*storage/GIB
            ),
            "changes": changes,
            "increases": increases,
            "decreases": decreases,
            "unprofitable": unprofitable,
            "unprofitable_pct": (
                100*unprofitable/max(1, changes)
            ),
            "change_gib": change_volume/GIB,
            "evaluated_increases_h4": evaluated_up4,
            "bad_increases_h4": bad_up4,
            "bad_increase_pct_h4": (
                100*bad_up4/evaluated_up4
                if evaluated_up4 else None
            ),
            "bad_increase_cost_h4": loss_up4
        }

        results.append(row)

        print(
            method,
            "| Network gain:",
            round(row["network_gain_vs_rf3_pct"], 3),
            "| Storage:",
            round(avg_storage, 3),
            "| Changes:", changes,
            "| Unprofitable:", unprofitable,
            "| Cost:", round(row["total_cost"], 3),
            flush=True
        )


for filename, rows in (
    ("prediction.csv", prediction_rows),
    ("summary.csv", results)
):

    with (OUT/filename).open(
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

print("CURE COMPOSITE COMPLETED")
