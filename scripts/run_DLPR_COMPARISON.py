import csv
from pathlib import Path

import numpy as np

context = {}

code = Path("scripts/run_CURE_SENSITIVITY.py").read_text()

exec(
    code.split("for w, script in WORKLOADS.items():", 1)[0],
    context
)

OUT = Path("results/DLPR_COMPARISON")
OUT.mkdir(parents=True, exist_ok=True)

HISTORY = 6
BATCH = 2048
EPOCHS = 100
PATIENCE = 10
LR = 0.001
SEED = 42

results = []


def forward(X, p):

    W1, b1, W2, b2, W3, b3 = p

    h1 = np.maximum(0, X @ W1+b1)
    h2 = np.maximum(0, h1 @ W2+b2)

    y = h2 @ W3+b3

    return h1, h2, y


def train(Xtr, ytr, Xva, yva):

    rng = np.random.default_rng(SEED)

    p = [
        rng.normal(
            0, np.sqrt(2/HISTORY), (HISTORY, 32)
        ).astype(np.float32),

        np.zeros(32, dtype=np.float32),

        rng.normal(
            0, np.sqrt(2/32), (32, 16)
        ).astype(np.float32),

        np.zeros(16, dtype=np.float32),

        rng.normal(
            0, np.sqrt(1/16), (16, 1)
        ).astype(np.float32),

        np.zeros(1, dtype=np.float32)
    ]

    moments = [np.zeros_like(x) for x in p]
    variances = [np.zeros_like(x) for x in p]

    best_loss = np.inf
    best_model = None
    best_epoch = 0

    step = 0

    for epoch in range(1, EPOCHS+1):

        indices = rng.permutation(len(Xtr))

        for start in range(0, len(indices), BATCH):

            ids = indices[start:start+BATCH]

            X = Xtr[ids]
            y = ytr[ids]

            h1, h2, output = forward(X, p)

            g3 = 2*(output-y)/len(ids)
            g2 = (g3 @ p[4].T)*(h2 > 0)
            g1 = (g2 @ p[2].T)*(h1 > 0)

            gradients = [
                X.T @ g1,
                g1.sum(axis=0),
                h1.T @ g2,
                g2.sum(axis=0),
                h2.T @ g3,
                g3.sum(axis=0)
            ]

            step += 1

            for j, g in enumerate(gradients):

                moments[j] = 0.9*moments[j]+0.1*g

                variances[j] = (
                    0.999*variances[j]+0.001*g*g
                )

                mh = moments[j]/(1-0.9**step)
                vh = variances[j]/(1-0.999**step)

                p[j] -= LR*mh/(np.sqrt(vh)+1e-8)

        prediction = forward(Xva, p)[2]

        loss = float(
            np.mean((prediction-yva)**2)
        )

        assert np.isfinite(loss)

        if loss < best_loss:

            best_loss = loss
            best_epoch = epoch
            best_model = [x.copy() for x in p]

        if epoch == 1 or epoch % 10 == 0:

            print(
                "Epoch:", epoch,
                "| Validation MSE:", round(loss, 8),
                flush=True
            )

        if epoch-best_epoch >= PATIENCE:
            break

    print(
        "Best epoch:", best_epoch,
        "| Validation MSE:", best_loss,
        flush=True
    )

    return best_model


def popularity(prediction):

    _, inverse, counts = np.unique(
        prediction,
        return_inverse=True,
        return_counts=True
    )

    starts = np.cumsum(counts)-counts

    ranks = starts+(counts-1)/2

    if len(prediction) == 1:
        return np.ones(1)

    return ranks[inverse]/(len(prediction)-1)


def execute_dlpr(rf, prediction, unused):

    sizes = ns["sizes"]
    capacity = ns["CAPACITY"]
    budget = ns["BUDGET"]

    used = int(np.sum(sizes*rf))

    utilization = used/capacity

    ranks = popularity(prediction)

    target_continuous = (
        2+2*ranks*(1-utilization)
    )

    target = np.clip(
        np.floor(target_continuous+0.5),
        2, 4
    ).astype(np.int64)

    delta = np.sign(target-rf)

    priority = np.abs(target_continuous-rf)

    candidates = np.argsort(
        -priority, kind="stable"
    )

    new_rf = rf.copy()

    for i in candidates:

        change = int(delta[i])

        if change == 0:
            continue

        size = int(sizes[i])

        if size > budget:
            continue

        if used+change*size > capacity:
            continue

        new_rf[i] += change

        budget -= size
        used += change*size

    return new_rf


for w, script in context["WORKLOADS"].items():

    print("\n==========", w, "==========", flush=True)

    ns, models = context["load_context"](script, 1)

    counts = ns["counts"]

    H, N = counts.shape

    log_counts = np.log1p(counts).astype(np.float32)

    def dataset(start, end):

        features = np.stack([
            log_counts[start-lag:end-lag]
            for lag in range(HISTORY, 0, -1)
        ], axis=-1)

        X = features.reshape(-1, HISTORY)

        y = log_counts[start:end].reshape(-1, 1)

        return X, y

    Xtr, ytr = dataset(24, 72)
    Xva, yva = dataset(72, 96)
    Xte, yte = dataset(120, H)

    print(
        "Training samples:", len(Xtr),
        "| Validation samples:", len(Xva),
        "| Test samples:", len(Xte),
        flush=True
    )

    model = train(Xtr, ytr, Xva, yva)

    np.savez(
        OUT/("DLPR_"+w+"_model.npz"),
        *model
    )

    test_log_prediction = forward(Xte, model)[2]

    prediction = np.zeros((H, N), dtype=np.float64)

    prediction[120:] = np.expm1(
        np.maximum(0, test_log_prediction)
    ).reshape(H-120, N)

    assert np.isfinite(prediction).all()

    ns["execute"] = execute_dlpr

    row = context["evaluate"](
        w, ns,
        prediction, prediction,
        "Method", "DLPR"
    )

    keys = [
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

    result = {
        "workload": w,
        "method": "DLPR"
    }

    result.update({
        key: row[key] for key in keys
    })

    results.append(result)

    with (OUT/"summary.csv").open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )

        writer.writeheader()
        writer.writerows(results)

    del ns, models, counts, log_counts
    del Xtr, ytr, Xva, yva, Xte, yte
    del prediction, model

print("\nDLPR COMPARISON COMPLETED")
