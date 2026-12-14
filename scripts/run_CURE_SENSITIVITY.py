import csv
from pathlib import Path

import numpy as np
import lightgbm as lgb

OUT = Path("results/CURE_SENSITIVITY")
OUT.mkdir(parents=True, exist_ok=True)

GIB = 2**30
REFERENCE_WEIGHT = 0.1

WORKLOADS = {
    "W1": "run_CURE_COMPOSITE.py",
    "W2": "run_CURE_HOLDOUT_V2.py",
    "W3": "run_CURE_W3.py"
}

results = []


def save_results():
    with (OUT/"summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )
        writer.writeheader()
        writer.writerows(results)


def load_context(script, horizon):

    code = Path("scripts", script).read_text()

    ns = {}

    exec(code.split("models = {}", 1)[0], ns)

    model_dir = ns["OUT"]/"models"

    models = {
        name: lgb.Booster(
            model_file=str(model_dir/(name+".txt"))
        )
        for name in ("q05", "q95")
    }

    start = code.index("def execute(")
    end = code.index("METHODS = [", start)

    controller = code[start:end]

    marker = "    direction = np.where("

    assert controller.count(marker) == 1

    controller = controller.replace(
        marker,
        """    gain_down = np.where(
        STORAGE_WEIGHT*%d-hi/NODES > 1e-10,
        gain_down,
        -np.inf
    )

""" % horizon + marker
    )

    exec(controller, ns)

    return ns, models


def predict(ns, model):

    X = ns["X"]

    return model.predict(
        X.reshape(-1, X.shape[-1]),
        num_threads=4
    ).reshape(X.shape[:2])


def bounds(ns, lower_model, upper_model):

    qlo = predict(ns, lower_model)
    qhi = predict(ns, upper_model)

    lower = np.maximum(0, np.minimum(qlo, qhi))
    upper = np.maximum(0, np.maximum(qlo, qhi))

    assert np.isfinite(lower).all()
    assert np.isfinite(upper).all()

    return lower, upper


def train_quantile(ns, base_model, alpha, path):

    if path.exists():

        print("LOADING:", path, flush=True)

        return lgb.Booster(model_file=str(path))

    params = {
        "objective": "quantile",
        "metric": "quantile",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "num_threads": 4,
        "seed": 42,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1
    }

    params.update(base_model.params)

    for key in (
        "num_iterations",
        "num_iteration",
        "num_boost_round",
        "num_round",
        "num_rounds",
        "n_estimators",
        "max_iter",
        "early_stopping_round",
        "early_stopping_rounds",
        "early_stopping"
    ):
        params.pop(key, None)

    params.update({
        "objective": "quantile",
        "metric": "quantile",
        "alpha": alpha,
        "num_threads": 4,
        "verbosity": -1
    })

    print("TRAINING:", path, "| Alpha:", alpha, flush=True)

    train = lgb.Dataset(
        ns["Xtr"], label=ns["ytr"]
    )

    valid = lgb.Dataset(
        ns["Xva"], label=ns["yva"],
        reference=train
    )

    model = lgb.train(
        params,
        train,
        num_boost_round=500,
        valid_sets=[valid],
        callbacks=[
            lgb.early_stopping(30, verbose=False),
            lgb.log_evaluation(0)
        ]
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    model.save_model(str(path))

    print(
        "TRAINED:", path,
        "| Iterations:", model.best_iteration,
        flush=True
    )

    return model


def evaluate(w, ns, lo, hi, parameter, value,
             budget=20, weight=0.1,
             horizon=1, coverage=0.90):

    ns["BUDGET"] = budget*GIB
    ns["STORAGE_WEIGHT"] = weight

    sizes = ns["sizes"]
    volumes = ns["volumes"]
    nodes = ns["NODES"]

    H, N = volumes.shape

    rf = np.full(N, 3, dtype=np.int64)

    remote = 0.0
    migration = 0.0
    storage_sum = 0.0

    changes = 0
    increases = 0
    decreases = 0
    unprofitable = 0
    unprofitable_policy = 0
    bad_increases = 0
    change_volume = 0.0

    for t in range(120, H):

        old = rf.copy()

        output = ns["execute"](
            old.copy(), lo[t], hi[t]
        )

        if isinstance(output, tuple):
            output = output[0]

        rf = np.asarray(output, dtype=np.int64)

        assert rf.shape == old.shape
        assert np.all((rf >= 2) & (rf <= 4))

        delta = rf-old

        assert np.all(np.abs(delta) <= 1)

        changed = delta != 0
        added = np.maximum(delta, 0)

        current_change = np.sum(
            sizes*np.abs(delta)
        )

        assert current_change <= budget*GIB
        assert np.sum(sizes*rf) <= ns["CAPACITY"]

        change_volume += current_change

        changes += int(changed.sum())
        increases += int((delta > 0).sum())
        decreases += int((delta < 0).sum())

        remote += np.sum(
            volumes[t]*(1-rf/nodes)
        )

        migration += np.sum(sizes*added)
        storage_sum += np.sum(sizes*rf)

        realized_gain = (
            volumes[t]*delta/nodes
            - REFERENCE_WEIGHT*sizes*delta
            - sizes*added
        )

        policy_gain = (
            volumes[t]*delta/nodes
            - weight*sizes*delta
            - sizes*added
        )

        unprofitable += int(
            (changed & (realized_gain <= 0)).sum()
        )

        unprofitable_policy += int(
            (changed & (policy_gain <= 0)).sum()
        )

        bad_increases += int(
            ((delta > 0) & (realized_gain <= 0)).sum()
        )

    windows = H-120

    requested = volumes[120:].sum()/GIB

    remote /= GIB
    migration /= GIB
    storage_sum /= GIB

    network = remote+migration
    storage = storage_sum/windows

    reference_network = requested*(1-3/nodes)
    reference_storage = 3*sizes.sum()/GIB

    total_cost = (
        network+REFERENCE_WEIGHT*storage_sum
    )

    policy_cost = network+weight*storage_sum

    end = H-horizon+1

    target = (
        ns["target"] if horizon > 1
        else ns["demand"]
    )

    y = target[120:end]

    lower = lo[120:end]
    upper = hi[120:end]

    tolerance = 0.5/sizes[None, :]

    covered = (
        (y >= lower-tolerance)
        & (y <= upper+tolerance)
    )

    positive = y > 0

    row = {
        "workload": w,
        "parameter": parameter,
        "value": value,
        "budget_gib": budget,
        "storage_weight": weight,
        "horizon": horizon,
        "nominal_coverage_pct": 100*coverage,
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
        "policy_cost": policy_cost,
        "changes": changes,
        "increases": increases,
        "decreases": decreases,
        "unprofitable": unprofitable,
        "unprofitable_at_policy_weight":
            unprofitable_policy,
        "unprofitable_pct":
            100*unprofitable/changes if changes else 0,
        "bad_increases": bad_increases,
        "change_gib": change_volume/GIB,
        "coverage_pct": 100*covered.mean(),
        "positive_coverage_pct":
            100*covered[positive].mean()
            if positive.any() else None,
        "mean_width": (upper-lower).mean()
    }

    print(
        w, "|", parameter, value,
        "| Network:", round(network, 3),
        "| Storage:", round(storage, 3),
        "| Cost:", round(total_cost, 3),
        "| Changes:", changes,
        "| Unprofitable:", unprofitable,
        flush=True
    )

    return row


def verify_reference(w, row):

    path = Path(
        "results/CURE_QR_"+w
    )/"summary.csv"

    with path.open() as f:

        reference = next(
            r for r in csv.DictReader(f)
            if r["method"] == "CURE"
        )

    for key in (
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
            rtol=1e-9, atol=1e-6
        ), (w, key, actual, expected)

    print(
        "REFERENCE VERIFIED:", w,
        flush=True
    )


for w, script in WORKLOADS.items():

    print(
        "\n==========", w, "==========",
        flush=True
    )

    ns, models = load_context(script, 1)

    lo, hi = bounds(
        ns, models["q05"], models["q95"]
    )

    reference = evaluate(
        w, ns, lo, hi,
        "Reference", "Default"
    )

    verify_reference(w, reference)

    results.append(reference)
    save_results()

    for budget in (10, 40):

        results.append(evaluate(
            w, ns, lo, hi,
            "Budget", budget,
            budget=budget
        ))

        save_results()

    for weight in (0.05, 0.2):

        results.append(evaluate(
            w, ns, lo, hi,
            "StorageWeight", weight,
            weight=weight
        ))

        save_results()

    ns4, models4 = load_context(
        "run_CURE_H4_"+w+".py", 4
    )

    lo4, hi4 = bounds(
        ns4, models4["q05"], models4["q95"]
    )

    results.append(evaluate(
        w, ns4, lo4, hi4,
        "Horizon", 4,
        horizon=4
    ))

    save_results()

    del ns4, models4, lo4, hi4

    for coverage in (0.80, 0.95):

        alpha = (1-coverage)/2

        directory = (
            OUT/"models"/w/
            str(int(round(100*coverage)))
        )

        lower_model = train_quantile(
            ns, models["q05"], alpha,
            directory/"lower.txt"
        )

        upper_model = train_quantile(
            ns, models["q95"], 1-alpha,
            directory/"upper.txt"
        )

        lower, upper = bounds(
            ns, lower_model, upper_model
        )

        results.append(evaluate(
            w, ns, lower, upper,
            "Coverage",
            int(round(coverage*100)),
            coverage=coverage
        ))

        save_results()

    del ns, models, lo, hi

assert len(results) == 24

print("\nConfigurations evaluated:", len(results))
print("Output:", OUT/"summary.csv")
print("CURE SENSITIVITY COMPLETED")
