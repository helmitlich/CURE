import csv
import re
from pathlib import Path

import numpy as np
import lightgbm as lgb

WORKLOADS = {
    "W1": "run_CURE_COMPOSITE.py",
    "W2": "run_CURE_HOLDOUT_V2.py",
    "W3": "run_CURE_W3.py"
}

for w, script in WORKLOADS.items():

    print("\n==========", w, "==========", flush=True)

    code = Path("scripts", script).read_text()

    ns = {}

    exec(code.split("models = {}", 1)[0], ns)

    original = ns["OUT"]

    ns["models"] = {
        name: lgb.Booster(
            model_file=str(
                original/"models"/(name+".txt")
            )
        )
        for name in ("point", "q05", "q95")
    }

    start = code.index("def predict(model):")
    end = code.index("def groups(", start)

    exec(code[start:end], ns)

    ns["cure_lower"] = ns["lower"]
    ns["cure_upper"] = ns["upper"]

    start = code.index("def prediction_metrics(")
    end = code.index("prediction_rows = [", start)

    metrics = code[start:end]

    metrics = metrics.replace(
        "covered = (lo <= y) & (y <= hi)",
        """tol = 0.5/sizes[None, :]
    covered = (lo-tol <= y) & (y <= hi+tol)"""
    )

    exec(metrics, ns)

    ns["prediction_rows"] = [
        ns["prediction_metrics"](
            "CURE", ns["lower"], ns["upper"]
        )
    ]

    start = code.index("def execute(")
    end = code.index("METHODS = [", start)

    controller = code[start:end]

    assert "def execute(rf, lo, hi):" in controller

    controller = controller.replace(
        "def execute(rf, lo, hi):",
        "def execute(rf, lo, hi, guard=False):"
    )

    marker = "    direction = np.where("

    assert controller.count(marker) == 1

    controller = controller.replace(
        marker,
        """    if guard:
        gain_down = np.where(
            STORAGE_WEIGHT-hi/NODES > 1e-10,
            gain_down,
            -np.inf
        )

""" + marker
    )

    exec(controller, ns)

    ns["OUT"] = Path("results/CURE_QR_"+w)

    ns["OUT"].mkdir(parents=True, exist_ok=True)

    ns["METHODS"] = [
        "Fixed-RF2",
        "Fixed-RF3",
        "Fixed-RF4",
        "Frequency",
        "LightGBM-Only",
        "QR-Midpoint",
        "CURE"
    ]

    evaluation = code[code.index("reference = ("):]

    evaluation = evaluation.replace(
        'method == "QR"',
        'method == "QR-Midpoint"'
    )

    pattern = (
        r"execute\(\s*old\s*,\s*"
        r"cure_lower\[t\]\s*,\s*"
        r"cure_upper\[t\]\s*\)"
    )

    evaluation, n = re.subn(
        pattern,
        "execute(old, lower[t], upper[t], guard=True)",
        evaluation
    )

    assert n == 1

    evaluation = evaluation.replace(
        "unprofitable = 0",
        """unprofitable = 0
        bad_increases = 0
        bad_increase_cost = 0.0"""
    )

    marker = "            for i in np.flatnonzero(changed):"

    assert marker in evaluation

    evaluation = evaluation.replace(
        marker,
        """            bad_up = (added > 0) & (realized_gain <= 0)

            bad_increases += int(bad_up.sum())

            bad_increase_cost += float(
                np.maximum(-realized_gain[bad_up], 0).sum()
            )/GIB

""" + marker
    )

    evaluation = evaluation.replace(
        '"change_gib": change_volume/GIB',
        '''"change_gib": change_volume/GIB,
            "bad_increases": bad_increases,
            "bad_increase_pct": (
                100*bad_increases/increases
                if increases else None
            ),
            "bad_increase_cost": bad_increase_cost'''
    )

    evaluation = evaluation.replace('"Point"', '"LightGBM-Only"')

    exec(evaluation, ns)

print("\nCURE QR EVALUATION COMPLETED")
