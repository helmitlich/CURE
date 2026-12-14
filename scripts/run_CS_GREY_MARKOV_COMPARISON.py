import csv
import math
from pathlib import Path

import numpy as np

OUT = Path('results/CS_GREY_MARKOV_COMPARISON')

WORKLOADS = {
    'W1': 'datasets/IBM/composite_v2',
    'W2': 'datasets/IBM/composite_holdout_v2',
    'W3': 'datasets/IBM/composite_w3'
}

GIB = 2**30
NODES = 10
CAPACITY = 2500*GIB
BUDGET = 20*GIB
STORAGE_WEIGHT = 0.1
TEST_START = 120
HISTORY = 8
SEED = 42
STATES = 3
NESTS = 25
ITERATIONS = 200
STEP = 0.01
LEVY = 1.5
PA = 0.25
BATCH = 512


def grey(x):

    s = np.cumsum(x, axis=1)

    z = -(s[:, 1:]+s[:, :-1])/2

    y = x[:, 1:]

    zm = z.mean(axis=1, keepdims=True)
    ym = y.mean(axis=1, keepdims=True)

    den = ((z-zm)**2).sum(axis=1)

    a = np.divide(
        ((z-zm)*(y-ym)).sum(axis=1),
        den,
        out=np.zeros(len(x)),
        where=den > 0
    )

    u = ym[:, 0]-a*zm[:, 0]

    ok = (
        (den > 0)
        & (np.abs(a) < 2)
        & (u >= 0)
    )

    fitted = np.zeros((len(x), HISTORY+1))

    fitted[:, 0] = x[:, 0]

    with np.errstate(
        over='ignore',
        invalid='ignore',
        divide='ignore'
    ):

        b = np.log(
            (2-a[ok])/(2+a[ok])
        )

        A = 2*u[ok]/(2+a[ok])

        fitted[ok, 1:] = A[:, None]*np.exp(
            b[:, None]*np.arange(1, HISTORY+1)
        )

    ok &= np.isfinite(fitted).all(axis=1)

    return fitted, ok


def cs_correction(x, residual, rng):

    n = len(x)

    lo = residual.min(axis=1)
    hi = residual.max(axis=1)

    edges = (
        lo[:, None]
        +(hi-lo)[:, None]
        *np.arange(STATES+1)/STATES
    )

    left = edges[:, :-1]
    right = edges[:, 1:]

    state = (
        residual[:, :, None]
        >= edges[:, None, 1:-1]
    ).sum(axis=2)

    last = state[:, -1]

    transitions = np.stack([
        (
            (state[:, :-1] == last[:, None])
            & (state[:, 1:] == k)
        ).sum(axis=1)
        for k in range(STATES)
    ], axis=1)

    best_count = transitions.max(
        axis=1, keepdims=True
    )

    distance = np.abs(
        np.arange(STATES)[None, :]
        -last[:, None]
    )

    next_state = np.argmin(
        np.where(
            transitions == best_count,
            distance,
            STATES
        ),
        axis=1
    )

    positive = x > 0

    weights = np.divide(
        1.0,
        x,
        out=np.zeros_like(x),
        where=positive
    )

    denominator = positive.sum(axis=1)

    def fitness(p):

        correction = (
            p*left[:, None, :]
            +(1-p)*right[:, None, :]
        )

        selected = np.take_along_axis(
            correction,
            state[:, None, :],
            axis=2
        )

        return (
            np.abs(
                residual[:, None, :]-selected
            )*weights[:, None, :]
        ).sum(axis=2)/denominator[:, None]

    population = rng.random(
        (n, NESTS, STATES)
    )

    population[:, 0, :] = 0.5

    loss = fitness(population)

    rows = np.arange(n)

    row = rows[:, None]

    sigma = (
        math.gamma(1+LEVY)
        *math.sin(math.pi*LEVY/2)
        /(
            math.gamma((1+LEVY)/2)
            *LEVY
            *2**((LEVY-1)/2)
        )
    )**(1/LEVY)

    abandon = int(NESTS*PA)

    for _ in range(ITERATIONS):

        source = rng.integers(
            NESTS, size=n
        )

        target = rng.integers(
            NESTS, size=n
        )

        levy = rng.normal(
            0, sigma, (n, STATES)
        )/np.maximum(
            np.abs(
                rng.normal(size=(n, STATES))
            ),
            np.finfo(float).tiny
        )**(1/LEVY)

        candidate = np.clip(
            population[rows, source]+STEP*levy,
            0, 1
        )

        score = fitness(
            candidate[:, None, :]
        )[:, 0]

        improve = score < loss[rows, target]

        population[
            rows[improve],
            target[improve]
        ] = candidate[improve]

        loss[
            rows[improve],
            target[improve]
        ] = score[improve]

        worst = np.argsort(
            loss, axis=1
        )[:, -abandon:]

        j = rng.integers(
            NESTS, size=(n, abandon)
        )

        k = rng.integers(
            NESTS, size=(n, abandon)
        )

        local = np.clip(
            population[row, worst]
            +STEP
            *rng.random((n, abandon, STATES))
            *(
                rng.random((n, abandon, STATES))
                < PA
            )
            *(
                population[row, j]
                -population[row, k]
            ),
            0, 1
        )

        population[row, worst] = local

        loss[row, worst] = fitness(local)

    best = population[
        rows,
        np.argmin(loss, axis=1)
    ].copy()

    observed = np.stack([
        (
            (state == k) & positive
        ).any(axis=1)
        for k in range(STATES)
    ], axis=1)

    best[~observed] = 0.5

    correction = (
        best*left+(1-best)*right
    )

    return correction[rows, next_state]


def forecast(histories, rng):

    x = histories.astype(np.float64)

    fitted, ok = grey(x)

    active = (x > 0).any(axis=1)

    fallback = active & ~ok

    pred = np.zeros(len(x))

    pred[fallback] = x[fallback].mean(axis=1)

    pred[ok] = fitted[ok, -1]

    residual = x-fitted[:, :-1]

    correct = ok & (
        np.ptp(residual, axis=1)
        > 1e-10*np.maximum(1, x.max(axis=1))
    )

    ids = np.flatnonzero(correct)

    for start in range(0, len(ids), BATCH):

        batch = ids[start:start+BATCH]

        pred[batch] += cs_correction(
            x[batch],
            residual[batch],
            rng
        )

    pred = np.maximum(0, pred)

    assert np.isfinite(pred).all()

    return pred, fallback, correct


def targets(pred):

    avg = pred.mean()

    raw = (
        2*pred/avg
        if avg > 0
        else np.zeros_like(pred)
    )

    target = np.clip(
        np.ceil(raw), 2, 4
    ).astype(np.int64)

    return raw, target


def execute(rf, pred, sizes):

    raw, target = targets(pred)

    direction = np.sign(target-rf)

    priority = np.abs(raw-rf)

    candidates = np.flatnonzero(direction)

    candidates = candidates[
        np.argsort(
            -priority[candidates],
            kind='stable'
        )
    ]

    new = rf.copy()

    budget = BUDGET

    used = int(np.sum(sizes*rf))

    for i in candidates:

        size = int(sizes[i])

        change = int(direction[i])

        if (
            size <= budget
            and used+change*size <= CAPACITY
        ):

            new[i] += change

            budget -= size

            used += change*size

    return new


def write_csv(path, rows):

    with path.open('w', newline='') as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def self_test():

    x = np.array([[
        324.01, 366.70, 447.19, 370.52,
        289.23, 382.11, 388.01, 381.45
    ]])

    fit, ok = grey(x)

    expected = [
        0, -14.90, 67.92, -6.43,
        -85.41, 9.76, 17.94, 13.64
    ]

    assert ok[0]

    assert np.allclose(
        x[0]-fit[0, :-1],
        expected,
        atol=0.006
    )

    heat = np.array([
        690.09, 499.9, 489.99, 1279.66,
        657.36, 344.98, 689.76, 578.66,
        267.99, 200.98
    ])

    assert np.array_equal(
        np.maximum(
            2, np.ceil(2*heat/heat.mean())
        ),
        [3,2,2,5,3,2,3,3,2,2]
    )

    rng = np.random.default_rng(SEED)

    pred, fallback, corrected = forecast(
        np.vstack([
            x,
            np.zeros((1, HISTORY)),
            np.ones((1, HISTORY))
        ]),
        rng
    )

    assert pred[1] == 0
    assert np.isclose(pred[2], 1)
    assert corrected[0]

    print(
        'PUBLISHED GREY MODEL AND RF RULE VERIFIED',
        flush=True
    )


def run():

    self_test()

    OUT.mkdir(parents=True, exist_ok=True)

    results = []
    diagnostics = []

    for w, source in WORKLOADS.items():

        print(
            '\n==========', w, '==========',
            flush=True
        )

        rng = np.random.default_rng(SEED)

        with np.load(
            Path(source)/'workload_h60.npz'
        ) as data:

            counts = data['counts']
            volumes = data['volumes']

            sizes = data[
                'size_bytes'
            ].astype(np.int64)

        H, N = counts.shape

        assert N == 10000

        assert counts.shape == volumes.shape

        assert sizes.shape == (N,)

        assert H > TEST_START

        assert np.all(counts >= 0)
        assert np.all(sizes > 0)

        rf = np.full(
            N, 3, dtype=np.int64
        )

        cache = {}

        hourly = []

        for t in range(TEST_START, H):

            histories, inverse = np.unique(
                counts[t-HISTORY:t].T,
                axis=0,
                return_inverse=True
            )

            keys = [
                tuple(row)
                for row in histories
            ]

            missing = [
                i for i, key in enumerate(keys)
                if key not in cache
            ]

            if missing:

                p, f, c = forecast(
                    histories[missing],
                    rng
                )

                for j, i in enumerate(missing):

                    cache[keys[i]] = (
                        float(p[j]),
                        bool(f[j]),
                        bool(c[j])
                    )

            cached = np.asarray([
                cache[key] for key in keys
            ])

            pred = cached[inverse, 0]

            fallback = cached[
                inverse, 1
            ].astype(bool)

            corrected = cached[
                inverse, 2
            ].astype(bool)

            old = rf.copy()

            rf = execute(old, pred, sizes)

            delta = rf-old

            added = np.maximum(delta, 0)

            changed = delta != 0

            storage = int(
                np.sum(sizes*rf)
            )

            change_volume = int(
                np.sum(sizes*np.abs(delta))
            )

            assert np.all(
                (rf >= 2) & (rf <= 4)
            )

            assert np.all(
                np.abs(delta) <= 1
            )

            assert change_volume <= BUDGET

            assert storage <= CAPACITY

            gain = (
                volumes[t]*delta/NODES
                -STORAGE_WEIGHT*sizes*delta
                -sizes*added
            )

            active = (
                counts[t-HISTORY:t] > 0
            ).any(axis=0)

            row = {
                'hour': t,
                'requested_gib':
                    float(volumes[t].sum()/GIB),
                'remote_gib':
                    float(np.sum(
                        volumes[t]*(1-rf/NODES)
                    )/GIB),
                'migration_gib':
                    float(np.sum(sizes*added)/GIB),
                'storage_gib':
                    storage/GIB,
                'changes':
                    int(changed.sum()),
                'increases':
                    int((delta > 0).sum()),
                'decreases':
                    int((delta < 0).sum()),
                'unprofitable':
                    int(
                        (changed & (gain <= 0)).sum()
                    ),
                'bad_increases':
                    int(
                        ((delta > 0) & (gain <= 0)).sum()
                    ),
                'change_gib':
                    change_volume/GIB,
                'active_histories':
                    int(active.sum()),
                'grey_fallback':
                    int(fallback.sum()),
                'cs_corrected':
                    int(corrected.sum()),
                'new_histories':
                    len(missing)
            }

            hourly.append(row)

            print(
                w,
                '| Hour:', t,
                '| Changes:', row['changes'],
                '| Grey fallback:', row['grey_fallback'],
                '| CS:', row['cs_corrected'],
                flush=True
            )

        def total(k):

            return sum(r[k] for r in hourly)

        requested = total('requested_gib')

        remote = total('remote_gib')

        migration = total('migration_gib')

        network = remote+migration

        storage_sum = total('storage_gib')

        changes = total('changes')

        bad = total('unprofitable')

        row = {
            'workload': w,
            'method': 'CS-Grey-Markov',
            'requested_gib': requested,
            'remote_gib': remote,
            'migration_gib': migration,
            'network_gib': network,
            'network_gain_vs_rf3_pct':
                100*(1-network/(requested*(1-3/NODES))),
            'storage_gib':
                storage_sum/(H-TEST_START),
            'storage_saving_vs_rf3_pct':
                100*(1-storage_sum/(
                    (H-TEST_START)*3*sizes.sum()/GIB
                )),
            'total_cost':
                network+STORAGE_WEIGHT*storage_sum,
            'changes': changes,
            'increases': total('increases'),
            'decreases': total('decreases'),
            'unprofitable': bad,
            'unprofitable_pct':
                100*bad/changes if changes else 0,
            'bad_increases':
                total('bad_increases'),
            'change_gib':
                total('change_gib')
        }

        with (
            Path('results/CURE_QR_'+w)/'summary.csv'
        ).open() as f:

            reference = next(
                r for r in csv.DictReader(f)
                if r['method'] == 'CURE'
            )

        assert np.isclose(
            requested,
            float(reference['requested_gib']),
            rtol=1e-9,
            atol=1e-6
        )

        results.append(row)

        active = total('active_histories')

        diagnostics.append({
            'workload': w,
            'active_histories': active,
            'grey_fallback':
                total('grey_fallback'),
            'grey_fallback_pct':
                100*total('grey_fallback')/active
                if active else 0,
            'cs_corrected':
                total('cs_corrected'),
            'unique_histories':
                len(cache)
        })

        write_csv(
            OUT/(w+'_hourly.csv'),
            hourly
        )

        write_csv(
            OUT/'summary.csv',
            results
        )

        write_csv(
            OUT/'diagnostics.csv',
            diagnostics
        )

        print(
            'RESULT:', row,
            flush=True
        )

    assert len(results) == 3

    print(
        '\nCS-GREY-MARKOV COMPARISON COMPLETED',
        flush=True
    )


if __name__ == '__main__':
    run()
