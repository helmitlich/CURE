"""Reconstruct the HDFS aggregate without changing the archived reference."""
import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'results'
REFERENCE = RESULTS / 'CURE_REAL_W1_AGGREGATED.csv'
OUTPUT = RESULTS / 'CURE_REAL_W1_AGGREGATED_RECOMPUTED.csv'
METHODS = ('Fixed-RF3', 'Fixed-RF4', 'Frequency',
           'LightGBM-Only', 'QR-Midpoint', 'CURE')
HOURS = set(range(120, 144))


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def total(rows, field):
    return sum(float(r[field]) for r in rows)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-6)


def aggregate(rep, method, hourly, folder):
    hours = [int(r['hour']) for r in hourly]
    assert len(hours) == len(HOURS) and set(hours) == HOURS, (rep, method, hours)
    response, service = [], []
    nbytes = local = remote = 0
    read_seconds = 0.0
    for r in sorted(hourly, key=lambda row: int(row['hour'])):
        hour = int(r['hour'])
        rows = read_csv(folder / ('%s_h%d.csv' % (method, hour)))
        assert len(rows) == int(r['requests']) == 1000, (rep, method, hour)
        resp = np.array([float(x['response_ms']) for x in rows])
        svc = np.array([float(x['service_ms']) for x in rows])
        assert np.isfinite(resp).all() and np.isfinite(svc).all()
        b = total(rows, 'bytes')
        l = total(rows, 'local_bytes')
        d = total(rows, 'remote_bytes')
        assert close(b, l + d), (rep, method, hour, 'read bytes')
        assert close(b / 2**30, float(r['read_gib'])), (rep, method, hour, 'read_gib')
        assert close(d / 2**30, float(r['remote_gib'])), (rep, method, hour, 'remote_gib')
        assert close(resp.mean(), float(r['mean_response_ms']))
        assert close(svc.mean(), float(r['mean_service_ms']))
        assert close(np.percentile(resp, 95), float(r['p95_response_ms']))
        assert close(np.percentile(svc, 95), float(r['p95_service_ms']))
        response.extend(resp)
        service.extend(svc)
        nbytes += b
        local += l
        remote += d
        # Recover the measured window duration from bytes and recorded throughput.
        read_seconds += (b / 2**20) / float(r['throughput_mib_s'])
    replication = total(hourly, 'replication_seconds')
    return dict(rep=rep, method=method, requests=len(response),
                read_gib=nbytes / 2**30,
                mean_response_ms=float(np.mean(response)),
                p95_response_ms=float(np.percentile(response, 95)),
                p99_response_ms=float(np.percentile(response, 99)),
                mean_service_ms=float(np.mean(service)),
                p95_service_ms=float(np.percentile(service, 95)),
                throughput_mib_s=nbytes / 2**20 / read_seconds,
                local_pct=100 * local / nbytes,
                remote_gib=remote / 2**30,
                storage_gib=total(hourly, 'storage_gib') / len(hourly),
                changes=int(total(hourly, 'replication_changes')),
                added_gib=total(hourly, 'added_gib'),
                removed_gib=total(hourly, 'removed_gib'),
                replication_seconds=replication, read_seconds=read_seconds,
                read_and_replication_seconds=read_seconds + replication)


def main():
    output = []
    for rep in (1, 2, 3):
        folder = RESULTS / ('CURE_REAL_W1_R%d' % rep)
        hourly = read_csv(folder / 'summary.csv')
        assert len(hourly) == len(METHODS) * len(HOURS), rep
        assert {r['method'] for r in hourly} == set(METHODS), rep
        for method in METHODS:
            output.append(aggregate(rep, method, [r for r in hourly if r['method'] == method], folder))
    assert len(output) == 3 * len(METHODS)
    assert sum(r['requests'] for r in output) == 3 * len(METHODS) * len(HOURS) * 1000
    with OUTPUT.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print('Reconstructed:', OUTPUT)
    if REFERENCE.exists():
        ref = {(int(r['rep']), r['method']): r for r in read_csv(REFERENCE)}
        assert len(ref) == 3 * len(METHODS)
        differences = []
        for row in output:
            key = (row['rep'], row['method'])
            expected = ref[key]
            for field, value in row.items():
                if field not in ('rep', 'method') and not close(float(value), float(expected[field])):
                    differences.append((key, field, value, expected[field]))
        if differences:
            for item in differences[:50]:
                print('DIFFERENCE:', *item)
            raise SystemExit('%d discrepancies; archived reference unchanged' % len(differences))
        print('18 aggregate rows and 432000 requests verified against archived reference.')
    else:
        print('No archived aggregate found; numerical agreement could not be checked.')


if __name__ == '__main__':
    main()
