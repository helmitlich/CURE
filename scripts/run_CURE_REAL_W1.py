import csv
import os
import shlex
import sys
import gzip
import time
import random
import select
import subprocess

from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SOURCE = Path("datasets/IBM/composite_v2")
RAW = Path("datasets/IBM/raw")
REP = int(sys.argv[1])
assert REP in (1, 2, 3)

OUT = Path("results/CURE_REAL_W1_R%d" % REP)

OUT.mkdir(parents=True, exist_ok=False)

TRACES = (0, 2, 3, 65, 78)
BASE_ORDER = (
    "CURE",
    "QR-Midpoint",
    "LightGBM-Only",
    "Frequency",
    "Fixed-RF3",
    "Fixed-RF2",
    "Fixed-RF4"
)

shift = {1: 0, 2: 4, 3: 1}[REP]

METHODS = BASE_ORDER[shift:] + BASE_ORDER[:shift]

print("REPETITION:", REP, flush=True)
print("METHOD ORDER:", METHODS, flush=True)
HOURS = tuple(range(120, 144))
WARMUP_HOUR = 119
SAMPLE_HOURS = (WARMUP_HOUR,) + HOURS

NODES = os.environ["CURE_DATANODES"].split(",")
NODES = [node.strip() for node in NODES]

if len(NODES) != 10 or len(set(NODES)) != 10 or not all(NODES):
    raise ValueError("CURE_DATANODES must contain 10 distinct hosts")

HADOOP_BIN = os.environ.get("CURE_HADOOP_BIN", "hadoop")
READER_JAR = os.environ.get(
    "CURE_READER_JAR",
    "/tmp/cure_profile/HDFSPartialProfiler.jar"
)

WORKERS = 3
SAMPLE = 1000
REPLAY_SECONDS = 60
SEED = 42
HOUR = 3600000
GIB = 2**30

rng = random.Random(SEED)

with (SOURCE/"mapping.csv").open() as f:
    mapping_rows = list(csv.DictReader(f))

files = {}
mapping = {}

for r in mapping_rows:

    i = int(r["file_index"])
    path = r["hdfs_path"]
    size = int(r["size_bytes"])

    files[i] = (path, size)

    mapping[
        (int(r["trace"]), r["object_id"].encode())
    ] = (i, size)

assert len(files) == 10000

with np.load(SOURCE/"workload_h60.npz") as f:
    expected_counts = f["counts"]
    expected_volumes = f["volumes"]

samples = {t: [] for t in SAMPLE_HOURS}
seen = defaultdict(int)
observed_bytes = defaultdict(int)

for trace in TRACES:

    name = "IBMObjectStoreTrace%03dPart0" % trace

    print("EXTRACTING:", trace, flush=True)

    with subprocess.Popen(
        ["tar", "-xOf", str(RAW/(name+".tgz")), name],
        stdout=subprocess.PIPE
    ) as proc:

        for line in proc.stdout:

            p = line.split()

            if len(p) < 4:
                continue

            if p[1] != b"REST.GET.OBJECT":
                continue

            timestamp = int(p[0])
            t = timestamp//HOUR

            if t not in SAMPLE_HOURS:
                continue

            entry = mapping.get((trace, p[2]))

            if entry is None:
                continue

            i, size = entry

            if len(p) == 4:

                original = int(p[3])

                if original <= 0:
                    continue

                offset = 0
                length = size

            elif len(p) >= 6:

                original, start, end = map(int, p[3:6])

                if not 0 <= start <= end < original:
                    continue

                if start == 0 and end == original-1:

                    offset = 0
                    length = size

                else:

                    raw_length = end-start+1
                    length = min(raw_length, size)

                    offset = int(
                        start/max(1, original-raw_length)
                        * (size-length)
                    )

            else:
                continue

            seen[t] += 1
            observed_bytes[t] += length

            request = (timestamp, i, offset, length)

            if len(samples[t]) < SAMPLE:

                samples[t].append(request)

            else:

                j = rng.randrange(seen[t])

                if j < SAMPLE:
                    samples[t][j] = request

        assert proc.wait() == 0

for t in SAMPLE_HOURS:

    assert seen[t] == expected_counts[t].sum()
    assert observed_bytes[t] == expected_volumes[t].sum()

    samples[t].sort()

    assert len(samples[t]) == min(SAMPLE, seen[t])
    assert len(samples[t]) > 0

    print(
        "HOUR:", t,
        "| Original requests:", seen[t],
        "| Sample:", len(samples[t]),
        "| Sample GiB:",
        sum(r[3] for r in samples[t])/GIB,
        flush=True
    )

assignments = {}

for t in SAMPLE_HOURS:

    assignments[t] = [[] for _ in range(30)]

    for request in samples[t]:

        worker = rng.randrange(30)

        assignments[t][worker].append(request)

actions = defaultdict(list)

with gzip.open(
    "results/CURE_QR_W1/actions.csv.gz", "rt"
) as f:

    for r in csv.DictReader(f):

        t = int(r["hour"])

        if t in HOURS and r["method"] in METHODS:

            actions[(r["method"], t)].append((
                int(r["file_index"]),
                int(r["old_rf"]),
                int(r["new_rf"])
            ))


def verify_rf3():

    result = subprocess.check_output(
        ["hdfs", "dfs", "-ls", "/cure/input"],
        text=True
    )

    actual = {}

    for line in result.splitlines():

        p = line.split()

        if len(p) >= 8 and p[0].startswith("-"):

            actual[p[-1]] = (
                int(p[1]),
                int(p[4])
            )

    assert set(actual) == {
        path for path, size in files.values()
    }

    for path, size in files.values():

        assert actual[path] == (3, size), path

    print("VERIFIED: 10000 FILES AT RF3", flush=True)


def setrep(target, paths):

    if not paths:
        return

    for start in range(0, len(paths), 200):

        chunk = paths[start:start+200]

        with (OUT/"replication.log").open("a") as log:

            subprocess.run(
                ["hdfs", "dfs", "-setrep", "-w", str(target)]
                + chunk,
                stdout=log,
                stderr=log,
                check=True,
                timeout=1800
            )


def read_line(process):

    ready, _, _ = select.select(
        [process.stdout], [], [], 180
    )

    if not ready:
        raise RuntimeError("Client timeout")

    line = process.stdout.readline().strip()

    if not line:
        raise RuntimeError("Client disconnected")

    return line


def read_requests(client, requests, t, start_ms, rf):

    name, process = client
    rows = []

    for timestamp, i, offset, length in requests:

        path, size = files[i]

        scheduled = start_ms + int(
            (timestamp-t*HOUR)/HOUR
            * REPLAY_SECONDS*1000
        )

        process.stdin.write(
            "%s\t%d\t%d\t%d\n" %
            (path, scheduled, offset, length)
        )

        process.stdin.flush()

        p = read_line(process).split(",")

        assert len(p) == 9, p
        assert p[1] == path, p
        assert int(p[2]) == length, p
        assert int(p[3]) == rf[i], p

        rows.append({
            "client": name,
            "path": path,
            "rf": int(p[3]),
            "bytes": int(p[2]),
            "scheduled_ms": scheduled,
            "start_ms": int(p[4]),
            "end_ms": int(p[5]),
            "service_ms": float(p[6]),
            "response_ms": int(p[5])-scheduled,
            "local_bytes": int(p[7]),
            "remote_bytes": int(p[8])
        })

    return rows


verify_rf3()

summary = []

for method in METHODS:

    print("\nMETHOD:", method, flush=True)

    clients = []
    logs = []
    touched = set()

    rf = np.full(10000, 3, dtype=np.int64)

    try:

        if method.startswith("Fixed-RF"):

            target = int(method[-1])

            if target != 3:

                paths = [
                    path for path, size in files.values()
                ]

                touched.update(paths)

                print(
                    "INITIALIZING STATIC RF:", target,
                    flush=True
                )

                setrep(target, paths)
                rf.fill(target)

        for node in NODES:

            for worker in range(WORKERS):

                name = "%s-w%d" % (node, worker)

                log = (OUT/(method+"_"+name+".log")).open("w")
                logs.append(log)

                process = subprocess.Popen(
                    [
                        "ssh", "-o", "BatchMode=yes", node,
                        "env HADOOP_CLIENT_OPTS=-Xmx256m "
                        f"{shlex.quote(HADOOP_BIN)} jar "
                        f"{shlex.quote(READER_JAR)} "
                        "HDFSPartialProfiler"
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log,
                    text=True,
                    bufsize=1
                )

                clients.append((name, process))

        for name, process in clients:

            assert read_line(process) == "READY", name

        print("30 CLIENTS READY", flush=True)

        with ThreadPoolExecutor(max_workers=30) as pool:

            print("WARMUP START", flush=True)

            warmup_start = int(time.time()*1000)+3000

            warmup_futures = [
                pool.submit(
                    read_requests,
                    client,
                    assignments[WARMUP_HOUR][j],
                    WARMUP_HOUR,
                    warmup_start,
                    rf
                )
                for j, client in enumerate(clients)
            ]

            warmup_count = sum(
                len(f.result()) for f in warmup_futures
            )

            assert warmup_count == len(samples[WARMUP_HOUR])

            print("WARMUP COMPLETED:", warmup_count, flush=True)

            for t in HOURS:

                changes = actions[(method, t)]

                added = 0
                removed = 0

                targets = defaultdict(list)

                for i, old, new in changes:

                    assert rf[i] == old

                    path, size = files[i]

                    targets[new].append(path)
                    touched.add(path)

                    added += max(0, new-old)*size
                    removed += max(0, old-new)*size

                    rf[i] = new

                begin = time.monotonic()

                for target in (2, 3, 4):

                    setrep(target, targets[target])

                replication_seconds = (
                    time.monotonic()-begin
                )

                print(
                    "HOUR:", t,
                    "| Changes:", len(changes),
                    "| Starting reads",
                    flush=True
                )

                start_ms = int(time.time()*1000)+3000

                futures = [
                    pool.submit(
                        read_requests,
                        client,
                        assignments[t][j],
                        t,
                        start_ms,
                        rf
                    )
                    for j, client in enumerate(clients)
                ]

                rows = []

                for future in futures:
                    rows.extend(future.result())

                assert len(rows) == len(samples[t])

                with (
                    OUT/("%s_h%d.csv" % (method, t))
                ).open("w", newline="") as f:

                    writer = csv.DictWriter(
                        f, fieldnames=list(rows[0])
                    )

                    writer.writeheader()
                    writer.writerows(rows)

                service = np.array([
                    r["service_ms"] for r in rows
                ])

                response = np.array([
                    r["response_ms"] for r in rows
                ])

                total = sum(r["bytes"] for r in rows)
                local = sum(r["local_bytes"] for r in rows)
                remote = sum(r["remote_bytes"] for r in rows)

                duration = (
                    max(r["end_ms"] for r in rows)-start_ms
                )/1000

                row = {
                    "method": method,
                    "hour": t,
                    "requests": len(rows),
                    "read_gib": total/GIB,
                    "mean_response_ms": response.mean(),
                    "p95_response_ms": np.percentile(response,95),
                    "mean_service_ms": service.mean(),
                    "p95_service_ms": np.percentile(service,95),
                    "throughput_mib_s": total/2**20/duration,
                    "local_pct": 100*local/total,
                    "remote_gib": remote/GIB,
                    "storage_gib": sum(
                        rf[i]*files[i][1]
                        for i in files
                    )/GIB,
                    "replication_changes": len(changes),
                    "added_gib": added/GIB,
                    "removed_gib": removed/GIB,
                    "replication_seconds": replication_seconds
                }

                summary.append(row)

                print("RESULT:", row, flush=True)

                with (OUT/"summary.csv").open(
                    "w", newline=""
                ) as f:

                    writer = csv.DictWriter(
                        f, fieldnames=list(summary[0])
                    )

                    writer.writeheader()
                    writer.writerows(summary)

    finally:

        for name, process in clients:

            if process.poll() is None:

                try:
                    process.stdin.write("STOP\n")
                    process.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass

        for name, process in clients:

            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

        for log in logs:
            log.close()

        print("RESTORING RF3", flush=True)

        setrep(3, sorted(touched))

        verify_rf3()

print("\nCURE REAL W1 COMPLETED")
