import csv
import heapq
import subprocess
from pathlib import Path
from collections import Counter

import numpy as np

TRACES = (9, 18, 80)

RAW = Path("datasets/IBM/raw")
OUT = Path("datasets/IBM/composite_w3")

OUT.mkdir(parents=True, exist_ok=True)

HOUR = 3600000
DAY = 24 * HOUR
HOURS = 144
OFFSET = 17 * HOUR
N = 10000

with open("results/dataset_cure_plan.csv") as f:
    files = sorted(
        [
            (r["hdfs_path"], int(r["size_bytes"]))
            for r in csv.DictReader(f)
        ],
        key=lambda x: (x[1], x[0])
    )

assert len(files) == N
assert len({p for p, s in files}) == N


def records(trace):

    prefix = "IBMObjectStoreTrace%03dPart" % trace

    archives = sorted(
        RAW.glob(prefix+"*.tgz"),
        key=lambda p: int(p.stem.split("Part")[-1])
    )

    assert archives, "Missing trace: %s" % trace

    parts = [
        int(p.stem.split("Part")[-1])
        for p in archives
    ]

    assert parts == list(range(len(parts))), parts

    first = None
    last = None

    for archive in archives:

        name = archive.stem

        print("Processing:", name, flush=True)

        with subprocess.Popen(
            ["tar", "-xOf", str(archive), name],
            stdout=subprocess.PIPE
        ) as proc:

            for line in proc.stdout:

                p = line.split()

                if len(p) < 3:
                    continue

                timestamp = int(p[0])

                first = timestamp if first is None else min(first, timestamp)
                last = timestamp if last is None else max(last, timestamp)

                if p[1] != b"REST.GET.OBJECT":
                    continue

                if not OFFSET <= timestamp < OFFSET + HOURS * HOUR:
                    continue

                timestamp -= OFFSET

                if len(p) == 4:

                    size = int(p[3])

                    if size > 0:
                        yield timestamp, p[2], size, size, True
                    else:
                        yield timestamp, p[2], 0, 0, None

                elif len(p) >= 6:

                    size, start, end = map(int, p[3:6])
                    if trace == 80 and size > 0 and 0 <= start < size and end == size:
                        end -= 1

                    if size > 0 and start == 0 and end == size-1:

                        yield timestamp, p[2], size, size, True

                    elif 0 <= start <= end < size:

                        yield (
                            timestamp, p[2], size,
                            end-start+1, False
                        )

                    else:

                        yield timestamp, p[2], 0, 0, None

                else:

                    yield timestamp, p[2], 0, 0, None

            assert proc.wait() == 0

    assert first is not None
    assert first <= OFFSET
    assert last >= OFFSET + HOURS*HOUR, (
        "Incomplete seven-day trace", trace, last
    )



rankings = {}
initial_sizes = {}

for trace in TRACES:

    print("INITIAL SELECTION:", trace, flush=True)

    counts = Counter()
    sizes = {}

    for timestamp, oid, size, length, full in records(trace):

        if timestamp >= DAY or full is None:
            continue

        counts[oid] += 1
        sizes[oid] = max(sizes.get(oid, 0), size)

    rankings[trace] = heapq.nsmallest(
        N,
        counts,
        key=lambda oid: (-counts[oid], oid)
    )

    initial_sizes[trace] = {
        oid: sizes[oid]
        for oid in rankings[trace]
    }

    print(
        "Trace:", trace,
        "| Initial objects:", len(counts),
        "| Initial reads:", sum(counts.values()),
        flush=True
    )


selected = []
positions = {t: 0 for t in TRACES}
allocation = Counter()

while len(selected) < N:

    previous = len(selected)

    for trace in TRACES:

        pos = positions[trace]

        if pos >= len(rankings[trace]):
            continue

        oid = rankings[trace][pos]

        selected.append((
            trace,
            oid,
            initial_sizes[trace][oid]
        ))

        allocation[trace] += 1
        positions[trace] += 1

        if len(selected) == N:
            break

    if len(selected) == previous:
        break

assert len(selected) == N

selected.sort(key=lambda x: (x[2], x[0], x[1]))

mapping = {}

with (OUT/"mapping.csv").open("w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "file_index",
        "trace",
        "object_id",
        "original_size_bytes",
        "hdfs_path",
        "size_bytes"
    ])

    for i, ((trace, oid, original), (path, size)) in enumerate(
        zip(selected, files)
    ):

        mapping[(trace, oid)] = (i, size)

        writer.writerow([
            i, trace, oid.decode(),
            original, path, size
        ])


counts = np.zeros((HOURS, N), dtype=np.int64)
volumes = np.zeros((HOURS, N), dtype=np.int64)

coverage = []

for trace in TRACES:

    print("BUILDING WORKLOAD:", trace, flush=True)

    stats = Counter()

    for timestamp, oid, original, length, full in records(trace):

        hour = timestamp // HOUR
        day = hour // 24

        if full is None:

            stats[(day, "invalid")] += 1
            continue

        stats[(day, "reads")] += 1
        stats[(day, "original_bytes")] += length

        entry = mapping.get((trace, oid))

        if entry is None:
            continue

        i, size = entry

        volume = size if full else min(length, size)

        counts[hour, i] += 1
        volumes[hour, i] += volume

        stats[(day, "mapped_reads")] += 1
        stats[(day, "mapped_original_bytes")] += length
        stats[(day, "physical_bytes")] += volume

    for day in range(HOURS // 24):

        total = stats[(day, "reads")]
        mapped = stats[(day, "mapped_reads")]

        coverage.append({
            "trace": trace,
            "day": day,
            "files": allocation[trace],
            "total_reads": total,
            "mapped_reads": mapped,
            "coverage_pct": 100*mapped/max(1, total),
            "original_gib": (
                stats[(day, "original_bytes")]/2**30
            ),
            "mapped_original_gib": (
                stats[(day, "mapped_original_bytes")]/2**30
            ),
            "physical_read_gib": (
                stats[(day, "physical_bytes")]/2**30
            ),
            "invalid_reads": stats[(day, "invalid")]
        })

    print(
        "TRACE COMPLETED:", trace,
        "| Files:", allocation[trace],
        "| Mapped reads:",
        sum(stats[(d, "mapped_reads")] for d in range(HOURS // 24)),
        flush=True
    )


np.savez_compressed(
    OUT/"workload_h60.npz",
    counts=counts,
    volumes=volumes,
    size_bytes=np.array(
        [size for path, size in files],
        dtype=np.int64
    )
)

with (OUT/"coverage.csv").open("w", newline="") as f:

    writer = csv.DictWriter(
        f, fieldnames=list(coverage[0])
    )

    writer.writeheader()
    writer.writerows(coverage)


with (OUT/"daily_summary.csv").open("w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "day",
        "reads",
        "read_gib",
        "active_files",
        "peak_hour_reads",
        "hourly_cv"
    ])

    for day in range(HOURS // 24):

        start = day*24
        end = start+24

        c = counts[start:end]
        v = volumes[start:end]

        hourly = c.sum(axis=1)

        writer.writerow([
            day,
            int(c.sum()),
            float(v.sum()/2**30),
            int(np.count_nonzero(c.sum(axis=0))),
            int(hourly.max()),
            float(hourly.std()/max(1, hourly.mean()))
        ])

print("\nFILE ALLOCATION:", dict(allocation))
print("TOTAL FILES:", N)
print("TOTAL READS:", int(counts.sum()))
print("TOTAL READ GiB:", float(volumes.sum()/2**30))
print("COMPOSITE DATASET COMPLETED")
