import csv
import math
import re
import zlib
import subprocess

from pathlib import Path
from collections import Counter, defaultdict

RAW = Path("datasets/IBM/raw")
OUTPUT = Path("results/ibm_extended")

OUTPUT.mkdir(parents=True, exist_ok=True)

EXCLUDED = {1}
RESERVED = {79, 83}

HOUR = 3600000
DAY = 24*HOUR
GIB = 2**30

archives = defaultdict(list)

for path in sorted(RAW.glob("*.tgz")):

    match = re.fullmatch(
        r"IBMObjectStoreTrace(\d+)Part(\d+)",
        path.stem
    )

    if match:

        trace, part = map(int, match.groups())

        archives[trace].append((part, path))

summary = []
hourly = []
parts = []

for trace, files in sorted(archives.items()):

    if trace in EXCLUDED or trace in RESERVED:

        print("RESERVED OR EXCLUDED:", trace, flush=True)
        continue

    files.sort()

    assert [p for p, _ in files] == list(range(len(files)))

    print("\nTRACE:", trace, flush=True)

    stats = Counter()
    counts = Counter()
    volumes = Counter()
    sampled_objects = Counter()

    first = None
    last = None

    for part, archive in files:

        print("Processing:", archive.name, flush=True)

        part_first = None
        part_last = None
        part_rows = 0

        with subprocess.Popen(
            ["tar", "-xOf", str(archive), archive.stem],
            stdout=subprocess.PIPE
        ) as proc:

            for line in proc.stdout:

                fields = line.split()

                if len(fields) < 3:
                    continue

                timestamp = int(fields[0])

                part_rows += 1

                if part_first is None or timestamp < part_first:
                    part_first = timestamp

                if part_last is None or timestamp > part_last:
                    part_last = timestamp

                if not DAY <= timestamp < 4*DAY:
                    continue

                operation = fields[1]

                stats["requests"] += 1

                if operation != b"REST.GET.OBJECT":
                    continue

                stats["GET"] += 1

                hour = timestamp//HOUR

                counts[hour] += 1

                oid = fields[2]

                if zlib.crc32(oid) % 32 == 0:

                    sampled_objects[oid] += 1

                length = 0

                if len(fields) == 4:

                    length = int(fields[3])

                    stats["full"] += 1

                elif len(fields) >= 6:

                    size, start, end = map(int, fields[3:6])

                    if size > 0 and start == 0 and end == size-1:

                        length = size

                        stats["full"] += 1

                    elif 0 <= start <= end < size:

                        length = end-start+1

                        stats["partial"] += 1

                    else:

                        stats["invalid"] += 1

                else:

                    stats["unknown"] += 1

                volumes[hour] += length

        assert proc.wait() == 0
        assert part_first is not None

        first = part_first if first is None else min(first, part_first)
        last = part_last if last is None else max(last, part_last)

        parts.append({
            "trace": trace,
            "part": part,
            "records": part_rows,
            "first_ms": part_first,
            "last_ms": part_last
        })

    series = [counts[h] for h in range(24, 96)]

    mean = sum(series)/len(series)

    std = math.sqrt(
        sum((x-mean)**2 for x in series)/len(series)
    )

    sampled = sorted(
        sampled_objects.values(),
        reverse=True
    )

    top_n = max(1, math.ceil(len(sampled)*0.01))

    top_share = (
        100*sum(sampled[:top_n])/sum(sampled)
        if sampled else 0
    )

    repeat_share = (
        100*sum(x for x in sampled if x > 1)/sum(sampled)
        if sampled else 0
    )

    row = {
        "trace": trace,
        "parts": len(files),
        "duration_days": round((last-first)/DAY, 3),
        "first_ms": first,
        "last_ms": last,
        "seven_days_available": int(first < DAY and last >= 7*DAY),
        "requests": stats["requests"],
        "GET": stats["GET"],
        "GET_pct": round(
            100*stats["GET"]/max(1, stats["requests"]), 3
        ),
        "full_GET": stats["full"],
        "partial_GET": stats["partial"],
        "invalid_GET": stats["invalid"],
        "unknown_GET": stats["unknown"],
        "read_GiB": round(sum(volumes.values())/GIB, 3),
        "active_hours": sum(x > 0 for x in series),
        "mean_GET_hour": round(mean, 3),
        "peak_GET_hour": max(series),
        "peak_mean_ratio": round(max(series)/mean, 3) if mean else 0,
        "hourly_cv": round(std/mean, 3) if mean else 0,
        "sampled_objects": len(sampled),
        "sample_top1_pct_GET": round(top_share, 3),
        "sample_repeated_GET_pct": round(repeat_share, 3)
    }

    summary.append(row)

    for hour in range(24, 96):

        hourly.append({
            "trace": trace,
            "hour": hour,
            "GET": counts[hour],
            "read_GiB": volumes[hour]/GIB
        })

    print("RESULT:", row, flush=True)

    for filename, rows in (
        ("summary.csv", summary),
        ("hourly.csv", hourly),
        ("parts.csv", parts)
    ):

        with (OUTPUT/filename).open("w", newline="") as f:

            writer = csv.DictWriter(
                f, fieldnames=list(rows[0])
            )

            writer.writeheader()
            writer.writerows(rows)

print("\nIBM EXTENDED ANALYSIS COMPLETED")
