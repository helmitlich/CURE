# CURE: Cost-Aware Selective Replication under Demand Uncertainty

CURE (Cost and Uncertainty-aware Replication) is a framework for adaptive data replication in distributed storage systems. It uses demand prediction intervals and a cost model to determine when to increase, decrease, or maintain the replication factor (RF) of a file.

This repository contains the experimental implementation, workload preparation scripts, trained models, comparison methods, evaluation scripts, and numerical results associated with CURE. The trace-based evaluation uses IBM Object Storage traces. A separate evaluation uses Apache HDFS on a ten-DataNode cluster.

## 1. Method

At each control window, CURE predicts the lower and upper quantiles of future normalized read demand with two LightGBM models. Normalized demand is the number of bytes requested during the window divided by the file size. The reference configuration uses the 0.05 and 0.95 quantiles. The interval is ordered and clipped to non-negative demand. The nominal interval coverage is 90%; empirical coverage depends on the workload.

The controller evaluates the current RF and feasible changes of one replica. Its cost model includes remote read traffic, storage consumption, and replica creation traffic. The midpoint of the predicted interval is used to assess the cost of candidate changes. A decrease is permitted only if the upper bound also satisfies the removal criterion. Candidate changes are ranked and executed under a shared change budget and a storage capacity limit. Files for which no change is accepted retain their current RF.

The trace-based network cost assumes uniform request origins over the storage nodes and distinct replica locations. It is an analytical estimate of remote read and replica creation traffic, not a measurement of HDFS read latency. The HDFS experiment measures read behavior separately.

CURE does not use a conformal calibration step in its final controller. Earlier calibrated quantile results are retained for the calibration ablation and must not be confused with the final CURE results.

## 2. Repository structure

Paths follow the original experimental layout because several evaluation scripts read definitions and trained models from the reference workload scripts.

```text
.
├── README.md
├── requirements.txt
├── datasets/IBM/
│   ├── composite_v2/                 # W1, local prepared inputs
│   ├── composite_holdout_v2/         # W2, local prepared inputs
│   ├── composite_w3/                 # W3, local prepared inputs
│   └── raw/                          # Download locally; not distributed
├── scripts/
│   ├── prepare_ibm_composite_v2.py
│   ├── prepare_ibm_composite_holdout_v2.py
│   ├── prepare_ibm_composite_w3.py
│   ├── run_CURE_COMPOSITE.py
│   ├── run_CURE_HOLDOUT_V2.py
│   ├── run_CURE_W3.py
│   ├── run_CURE_QR.py
│   ├── run_CURE_H4_W1.py
│   ├── run_CURE_H4_W2.py
│   ├── run_CURE_H4_W3.py
│   ├── run_CURE_SENSITIVITY.py
│   ├── run_CURE_SCALABILITY.py
│   ├── run_DRFC_COMPARISON.py
│   ├── run_CS_GREY_MARKOV_COMPARISON.py
│   ├── run_DLPR_COMPARISON.py
│   ├── run_LIGHTGBM_HYSTERESIS.py
│   ├── CureDatasetBuilder.java
│   ├── HDFSPartialProfiler.java
│   ├── run_CURE_REAL_W1.py
│   ├── aggregate_CURE_HDFS.py
│   └── consolidate_CURE_results.py
├── results/
├── figures/                         # Manuscript figures when released
└── docs/                            # Supplementary documentation when available
```

The Java files have corresponding JARs in the experimental directory. `HDFSPartialProfiler` is the partial-read client used by the final HDFS experiment; the name is historical. No latency profiling stage is required by CURE.

## 3. Software requirements

The reference experiments used Python 3.8, NumPy 1.24.4, LightGBM 4.5.0 and SciPy 1.10.1. The comparison with DLPR uses a NumPy implementation of its neural network. Consult `requirements.txt` for the pinned Python dependencies.

The trace-based experiments require Linux or a compatible environment with Python, standard archive tools (including `tar`), and sufficient memory and disk space. They do not require Hadoop. The HDFS experiment requires a configured Hadoop 3.3.6 cluster (the reference version), a compatible Java runtime and JDK for compiling the Java sources, SSH access to the ten DataNodes, and permission to change replication factors on a dedicated experimental directory.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p logs
```

Run all Python commands from the repository root. For an offline cluster, download compatible Python wheels on an Internet-connected machine and install them from a local directory with `pip install --no-index --find-links <wheel-directory> -r requirements.txt`.

## 4. Workloads and input preparation

### Source traces

The input traces are the IBM Object Store traces collected in 2019, available from the [SNIA IOTTA repository](https://iotta.snia.org/traces/key-value/36305). The original dataset is governed by the [SNIA Trace Data Files Download License](https://iotta.snia.org/repository/download_license). Raw archives are not distributed with this repository. Obtain the archives from the original provider and accept the applicable terms before use.

| Workload | Trace numbers | Prepared directory | Windows | Test windows |
|---|---|---|---:|---:|
| W1 | 000, 002, 003, 065, 078 | `datasets/IBM/composite_v2` | 168 | 48 |
| W2 | 079, 083 | `datasets/IBM/composite_holdout_v2` | 168 | 48 |
| W3 | 009, 018, 080 | `datasets/IBM/composite_w3` | 144 | 24 |

Download the corresponding `IBMObjectStoreTraceNNNPartP.tgz` archives, including all three parts of trace 018 used by the preparation script, and place them under `datasets/IBM/raw/`. Preserve archive names and contents. Consult the trace constants in the preparation scripts for the exact inputs; the scripts also document how the files are parsed and combined.

Only GET operations are used to construct read demand. Each workload contains 10,000 selected logical files mapped to a fixed collection of experimental HDFS files. Selection uses the initial 24 hours, before the training and test periods. The mapped files have a total logical size of 625 GiB. Full and partial requests are mapped to the sizes of the experimental files; the resulting workloads are derived replay workloads, not verbatim copies of the original IBM request streams. Their coverage of the original requests varies by workload.

The historical HDFS dataset plan is stored at `results/dataset_cure_plan.csv`. Its file sizes, order, and HDFS target paths are inputs to the workload mapping. The `source_path` field must refer to the appropriate source dataset for physical HDFS construction. The offline replay uses the prepared arrays, not the original file contents.

If the prepared inputs are not available, reconstruct them with the retained preparation scripts and the required source archives, using the dataset plan:

```bash
mkdir -p datasets/IBM/raw
python scripts/prepare_ibm_composite_v2.py
python scripts/prepare_ibm_composite_holdout_v2.py
python scripts/prepare_ibm_composite_w3.py
```

Each prepared directory contains:

| File | Description |
|---|---|
| `workload_h60.npz` | Hourly request counts, requested bytes, and logical file sizes |
| `mapping.csv` | Mapping from source trace and object identifiers to experimental files |
| `coverage.csv` | Workload selection coverage |
| `daily_summary.csv` | Daily workload summaries |

The NumPy archive contains `counts` and `volumes`, with shape `(number_of_windows, 10000)`, and `size_bytes`, with shape `(10000,)`. `volumes` and `size_bytes` are expressed in bytes. Read counts and read volume are different quantities; the comparison methods use the input required by their respective decision rules.

### Chronological split

All intervals below use zero-based hour indices and a half-open convention `[start, end)`.

| Hours | Purpose |
|---|---|
| 0–23 | File selection and initial history |
| 24–71 | Model training |
| 72–95 | Model validation and early stopping |
| 96–119 | Development interval for the calibration ablation and fixed-margin selection |
| 120–167 (W1, W2) | Trace-based test |
| 120–143 (W3) | Trace-based test |

The 4-hour sensitivity experiment uses a longer forecast target; see the corresponding scripts for target construction. The workloads were examined during method development. They should not be treated as an independent external validation set.

## 5. Reference experimental configuration

| Parameter | Value |
|---|---:|
| Storage nodes | 10 |
| Logical files | 10,000 |
| Logical file volume | 625 GiB |
| Initial RF for adaptive methods | 3 |
| Allowed RFs | 2, 3, 4 |
| Maximum RF change per file and control window | 1 |
| Control window | 60 minutes |
| Total storage capacity | 2,500 GiB |
| Shared change budget per window | 20 GiB |
| Storage cost weight | 0.1 |
| Reference quantiles | 0.05, 0.95 |
| Reference LightGBM thread count | 4 |

The change budget counts the size of added and removed replicas. Only replica additions incur creation traffic in the cost model. Fixed-RF methods start with their respective RFs and do not incur an initial transition charge in the trace-based comparison.

## 6. Compared methods

| Method | Description |
|---|---|
| Fixed-RF2 | Static RF of 2 |
| Fixed-RF3 | Static RF of 3 |
| Fixed-RF4 | Static RF of 4 |
| Frequency | Reactive policy based on recent demand |
| DRFC | Adaptation of the published popularity-based Replica Factor Calculator |
| CS-Grey-Markov | Adaptation of Cao et al. (2022): unbiased Grey prediction, Markov correction and Cuckoo Search |
| DLPR | Adaptation of the predictive neural-network replication method |
| LightGBM-Only | Point prediction with the cost-based decision rule |
| LightGBM-Hysteresis | Point prediction with a fixed removal margin selected on pre-test data |
| QR-Midpoint | Midpoint of two predicted quantiles, without the upper-bound removal condition |
| CURE | Quantile prediction with cost-based selection and the upper-bound removal condition |

The published methods are reimplementations adapted to the common RF range, capacity and change budget. They are not the original authors' software. In particular, DRFC uses simulated client-node demand counts and omits erasure coding; CS-Grey-Markov uses a fallback for histories where the Grey model cannot be estimated and excludes zero-valued targets from its MAPE calculation; DLPR uses a NumPy neural network and the shared execution constraints. The CS-Grey-Markov fallback rates are reported in its `diagnostics.csv` file. The fixed margin selected for LightGBM-Hysteresis is 0.75; the candidate search is preserved in `selection.csv`.

ARM, SmartKV and the event-driven method of Zuo et al. are discussed in the related work but are not included in the numerical comparison. ARM does not provide a direct RF decision rule that can be reproduced with these inputs and includes placement and erasure coding. SmartKV depends on geographic placement, latency and pricing information. The method of Zuo et al. uses per-server request arrivals and replica expiration; forcing it into periodic RF decisions would change its algorithm and theoretical guarantees. Their exclusion is due to model and input compatibility, not their measured performance.

## 7. Reproduce the trace-based results

**Preserve the archived results.** The scripts write to the historical `results/` directories. Run reproduction commands in a separate working copy if you want to keep the reference outputs unchanged. No HDFS connection is needed for this section.

### 7.1 Train the reference predictors (optional when trained models are available)

```bash
python scripts/run_CURE_COMPOSITE.py
python scripts/run_CURE_HOLDOUT_V2.py
python scripts/run_CURE_W3.py
```

These scripts train point and quantile LightGBM models for W1, W2 and W3, respectively. They also produce the original comparison outputs, including the historical calibrated-interval configuration. Their `models/` subdirectories contain `point.txt`, `q05.txt`, and `q95.txt`. Retain their paths because subsequent scripts load these models and reuse definitions from these files.

### 7.2 Run the final controller and reference baselines

```bash
python scripts/run_CURE_QR.py
```

The final offline CURE evaluation is stored in `results/CURE_QR_W1`, `results/CURE_QR_W2`, and `results/CURE_QR_W3`. These directories also contain the corresponding static, reactive, point-prediction and midpoint comparisons. Do not use the historical `CURE_COMPOSITE`, `CURE_HOLDOUT_V2`, or `CURE_W3` summary as the final CURE result.

### 7.3 Run the additional comparison methods

```bash
python scripts/run_DRFC_COMPARISON.py
python scripts/run_CS_GREY_MARKOV_COMPARISON.py
python scripts/run_DLPR_COMPARISON.py
python scripts/run_LIGHTGBM_HYSTERESIS.py
```

The output directories are `DRFC_COMPARISON`, `CS_GREY_MARKOV_COMPARISON`, `DLPR_COMPARISON`, and `LIGHTGBM_HYSTERESIS`, under `results/`. The hysteresis script verifies its zero-margin configuration against the archived LightGBM-Only reference. The DLPR script uses helper functions from `run_CURE_SENSITIVITY.py`; do not remove that file.

### 7.4 Calibration ablation

The original 1-hour workload scripts and their archived outputs preserve the calibrated-interval comparison. In the ablation, the historical calibrated midpoint controller is referred to as `QR+CQR-Midpoint`. It uses a different decision rule from final CURE. Compare it to `QR-Midpoint`, not to a hypothetical calibrated version of the final controller.

### 7.5 Sensitivity and computational cost

If the reference 4-hour models are absent, generate them first:

```bash
python scripts/run_CURE_H4_W1.py
python scripts/run_CURE_H4_W2.py
python scripts/run_CURE_H4_W3.py
```

Then run:

```bash
python scripts/run_CURE_SENSITIVITY.py
python scripts/run_CURE_SCALABILITY.py
```

The sensitivity evaluation varies the change budget, storage cost weight, prediction horizon and nominal coverage. The scalability experiment measures model inference and RF decision time with precomputed features, for 1,000 to 100,000 files. Workload instances beyond 10,000 files are constructed by duplicating input features. These timings exclude data collection, feature construction, physical HDFS operations and network communication.

## 8. Reproduce the HDFS evaluation

The archived HDFS experiment covers W1, hours 120–143, with 1,000 sampled reads per hour and 30 Java clients. It evaluates seven methods (Fixed-RF2, Fixed-RF3, Fixed-RF4, Frequency, LightGBM-Only, QR-Midpoint and CURE), with three repetitions and rotated method order. The 21 method-repetition runs contain 504,000 measured requests. The preceding hour is used for warm-up.

**Use a dedicated test cluster and directory.** The replay changes HDFS replication factors and performs concurrent reads. Never run it against production data. An existing HDFS installation, the physical files named in W1's mapping, the original W1 trace archives, and the final offline action file `results/CURE_QR_W1/actions.csv.gz` are needed.

The physical dataset uses the file plan at `results/dataset_cure_plan.csv`, with 2,000 files of 16 MiB, 2,000 of 32 MiB, 4,500 of 64 MiB, 1,000 of 128 MiB and 500 of 256 MiB. The original Java builder used an existing HDFS source dataset. A different cluster must provision equivalent file paths and sizes; the builder's source directory and output settings must be checked and adapted before running it. Arbitrary replacement file names would invalidate the mapping. The logical data occupies 625 GiB and the RF3 copy volume is 1,875 GiB, excluding overhead and reserved disk space.

The Java source `HDFSPartialProfiler.java` reads byte ranges and reports local and remote read statistics. A JAR is supplied with the experimental scripts. To rebuild it on a machine with the appropriate Hadoop and Java development environment:

```bash
mkdir -p build/reader
javac -cp "$(hadoop classpath --glob)" -d build/reader scripts/HDFSPartialProfiler.java
jar cf scripts/HDFSPartialProfiler.jar -C build/reader .
```

Configure ten SSH-accessible DataNodes, Hadoop and the remote reader JAR path. The names below are examples and must be replaced with the actual test hosts. The Hadoop binary and reader JAR must be available on the remote clients; configure the local Hadoop CLI and default filesystem as well.

```bash
export CURE_DATANODES=dn01,dn02,dn03,dn04,dn05,dn06,dn07,dn08,dn09,dn10
export CURE_HADOOP_BIN=hadoop
export CURE_READER_JAR=/tmp/cure_profile/HDFSPartialProfiler.jar

IFS=, read -r -a hosts <<< "$CURE_DATANODES"
for host in "${hosts[@]}"; do
    ssh -o BatchMode=yes "$host" 'mkdir -p /tmp/cure_profile'
    scp scripts/HDFSPartialProfiler.jar "$host:$CURE_READER_JAR"
done
```

The deployment example assumes the default JAR path and that `hadoop` is on each remote host's PATH. Use an absolute path if needed. Confirm SSH authentication, the correct filesystem, available disk capacity, the experimental file paths, and RF3 initialization before replay. Consult the builder and replay scripts for the cluster-specific setup. No HDFS read or replication command is needed to analyze the archived results.

Once the test environment and data are ready, run each repetition in sequence:

```bash
python scripts/run_CURE_REAL_W1.py 1
python scripts/run_CURE_REAL_W1.py 2
python scripts/run_CURE_REAL_W1.py 3
```

The output directories are `results/CURE_REAL_W1_R1`, `results/CURE_REAL_W1_R2` and `results/CURE_REAL_W1_R3`. Each contains a window-level `summary.csv` and request-level CSV files. HDFS timings depend on the hardware, filesystem state, client scheduling and concurrent activity; new runs need not reproduce the archived timing values.

## 9. Consolidate and verify archived results

To reconstruct the HDFS aggregate from the request-level files and the window-level summaries and compare it to the archived reference:

```bash
python scripts/aggregate_CURE_HDFS.py
```

The script writes a separate `results/CURE_REAL_W1_AGGREGATED_RECOMPUTED.csv` and checks numerical agreement with `results/CURE_REAL_W1_AGGREGATED.csv` when the reference is present. It does not overwrite the reference. If verification fails, inspect the reported differences before using the reconstructed file. For a fresh experiment, use the reconstructed file as the aggregate only after checking it and retaining any archived reference separately.

The main consolidation script combines the three offline workloads, computes gains, and summarizes the three HDFS repetitions:

```bash
python scripts/consolidate_CURE_results.py
```

It produces `results/CURE_CONSOLIDATED/`:

| File | Description |
|---|---|
| `offline_summary.csv` | 33 workload-method rows (11 methods × 3 workloads) |
| `offline_gains.csv` | Relative reductions against each reference method |
| `real_statistics.csv` | Means, sample standard deviations and ranges across three repetitions |
| `real_gains.csv` | Per-repetition and aggregate HDFS gains |
| `statistical_tests.csv` | Exact paired sign-flip tests on mean response time and Holm-adjusted p-values |

The statistical unit is a complete HDFS repetition, not an individual request. There are three pairs per comparison. The minimum possible two-sided exact p-value is 0.25. These comparisons are exploratory and do not establish statistical significance at the 0.05 level.

## 10. Result directories

| Directory under `results/` | Role |
|---|---|
| `CURE_QR_W1`, `CURE_QR_W2`, `CURE_QR_W3` | Final trace-based evaluation, actions and prediction results |
| `CURE_COMPOSITE`, `CURE_HOLDOUT_V2`, `CURE_W3` | 1-hour predictors and historical calibration ablation |
| `CURE_H4_W1`, `CURE_H4_W2`, `CURE_H4_W3` | 4-hour prediction models |
| `DRFC_COMPARISON` | Adapted DRFC results |
| `CS_GREY_MARKOV_COMPARISON` | Adapted Grey-Markov results and fallback diagnostics |
| `DLPR_COMPARISON` | Adapted DLPR results and trained neural-network parameters |
| `LIGHTGBM_HYSTERESIS` | Margin selection and test results |
| `CURE_REAL_W1_R1`, `CURE_REAL_W1_R2`, `CURE_REAL_W1_R3` | Detailed HDFS measurements |
| `CURE_REAL_W1_AGGREGATED.csv` | Per-method, per-repetition HDFS aggregate |
| `CURE_SENSITIVITY` | Parameter sensitivity results and associated models |
| `CURE_SCALABILITY` | Inference and decision timing results |
| `CURE_CONSOLIDATED` | Numerical tables and statistical comparisons |
| `ibm_extended` | Source workload characterization |

### Metric definitions

- `requested_gib`: total requested data in GiB (1 GiB = 2^30 bytes).
- `remote_gib`: estimated remote read volume offline, or measured remote read bytes in the HDFS experiment.
- `migration_gib`: logical volume of replicas created in the offline controller.
- `network_gib`: offline remote read volume plus replica creation volume.
- `storage_gib`: mean replicated data volume across the evaluated windows.
- `total_cost`: offline network volume plus 0.1 times the sum of hourly replicated storage volumes in the reference configuration. This is a weighted cost measure, not a monetary bill.
- `changes`, `increases`, `decreases`: numbers of accepted RF changes.
- `unprofitable`: changes whose realized cost reduction, compared with retaining the previous RF for that window, is non-positive. This is a one-window metric, not a lifetime estimate.
- `mean_response_ms`, `p95_response_ms`, `p99_response_ms`: request-level response statistics within each HDFS method-repetition run.
- `mean_service_ms`, `p95_service_ms`: service-time statistics within each HDFS method-repetition run.
- `throughput_mib_s`: transferred MiB divided by total read replay duration, excluding RF reconfiguration time.
- `replication_seconds`: time spent in RF reconfiguration during measured windows.
- `read_and_replication_seconds`: combined read and reconfiguration time for measured windows; excludes initialization, warm-up and restoration.

For the HDFS statistics, reported means of per-repetition percentiles are not percentiles of a pooled distribution across all repetitions.

## 11. Interpretation and limits

CURE is designed to avoid unnecessary replica changes under demand uncertainty. It does not minimize every metric on every workload. Static RF2 can have a lower offline cost when demand is low, and point-prediction or fixed-margin methods can outperform CURE on particular workloads. The archived results retain these comparisons. The HDFS evaluation covers W1 and a subset of the offline methods; it does not establish physical performance on W2 or W3. Empirical interval coverage, especially for positive demand, varies across workloads.

## 12. Citation and licensing

Please cite the associated CURE manuscript when using the implementation or experimental results. Publication metadata and the final code license should be included once confirmed by the authors.

The IBM Object Store traces are third-party data. The code license does not grant rights over those traces or derived data. Prepared arrays, object mappings, trace-derived outputs and other data files may be distributed only under the applicable data terms. If a release omits these files, obtain the source archives under their original terms and use the preparation scripts. The physical source HDFS dataset is not included.

## Extended Storage Cost Analysis

### Objective

The storage cost weight (ws) defines the relative cost of storing one byte during a control window and transferring one byte over the network. It is a configurable policy parameter, not a measured monetary cost.

The equal-weight configuration (ws = 1) assigns the same unit cost to storage consumption and network transfers.

### Experimental Configuration

The extended sensitivity analysis considers seven storage weights:

- 0.01
- 0.05
- 0.1
- 0.2
- 0.5
- 1
- 2

All other parameters remain unchanged, including the trained prediction models, workloads, storage capacity, change budget, prediction horizon, and nominal interval coverage.

The analysis covers seven replication methods across three workloads, resulting in 147 method-workload-weight configurations.

A separate equal-weight evaluation includes LightGBM-Hysteresis, with its margin selected from validation data.

### Evaluation Metrics

The evaluation reports:

- Network traffic.
- Storage consumption.
- Replica creation volume.
- RF changes.
- Unprofitable RF changes.
- Unprofitable replica removals.
- Total replication cost.

To compare configurations under a common cost definition, the results also include costs computed with reference weights of 0.1 and 1.

### Main Observations

On W1, CURE reduces unprofitable replica removals compared with QR-Midpoint for storage weights from 0.01 to 1.

At ws = 0.5, the reduction reaches 96.23% (345 to 13 removals).

At ws = 1, the reduction is 86.21% (87 to 12 removals).

The differences between CURE and QR-Midpoint remain small or absent on W2 and W3.

These results show that the benefit of the uncertainty-aware removal condition depends on workload characteristics and the storage cost weight.

### Reproduction

Run the following commands from the repository root:

    python scripts/run_CURE_EQUAL_WEIGHT.py
    python scripts/run_CURE_WEIGHT_SENSITIVITY.py

No model retraining or HDFS execution is required.

Before reproduction, move the archived CURE_EQUAL_WEIGHT and CURE_WEIGHT_SENSITIVITY output directories outside the results directory to avoid overwriting the published results.

The scripts verify numerical agreement with the archived reference configurations.

### Result Files

| Path | Description |
|---|---|
| results/CURE_EQUAL_WEIGHT/summary.csv | Equal-weight results for eight methods |
| results/CURE_EQUAL_WEIGHT/comparisons.csv | Comparison with CURE |
| results/CURE_EQUAL_WEIGHT/uncertainty_diagnostics.csv | CURE and QR-Midpoint comparison |
| results/CURE_WEIGHT_SENSITIVITY/summary.csv | All 147 configurations |
| results/CURE_WEIGHT_SENSITIVITY/comparisons.csv | Pairwise comparisons with CURE |
| results/CURE_WEIGHT_SENSITIVITY/cure_only.csv | Storage weight sensitivity of CURE |
| results/CURE_WEIGHT_SENSITIVITY/cure_vs_qr.csv | Impact of the uncertainty-aware removal condition |

The original HDFS experiments and literature comparisons retain their reference storage weight of 0.1. The extended experiments are trace-based and complement the original evaluation.
