# Benchmarks and verification results

The four saved Studio runs contain one global real-arithmetic proof and three programs with known counterexamples. The snapshot was generated on **23 November 2026 at 09:37 UTC**, using GlassBox 0.2.0, Python 3.11.9, ONNX Runtime 1.32.0 and Z3 5.4.1. Each model link below opens the run that supplies its certificate, code and measured timings. [Machine-readable summary](../studio/demo-data/benchmarks_summary.json)

## What each run established

| Saved run | Task (inputs → outputs) | Parameters | Certificate status | Solver result | Regimes | AST nodes |
| --- | --- | ---: | --- | --- | ---: | ---: |
| [`drone_altitude_pid`](../studio/demo-data/runs/drone_altitude_pid.json) | Regression (3 → 1) | 189 | `PROVEN_REAL_GLOBAL` | UNSAT | 9 | 134 |
| [`cartpole_policy`](../studio/demo-data/runs/cartpole_policy.json) | Classification (4 → 2) | 242 | `COUNTEREXAMPLE_FOUND` | SAT | 3 | 107 |
| [`reactor_safety_guard`](../studio/demo-data/runs/reactor_safety_guard.json) | Classification (4 → 3) | 289 | `COUNTEREXAMPLE_FOUND` | SAT | 30 | 1,589 |
| [`nonlinear_actuator`](../studio/demo-data/runs/nonlinear_actuator.json) | Regression (3 → 2) | 746 | `COUNTEREXAMPLE_FOUND` | Skipped | 12 | 945 |

For the drone model, Z3 discharged all nine leaves with an absolute error tolerance of 0.05 across the declared domain. Its proof covers rational arithmetic on the extracted network and program. The floating-point deployments have separate sampled checks.

The CartPole and reactor runs each found a class disagreement satisfying their configured score margin (0.15 and 0.10, respectively). The nonlinear actuator used adversarial search and found an output error above 0.05.

| Saved run | Evaluation samples | Agreement | Largest observed absolute error | Mean absolute error | Witnesses across iterations |
| --- | ---: | ---: | ---: | ---: | ---: |
| `drone_altitude_pid` | 5,662 | 100.000% | 0.034540 | 0.002690 | 4 |
| `cartpole_policy` | 4,413 | 99.977% | 8.151106 | 1.195487 | 60 |
| `reactor_safety_guard` | 5,264 | 92.857% | 20.010329 | 1.942102 | 198 |
| `nonlinear_actuator` | 6,083 | 99.671% | 0.147855 | 0.008746 | 180 |

Agreement counts samples within tolerance for regression and matching predicted classes for classification. Absolute error uses model outputs, including classifier scores. Witnesses accumulate across synthesis iterations. All four logged drone witnesses were repaired in the saved program.

## CPU inference timings

These are historical CPU measurements from the saved Studio runs, not guarantees of speed or equivalence for a new model. The snapshot records software versions and the C compiler (`ziglang cc`, `-O3`), but not the CPU model. The [machine-readable ledger](../studio/demo-data/benchmarks_summary.json) retains the full rows, artifact sizes, and original timing fields.

### Single-sample call latency (batch 1)

Values are **p50 / p95 / p99 in µs per call**, with 100 warm-ups and 2,000 timed calls by default. Each call handles one sample, so compare entries across a row for batch-one use. Inputs and, where applicable, C buffers are prepared before timing. These measurements include different invocation paths: the ONNX/PyTorch entries run the original network or its reconstruction, while the emitted Python/C99 entries run a synthesized program that may disagree with the network. C99 here includes the Python-to-C `ctypes` call.

| Saved run | ONNX Runtime | PyTorch eager | Emitted Python | C99 via ctypes |
| --- | ---: | ---: | ---: | ---: |
| `drone_altitude_pid` | 8.7 / 25.2 / 38.703 | 23.85 / 56.5 / 91.315 | 0.3 / 0.4 / 0.5 | 0.5 / 0.9 / 1.2 |
| `cartpole_policy` | 9 / 9.605 / 32.603 | 22.9 / 57.2 / 96.807 | 0.4 / 0.7 / 0.8 | 0.7 / 0.8 / 0.9 |
| `reactor_safety_guard` | 6.3 / 9.7 / 24.703 | 16 / 26 / 59.011 | 0.7 / 0.9 / 1.2 | 0.5 / 0.8 / 0.8 |
| `nonlinear_actuator` | 8.7 / 9.6 / 10.012 | 16 / 25.205 / 53.701 | 0.5 / 0.8 / 0.9 | 0.7 / 0.8 / 3.001 |

### Batch-64 throughput

Throughput is measured from elapsed wall time, with 25 warm-ups and 250 timed batches by default. The snapshot only measured ONNX Runtime at batch 64. There is no batch-64 comparison with emitted Python or C99; single-sample timings cannot fill that gap.

| Saved run | ONNX Runtime, batch 64 (samples/s) |
| --- | ---: |
| `drone_altitude_pid` | 5,921,978 |
| `cartpole_policy` | 5,432,568 |
| `reactor_safety_guard` | 5,771,798 |
| `nonlinear_actuator` | 7,732,831 |

### Native C99 loop (separate measurement)

Each data point is a loop average, not latency from a caller delivering one sample. The harness repeats evaluations inside C and times 25 such loops, amortizing the Python call and timer overhead across thousands of evaluations. Use this row to understand tight-loop throughput, not as a speedup versus Python-invoked ONNX Runtime.

| Saved run | Median loop average (ns/evaluation) | Samples/s |
| --- | ---: | ---: |
| `drone_altitude_pid` | 3.51 | 284,835,365 |
| `cartpole_policy` | 3.16 | 312,773,677 |
| `reactor_safety_guard` | 6.5 | 167,504,188 |
| `nonlinear_actuator` | 4.14 | 239,900,202 |

### What the numerical differences mean

Maximum differences in the timing ledger are sampled checks, not bounds. ONNX Runtime and PyTorch compare against the loaded ONNX model; emitted Python and C99 compare against the decompiled intermediate representation (IR). A tiny C99-to-IR difference means the emitter matches the synthesized program on those samples. It does not show that the synthesized program matches ONNX. Use the certificate and the agreement results above for the separate IR-to-ONNX comparison. [Benchmark harness](../src/glassbox/benchmark.py)

## Reproduce measurements locally

For a supported ONNX model and its emitted GlassBox IR, use:

```sh
glassbox bench /path/to/model.onnx /path/to/program.ir.json
```

Record your CPU, software versions, compiler and flags with the results. Compare matching call modes and batch sizes first; keep native-loop results separate. The [snapshot generation script](../scripts/generate_demo_artifacts.py) reproduces the full model-zoo workflow and updates tracked data files.
