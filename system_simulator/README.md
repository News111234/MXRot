# MXRot system-level performance reproduction

This directory contains the frozen cycle-level MXRot model, workload plans, calibrated latency/energy inputs and aggregation scripts used to reproduce the numerical source data of **Figure 15**.

## Environment

- Python 3.10+ (standard library for numerical reproduction)
- GCC / G++ with C++11 support (for cycle replay)
- Matplotlib (optional, to render the comparison chart)

No GPU or commercial EDA installation is needed for the commands below.

## Reproduction commands

Run from the repository root:

```bash
python system_simulator/reproduce_fig15.py
python system_simulator/replay.py --verify --verify-model
```

The first command reconstructs the six-model speedup and energy-efficiency data from the archived workload and calibrated inputs. It checks the result against the independently stored reference data and writes `system_simulator/outputs/figure15_source.csv` and `figure15_reproduced.json`.

To additionally render the source data as a PDF:

```bash
python -m pip install matplotlib
python system_simulator/reproduce_fig15.py --plot
```

To replay an individual matrix multiplication (dimensions M, N, K):

```bash
python system_simulator/replay.py 33 96 4096
```

The replay command compiles the C++ model and reports cycle, DMA request, controller, FIFO and DDR timing counters. The two verification options compare against the archived RTL and additional scheduling regression cases. A one-cycle completion-count adjustment is applied only when comparing replay with the archived hardware convention.

## Directory structure

```text
system_simulator/
├── src/                       # Frozen C++ cycle model and DDR timing policy
├── inputs/
│   ├── workloads.json          # Six-model prefill/decode GEMM plans and cycle records
│   ├── baseline_cycles.json    # Baseline operation counts and per-shape cycle counters
│   ├── baseline_304kib.json    # Calibrated system energy ledger
│   └── shape_energy.json       # Per-shape calibrated energy records
├── reference/                 # RTL/model regression and paper figure reference results
├── replay.py                  # Compile, run and verify the cycle model
└── reproduce_fig15.py         # Recompute normalized Figure 15 numerics
```

## Evaluation configuration

- 500 MHz accelerator clock, common 64-bit DDR interface; SRAM configuration and energy coefficients are recorded in the [calibrated input ledger](inputs/baseline_304kib.json).
- Six LLMs: LLaMA-2-7B, LLaMA-3-8B, Falcon-7B, Mistral-7B-v0.3, OPT-6.7B and LLaMA-2-13B.
- 4,096-token prefill and one decode step, with the linear-layer workload and language-model head counted according to the archived plans.
- Cycle counts include accelerator scheduling, data residency and memory request/response behavior.
- Energy is aggregated from the calibrated Core, Buffer, DRAM and Static energy ledgers.
- MX-OliVe is the normalization baseline. Model-average results are arithmetic means of the per-model ratios.

The numerical reproduction first accumulates the original and updated MXRot shape replay counts, reconstructs total energy using the original ledger plus the per-shape energy changes, and computes baseline-relative speedup and energy efficiency. The baseline counters and energy inputs are the frozen results of the evaluation workflow (RTL/CACTI/DRAMPower calibration); their original source entries are retained as input data to avoid requiring commercial tools for numerical reproduction.

The expected six-model mean is approximately **3.21× speedup and 2.66× energy efficiency** relative to MX-OliVe. These are reproduced from the input ledger, not substituted as constants in the calculation.

