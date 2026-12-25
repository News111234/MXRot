# System-Level Evaluation

## Environment

- Python 3.10+
- GCC / G++ with C++11 support (cycle replay)
- Matplotlib (optional plotting)

## Scripts

Run from the repository root:

```bash
python system_simulator/reproduce_fig15.py
python system_simulator/replay.py --verify --verify-model
```

For an individual GEMM (M, N, K):

```bash
python system_simulator/replay.py 33 96 4096
```

## Files

| Path | Description |
| --- | --- |
| [src/](src/) | C++ cycle model and DDR timing policy |
| [inputs/](inputs/) | Archived workloads, cycle counters, system configuration and calibrated energy records |
| [System configuration and energy ledger](inputs/baseline_energy.json) | Input parameters and baseline energy records |
| [reference/](reference/) | Reference outputs and RTL/model regression records |
| [replay.py](replay.py) | Cycle replay and regression checks |
| [reproduce_fig15.py](reproduce_fig15.py) | Aggregate archived timing and energy data |
