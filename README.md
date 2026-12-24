# MXRot: Rotation-Based Adaptive Microscaling Quantization for Efficient LLM Inference

## Overview

MXRot is a rotation-aware microscaling FP4 quantization and hardware co-design framework for efficient large language model (LLM) inference. It decouples local processing from shared-exponent grouping, allowing larger quantization groups without increasing the granularity of online rotation and format selection.

The main components are:

- **Blockwise Hadamard rotation (H32):** normalized 32-element rotation is applied along the input-feature dimension to both weights and activations. Weights are rotated offline, while activations are rotated at the input of linear operators.
- **Rotation-driven dual-format adaptation:** fixed 32-element subblocks select between E1M2 and E2M1. Multiple subblocks can share one exponent, with supported group sizes `G = 32, 64, 128, 256, 512, 1024`. The activation reference uses relative-exponent counts for format selection.
- **AMORQ (Adaptive Micro-format Orthogonal-Rotation Quantization):** the offline weight reference combines shared-exponent and micro-format selection with second-order quantization error compensation in the rotated basis.

This repository provides portable PyTorch reference quantizers, a GEMM performance estimator, and the system-level cycle replay and calibrated evaluation inputs for the paper's Figure 15.

## Repository Structure

```text
MXRot/
├── quantization/
│   ├── amorq.py                 # Offline weight quantization and compensation
│   ├── mxffp.py                 # H32, MXFP4 and MXFFP4 reference quantizers
│   ├── demo.py                  # Synthetic linear-layer numerical evaluation
│   └── m2xfp/                   # Upstream M²XFP baseline quantizers
├── simulator/
│   ├── gemm_sim_v1.py           # First-order GEMM performance estimator
│   └── mxrot_hw_template.json   # Illustrative hardware configuration
├── system_simulator/            # Paper system-level cycle replay and Figure 15 reproduction
├── LICENSE
└── README.md
```

| Component | Purpose |
| --- | --- |
| [`quantization/`](quantization) | Rotation, FP4 pseudo-quantization, offline weight optimization and numerical error evaluation |
| [`simulator/`](simulator) | Component cycle and memory-traffic estimation for GEMM workloads |
| [`system_simulator/`](system_simulator) | Cycle replay, six-model workload and calibrated energy inputs, Figure 15 reproduction |

## Environment

The released reference examples were tested with the following environment:

```text
Python        3.12.7
PyTorch       2.13.0 (CPU build)
```

The GEMM estimator and system-level numerical reproduction require no third-party Python packages; the cycle replay requires G++ with C++11 support. The synthetic quantization demos do not require a GPU. The reference quantizers can also be used with CUDA-enabled PyTorch installations.

### Full-model evaluation environment

MXRot full-model evaluation was performed on the following GPU:

```text
NVIDIA GeForce RTX 5090 (32 GB)
```

The separate LLM evaluation workflow uses PyTorch, Hugging Face Transformers, Datasets and the LM Evaluation Harness. One recorded zero-shot evaluation configuration used:

```text
Transformers  4.47.0
Datasets      3.6.0
lm-eval       0.4.4
```

These are full-model evaluation dependencies, not requirements for the standalone reference demos. Select a CUDA-enabled PyTorch build compatible with the installed GPU and driver when running model-scale experiments.

## Installation

Clone the repository and enter its root directory:

```bash
git clone https://github.com/News111234/MXRot.git
cd MXRot
```

Python 3.10 or newer is recommended. The GEMM estimator uses only the Python standard library. For the quantization examples, install PyTorch for your device:

```bash
python -m pip install torch
```

## Model and Dataset Preparation

The standalone demos generate their own inputs, so no pretrained model or dataset download is needed for the quick start.

For integration into a full-model evaluation harness, prepare the desired LLM checkpoint and tokenizer, a calibration dataset, and an evaluation dataset (e.g., WikiText-2 for perplexity). Apply weight and input-activation quantization at the linear operators, keeping the dataset split, context length, scoring procedure, forward precision and random seed consistent when comparing methods.

## Quantization and Numerical Evaluation

Run the reference quantizers on a synthetic linear layer using separate calibration and evaluation inputs:

```bash
python -m quantization.demo --method mxrot --group 32
python -m quantization.demo --method mxrot --group 256
python -m quantization.demo --method m2xfp --group 32
```

Each run reports weight MSE, activation MSE and linear-output MSE. The default random seed is 73; use `--seed` to change it.

The available quantization components include:

- **MXRot:** H32, adaptive E1M2/E2M1 quantization and AMORQ offline weight optimization.
- **MXFP4 / MXFFP4:** fixed E2M1, reconstruction-error-based weight selection, exponent-count-based activation selection and a two-format reconstruction-error oracle, available through [`mxffp.py`](quantization/mxffp.py).
- **M²XFP:** upstream MXES weight and MXEM activation pseudo-quantizers. G32 is the upstream model configuration; other supported group lengths can be used at the tensor level for controlled comparisons.

The scripts return reconstructed floating-point tensors for numerical inspection rather than packed FP4 tensors or native low-bit GEMM kernels. Full-model perplexity and task evaluation require separate model checkpoints, calibration data and an evaluation harness.

## GEMM Performance Estimation

The estimator compares MXFP, MXFFP and MXRot under configurable GEMM shapes, grouping parameters and hardware assumptions. For example:

```bash
python simulator/gemm_sim_v1.py --config simulator/mxrot_hw_template.json --g 256 --s 32 --cases "256,256,256;512,512,512" --out gemm_results.csv
```

- `--g`: shared-exponent group size.
- `--s`: adaptive format subblock size (32 in the provided template).
- `--cases`: semicolon-separated GEMM shapes in `M,N,K` order.
- `--out`: output CSV file.

The CSV includes cycle estimates for matrix multiplication, rotation, format conversion and minimum DRAM traffic, as well as estimates under different overlap assumptions.

The hardware JSON template is intended for exploratory GEMM estimates. For the paper's calibrated cycle and energy results, use the system-level reproduction workflow below.

## System-Level Performance Reproduction (Figure 15)

The paper's system-level performance evaluation uses the frozen MXRot C++ cycle replay, six-model workload plans, RTL regression records, and calibrated energy inputs in [`system_simulator/`](system_simulator/). Reproduce the source data and verify the hardware timing model:

```bash
python system_simulator/reproduce_fig15.py
python system_simulator/replay.py --verify --verify-model
```

The first command generates `figure15_source.csv` and `figure15_reproduced.json` under `system_simulator/outputs/`. The second compiles the C++ model and verifies the archived RTL cycles and DMA read/write counts. To render the figure, install Matplotlib and add `--plot` to the first command.

The evaluation covers 4,096-token prefill and one decode step on six LLMs, with performance and component energy normalized to MX-OliVe. The reproduced six-model averages are **3.21× speedup and 2.66× energy efficiency** for MXRot relative to MX-OliVe.

See the [system simulator README](system_simulator/README.md) for the configuration, input records and individual GEMM replay commands.

## Reproduction Guide

| Experiment or component | Entry point |
| --- | --- |
| H32 rotation and FP4 format selection | [`quantization/mxffp.py`](quantization/mxffp.py) |
| AMORQ offline weight quantization | [`quantization/amorq.py`](quantization/amorq.py) |
| M²XFP numerical baseline | [`quantization/m2xfp/`](quantization/m2xfp) |
| Tensor and linear-output MSE | [`quantization/demo.py`](quantization/demo.py) |
| GEMM cycle and traffic estimates | [`simulator/gemm_sim_v1.py`](simulator/gemm_sim_v1.py) |
| Hardware configuration | [`simulator/mxrot_hw_template.json`](simulator/mxrot_hw_template.json) |
| Figure 15 numerical reproduction | [`system_simulator/reproduce_fig15.py`](system_simulator/reproduce_fig15.py) |
| RTL-aligned cycle replay | [`system_simulator/replay.py`](system_simulator/replay.py) |

The released demos use synthetic inputs; the system-level reproduction uses the included archived cycle counters, workload plans, and calibrated energy records.

## Citation

If you use MXRot or its reference implementations in your research, please cite the MXRot project. The complete paper citation will be provided when bibliographic information is available.

## License and Upstream Reference

MXRot code is under the [MIT License](LICENSE). The vendored [M²XFP baseline](quantization/m2xfp/quant_func.py) comes from the [SJTU ReArch Lab implementation](https://github.com/SJTU-ReArch-Group/M2XFP_ASPLOS26/blob/main/mxq/quantize/quant_func.py), upstream file blob `699142eeedc3a6ada30ae8554dc6b3181ee49fb1`. The bundled copy initializes the lookup tables on CPU so that the existing device transfers work on either CPU or CUDA. See the [upstream license](quantization/m2xfp/LICENSE) for its copyright and terms.

Model weights and datasets are not distributed in this repository and remain subject to their respective licenses.

## Acknowledgements

We thank the developers of PyTorch, Hugging Face Transformers, Datasets and the LM Evaluation Harness, as well as the authors of M²XFP and related open-source quantization implementations.
