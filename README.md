# MXRot: Co-Designing Rotation-Aware Adaptive Microscaling FP4 Quantization and Acceleration for Edge LLM Inference

MXRot combines blockwise Hadamard rotation, adaptive microscaling FP4, and offline weight quantization. This repository contains a first-order GEMM simulator and portable PyTorch scripts for MXRot and the M²XFP baseline.

## GEMM simulator

Python 3.10 or newer is sufficient. The configuration template contains illustrative parameters. The simulator reports component cycle estimates for matrix multiplication, rotation, conversion, and memory traffic. It exposes several overlap assumptions so that their effect can be inspected separately.

    python simulator/gemm_sim_v1.py --config simulator/mxrot_hw_template.json --g 256 --s 32 --cases "256,256,256;512,512,512" --out gemm_results.csv

## Quantization

Install PyTorch for your device. The examples use a synthetic linear layer with separate calibration and evaluation inputs.

    python -m pip install torch
    python -m quantization.demo --method mxrot --group 32
    python -m quantization.demo --method mxrot --group 256
    python -m quantization.demo --method m2xfp --group 32

- **MXRot** uses normalized H32 on the weight and input feature axes. The AMORQ weight reference uses GPTQ compensation to evaluate candidate shared exponents and micro-formats. The activation reference uses the MXFFP exponent-count selector. Group sizes are 32, 64, 128, 256, 512, and 1024, with format selection in S32 subgroups.
- **MXFP4 and MXFFP4** are exposed in the same reference module. The available modes cover fixed E2M1, the offline weight rule, the online activation rule, and a two-format reconstruction-error oracle.
- **M²XFP** exposes the upstream MXES weight and MXEM activation pseudo-quantizers. G32 is the upstream model configuration. The tensor-level functions can be called with other supported group lengths for a controlled numerical comparison.

The quantization scripts return reconstructed tensors for numerical inspection. The examples report tensor and linear-output MSE. Full-model evaluation requires separate model checkpoints, calibration data, and an evaluation harness.

## License and upstream reference

MXRot code is under the [MIT License](LICENSE). The vendored [M²XFP baseline](quantization/m2xfp/quant_func.py) comes from the [SJTU ReArch Lab implementation](https://github.com/SJTU-ReArch-Group/M2XFP_ASPLOS26/blob/main/mxq/quantize/quant_func.py), upstream file blob 699142eeedc3a6ada30ae8554dc6b3181ee49fb1. The bundled copy initializes the lookup tables on CPU so that the existing device transfers work on either CPU or CUDA. See the [upstream license](quantization/m2xfp/LICENSE) for its copyright and terms.
