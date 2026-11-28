"""Exercise the released reference quantizers on a synthetic linear layer."""

import argparse
import json

import torch

from .amorq import quantize_weight
from .mxffp import GROUPS, h32, quantize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=int, choices=GROUPS, default=32)
    parser.add_argument("--method", choices=("mxrot", "m2xfp"), default="mxrot")
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()

    rng = torch.Generator().manual_seed(args.seed)
    width = max(64, args.group)
    weights = torch.randn(4, width, generator=rng).to(torch.bfloat16)
    calibration = torch.randn(2 * width, width, generator=rng).to(weights.dtype)
    inputs = torch.randn(8, width, generator=rng).to(weights.dtype)
    target = inputs.float() @ weights.float().T
    if args.method == "mxrot":
        rotated_weights = h32(weights)
        rotated_inputs = h32(inputs)
        weight_q = quantize_weight(weights, calibration, args.group)
        input_q = quantize(rotated_inputs, args.group)
        weight_reference, input_reference = rotated_weights, rotated_inputs
    else:
        from .m2xfp import get_quant_mxem, get_quant_mxes

        weight_q = get_quant_mxes(weights, args.group)
        input_q = get_quant_mxem(inputs, args.group)
        weight_reference, input_reference = weights, inputs

    output = input_q.float() @ weight_q.float().T
    print(json.dumps({
        "method": args.method,
        "group": args.group,
        "weight_mse": (weight_reference.float() - weight_q.float()).square().mean().item(),
        "activation_mse": (input_reference.float() - input_q.float()).square().mean().item(),
        "linear_output_mse": (target - output).square().mean().item(),
    }, indent=2))


if __name__ == "__main__":
    main()
