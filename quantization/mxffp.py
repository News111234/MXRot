"""Reference H32 and MXFFP4 pseudo-quantization for linear operators."""

from functools import lru_cache
import math

import torch
import torch.nn.functional as F

GROUPS = (32, 64, 128, 256, 512, 1024)
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@lru_cache(maxsize=16)
def _h32_matrix(device):
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    for _ in range(5):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return h / math.sqrt(32)


@torch.no_grad()
def h32(x):
    """Apply normalized H32 to consecutive blocks on the last axis."""
    if x.ndim == 0 or x.shape[-1] == 0 or x.shape[-1] % 32:
        raise ValueError("H32 requires a positive last dimension divisible by 32")
    return (x.float().reshape(-1, 32) @ _h32_matrix(x.device)).reshape_as(x).to(x.dtype)


def round_grid(magnitude, levels):
    """Round nonnegative normalized values, choosing an even code at a tie."""
    book = magnitude.new_tensor(levels)
    boundaries = (book[:-1] + book[1:]) / 2
    code = torch.bucketize(magnitude.contiguous(), boundaries)
    lower = code.clamp_max(len(boundaries) - 1)
    tied_to_odd = (code < len(boundaries)) & (magnitude == boundaries[lower]) & (code % 2 == 1)
    return book[code + tied_to_odd.long()]


@torch.no_grad()
def quantize(x, group=32, *, mode="activation"):
    """Reconstruct an MXFP4/MXFFP4 tensor in its original dtype.

    Weight mode uses local reconstruction SSE. Activation mode uses exponent
    counts from Algorithm 1. Binary-oracle mode minimizes reconstructed SSE.
    Fixed mode always uses E2M1. Padding is excluded from format selection.
    """
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}")
    if mode not in {"activation", "weight", "binary-oracle", "fixed"}:
        raise ValueError(f"Unknown selection mode {mode!r}")
    if not x.is_floating_point() or x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError("Expected a floating-point tensor with a nonempty feature axis")
    if not torch.isfinite(x).all():
        raise ValueError("Quantization requires finite inputs")

    width = x.shape[-1]
    padding = (-width) % group
    blocks = F.pad(x.float().reshape(-1, width), (0, padding)).reshape(-1, group)
    magnitude = blocks.abs()
    maximum = magnitude.amax(dim=1, keepdim=True)
    _, max_exponent = torch.frexp(maximum)
    max_exponent = max_exponent - 1
    exponent = torch.where(maximum > 0, max_exponent - 2, 0)
    if ((exponent < -127) | (exponent > 127)).any():
        raise ValueError("Shared exponent falls outside the E8M0 range")
    scale = torch.exp2(exponent.double())
    normalized = magnitude.double() / scale
    e2 = round_grid(normalized, E2M1)

    if mode == "fixed":
        selected = e2
    else:
        # E1M2 uses an effective exponent one higher than E2M1.
        e1 = normalized.round().clamp(0, 7)
        if mode == "activation":
            _, element_exponent = torch.frexp(magnitude)
            relative = element_exponent - 1 - max_exponent
            count1 = ((relative == 0) & (magnitude > 0)).reshape(-1, group // 32, 32).sum(dim=2)
            count2 = (((relative == -2) | (relative == -3)) & (magnitude > 0))
            count2 = count2.reshape(-1, group // 32, 32).sum(dim=2)
            use_e1 = count1.square() > count2
        else:
            if mode == "weight":
                error1, error2 = normalized - e1, normalized - e2
            else:
                error1 = magnitude - (e1 * scale).to(x.dtype).double()
                error2 = magnitude - (e2 * scale).to(x.dtype).double()
            loss1 = error1.square().reshape(-1, group // 32, 32).sum(dim=2)
            loss2 = error2.square().reshape(-1, group // 32, 32).sum(dim=2)
            use_e1 = loss1 < loss2
        selected = torch.where(use_e1.repeat_interleave(32, dim=1), e1, e2)
    value = selected * scale
    signed = torch.where((blocks < 0) & (selected != 0), -value, value)
    return signed.reshape(-1, width + padding)[:, :width].reshape_as(x).to(x.dtype)
