"""Portable PyTorch AMORQ reference with the experiment's candidate ordering."""

import torch

from .mxffp import E2M1, GROUPS, h32

BOOKS = {0: [4.0 + j / 2 for j in range(8)], 1: list(range(8)),
         2: list(E2M1), 3: [0, .0625, .125, .25, .5, 1, 2, 4]}
_CAND_CACHE = {}
_BOOK_CACHE = {}

def _round4_torch(z, fmt):
    """Round into either micro-format and return magnitude and code."""
    q2 = torch.where(z > 0.25, 0.5, 0.0)
    c2 = torch.where(z > 0.25, 1, 0)
    q2 = torch.where(z >= 0.75, 1.0, q2)
    c2 = torch.where(z >= 0.75, 2, c2)
    q2 = torch.where(z > 1.25, 1.5, q2)
    c2 = torch.where(z > 1.25, 3, c2)
    q2 = torch.where(z >= 1.75, 2.0, q2)
    c2 = torch.where(z >= 1.75, 4, c2)
    q2 = torch.where(z > 2.5, 3.0, q2)
    c2 = torch.where(z > 2.5, 5, c2)
    q2 = torch.where(z >= 3.5, 4.0, q2)
    c2 = torch.where(z >= 3.5, 6, c2)
    q2 = torch.where(z > 5.0, 6.0, q2)
    c2 = torch.where(z > 5.0, 7, c2)

    lower = torch.floor(z)
    rem = z - lower
    even = lower.to(torch.int32) & 1
    q1 = torch.clamp(lower + ((rem > 0.5) | ((rem == 0.5) & (even != 0))).to(torch.float64), 0.0, 7.0)
    c1 = q1.to(torch.int32)

    q = torch.where(fmt == 2, q2, q1)
    c = torch.where(fmt == 2, c2, c1)
    return q, c

def _eval_candidates_ref(w_blk, u_blk, cand_scale, cand_fmt, cand_valid, out_dtype):
    """Accumulate each candidate grid’s GPTQ compensation cost."""
    r, c = cand_fmt.shape
    work = w_blk.float()[:, None, :].expand(r, c, 32).clone()
    scale = cand_scale.double()
    fmt = cand_fmt.to(torch.int32)
    loss = torch.zeros((r, c), device=w_blk.device, dtype=torch.float32)
    codes = torch.empty((r, c, 32), device=w_blk.device, dtype=torch.uint8)
    errs = torch.empty((r, c, 32), device=w_blk.device, dtype=torch.float32)

    for step in range(32):
        x = work[:, :, step]
        level, code = _round4_torch(x.double().abs() / scale, fmt)
        value = (level * scale).to(out_dtype).float()
        value = torch.where(x < 0, -value, value)
        code = (code + 8 * (x < 0).to(torch.int32)).to(torch.uint8)
        err = (x - value) / u_blk[step, step].float()
        loss += err * err
        codes[:, :, step] = code
        errs[:, :, step] = err
        if step < 31:
            work[:, :, step + 1:] -= err[:, :, None] * u_blk[step, step + 1:][None, None, :]

    loss = torch.where(cand_valid, loss, torch.full_like(loss, float('inf')))
    return loss, codes, errs

def _fast_decode(codes, scale, formats, out_dtype):
    """Reconstruct selected signed FP4 codes."""
    dev = codes.device
    book = _BOOK_CACHE.get(dev)
    if book is None:
        book = torch.tensor([BOOKS[f] for f in range(4)], dtype=torch.float64, device=dev)
        _BOOK_CACHE[dev] = book
    f = formats.repeat_interleave(32, 1).long()
    q = book[f, codes.bitwise_and(7).long()] * scale.repeat_interleave(32, 1)
    q = torch.where(codes.bitwise_and(8) != 0, -q, q)
    return q.to(out_dtype)

def _build_candidates(w_blk, offsets=(0, -1, 1), fmts=(2, 1)):
    """Build (R, C) candidate scales, formats, and hardware validity masks."""
    amax = w_blk.abs().amax(dim=1)
    is_zero = amax == 0
    _, exp_frexp = torch.frexp(amax)
    em = torch.where(
        is_zero,
        torch.full_like(exp_frexp, -126),
        exp_frexp - 1,
    )
    base = (em - 2).clamp(-127, 127).to(torch.int32)

    key = (w_blk.device, offsets, fmts)
    cached = _CAND_CACHE.get(key)
    if cached is None:
        pairs = [(off, f) for off in offsets for f in fmts]
        off_t = torch.tensor([p[0] for p in pairs], device=w_blk.device, dtype=torch.int32)[None, :]
        fmt_t = torch.tensor([p[1] for p in pairs], device=w_blk.device, dtype=torch.int32)[None, :]
        _CAND_CACHE[key] = (off_t, fmt_t)
    else:
        off_t, fmt_t = cached

    cand_exp = base[:, None] + off_t
    cand_fmt = fmt_t.expand(w_blk.shape[0], -1)
    cand_valid = (cand_exp >= -127) & (cand_exp <= 127) & ~((cand_fmt == 1) & (cand_exp + 1 > 127))
    cand_exp_clamped = cand_exp.clamp(-127, 127)
    cand_scale = torch.exp2(cand_exp_clamped.double())
    return cand_exp_clamped, cand_scale, cand_fmt, cand_valid

def _solve(weight, upper, group):
    rows, width = weight.shape
    assert group in (32, 64, 128, 256, 512, 1024)
    assert width % 32 == 0 and upper.shape == (width, width)
    work = weight.float().clone()
    codes = torch.empty_like(weight, dtype=torch.uint8)
    formats = torch.empty((rows, width // 32), device=weight.device, dtype=torch.uint8)
    main = torch.empty((rows, (width + group - 1) // group), device=weight.device, dtype=torch.int16)
    row = torch.arange(rows, device=weight.device)
    fmt = torch.tensor([2, 1], device=weight.device, dtype=torch.int32).expand(3 * rows, 2)
    which = torch.arange(3 * rows, device=weight.device)

    for start in range(0, width, group):
        end = min(start + group, width)
        size = end - start
        outer = work[:, start:end]
        # Candidate order is 0, -1, +1. Build exponents using the entire outer group.
        exponents, scale, _, valid = _build_candidates(outer, fmts=(2,))
        scales = scale.reshape(-1, 1).expand(-1, 2)
        legal = valid.reshape(-1, 1) & ((fmt == 2) | (exponents.reshape(-1, 1) < 127))
        states = outer[:, None, :].expand(-1, 3, -1).reshape(3 * rows, size).contiguous()
        errors = torch.empty_like(states)
        group_codes = torch.empty_like(states, dtype=torch.uint8)
        group_formats = torch.empty((3 * rows, size // 32), device=weight.device, dtype=torch.uint8)
        scores = torch.zeros((3 * rows,), device=weight.device)
        for offset in range(0, size, 32):
            j = start + offset
            sl = slice(offset, offset + 32)
            losses, cb, eb = _eval_candidates_ref(states[:, sl], upper[j:j+32, j:j+32],
                                     scales, fmt, legal, weight.dtype)
            pick = losses.argmin(dim=1)
            residual = eb[which, pick]
            scores += losses[which, pick]
            errors[:, sl] = residual
            group_codes[:, sl] = cb[which, pick]
            group_formats[:, offset//32] = fmt[which, pick]
            if j + 32 < end:
                states[:, offset+32:].addmm_(residual, upper[j:j+32, j+32:end], alpha=-1.)
        pick = scores.reshape(rows, 3).argmin(dim=1)
        winner = row * 3 + pick
        main[:, start//group] = exponents[row, pick]
        formats[:, start//32:end//32] = group_formats[winner]
        codes[:, start:end] = group_codes[winner]
        if end < width:
            work[:, end:].addmm_(errors[winner], upper[start:end, end:], alpha=-1.)

    expanded = torch.exp2(main.double()).repeat_interleave(group//32, 1)[:, :width//32]
    decoded = _fast_decode(codes, expanded, formats, weight.dtype)
    assert torch.isfinite(decoded).all()
    return decoded, codes, main, formats

@torch.no_grad()
def quantize_weight(weight, calibration_inputs, group=32, damping=0.01, chunk_rows=128):
    """Quantize a linear weight matrix after H32 using rotated calibration inputs.

    Both tensors must share the input width and device. The returned tensor is
    in the rotated basis and is consumed with H32-rotated activations.
    Calibration rows must represent the input to this linear operator.
    """
    if group not in GROUPS or damping <= 0 or chunk_rows < 1:
        raise ValueError("Expected a supported group, positive damping and chunk size")
    if weight.ndim != 2 or calibration_inputs.ndim != 2 or weight.shape[0] == 0:
        raise ValueError("Expected nonempty weight and calibration matrices")
    if weight.shape[1] != calibration_inputs.shape[1] or weight.device != calibration_inputs.device:
        raise ValueError("Weights and calibration inputs must share width and device")
    if calibration_inputs.shape[0] == 0:
        raise ValueError("At least one calibration row is required")
    inputs = h32(calibration_inputs).float()
    rotated = h32(weight)
    hessian = inputs.T @ inputs / inputs.shape[0]
    regularizer = damping * hessian.diagonal().mean()
    if not torch.isfinite(hessian).all() or regularizer <= 0:
        raise ValueError("Calibration must provide finite, nonzero input energy")
    hessian.diagonal().add_(regularizer)
    chol = torch.linalg.cholesky(hessian)
    upper = torch.linalg.cholesky(torch.cholesky_inverse(chol), upper=True).contiguous()
    return torch.cat([_solve(rows, upper, group)[0] for rows in rotated.split(chunk_rows)])
