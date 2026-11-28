#!/usr/bin/env python3
"""MXFP / MXFFP / MXRot GEMM first-order performance estimator.

This is intentionally NOT a calibrated cycle-accurate simulator. It provides
component cycle budgets, an ideal-overlap LOWER BOUND, and a serial sum
REFERENCE. It does not establish an observed hardware speedup. Populate the
hardware JSON using measured RTL latency, II and synthesis timing.

Usage:
  python gemm_sim_v1.py --config mxrot_hw_template.json --g 256 --s 32 \
      --cases '256,256,256;512,512,512;1024,1024,1024' --out result.csv
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path


def ceildiv(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError(f"Divisor must be positive: {b}")
    return (a + b - 1) // b


def waves(n: int, engines: int, ii: int, latency: int = 0) -> int:
    if n <= 0:
        return 0
    return max(0, ceildiv(n, engines) - 1) * ii + ii + max(0, latency - ii)


def mib(a: int) -> float:
    return a / (1024**2)


def check_positive(spec: dict, keys: list[str], label: str) -> None:
    for key in keys:
        if spec.get(key, 0) <= 0:
            raise ValueError(f"{label}.{key} must be > 0")


def evaluate(M: int, N: int, K: int, G: int, S: int, shared: dict,
             name: str, spec: dict) -> dict:
    if min(M, N, K, G, S) <= 0:
        raise ValueError("M,N,K,G,S must be positive")
    if G % S:
        raise ValueError("This v1 expects G to be an integer multiple of S")
    R = spec.get('rotation_R', 32)
    if spec['rotation_enabled'] and (R <= 0 or K % R):
        raise ValueError(f"MXRot requires K divisible by rotation_R={R} in v1")

    check_positive(shared, ['tile_m', 'tile_n', 'tile_k', 'mac_per_tg_cycle',
                            'dram_bandwidth_gbps', 'activation_input_bytes_per_elem',
                            'output_bytes_per_elem'], 'shared')
    check_positive(spec, ['frequency_mhz', 'parallel_tgs', 'converter_engines',
                          'converter_ii_cycles', 'converter_subblock_S'], name)
    if S != spec['converter_subblock_S']:
        raise ValueError(f"{name}: requested S={S} must match converter_subblock_S")

    tm, tn, tk = shared['tile_m'], shared['tile_n'], shared['tile_k']
    mtiles, ntiles, ktiles = ceildiv(M, tm), ceildiv(N, tn), ceildiv(K, tk)
    macs = M * N * K
    padded_macs = mtiles * ntiles * ktiles * tm * tn * tk
    tile_tasks = mtiles * ntiles * ktiles
    mac_ii = ceildiv(tm * tn * tk, shared['mac_per_tg_cycle'])
    mac_task_cycles = mac_ii + shared.get('mac_task_setup_cycles', 0)
    # Every TG computes one tile task at a time. No inter-TG task contention modeled.
    mac_cycles = ceildiv(tile_tasks, spec['parallel_tgs']) * mac_task_cycles + spec.get('mac_pipeline_latency_cycles', 0)

    # Activation rotation happens ONCE per (row, R) block at a Linear input;
    # there is no rotation of pre-rotated, offline-quantized weights at runtime.
    rot_blocks = 0
    rot_cycles = 0
    if spec['rotation_enabled']:
        check_positive(spec, ['rotation_engines', 'rotation_ii_cycles',
                              'rotation_R'], name)
        rot_blocks = M * (K // R)
        rot_cycles = waves(rot_blocks, spec['rotation_engines'],
                           spec['rotation_ii_cycles'], spec.get('rotation_latency_cycles', 0))

    # Activation quantization. G = exponent-sharing group, S = format sub-block.
    # Converter service accounts for per-S throughput plus per-G exponent/metadata
    # overhead; group setup cycles must be MEASURED, not guessed for a paper.
    subblocks_per_row = ceildiv(K, S)
    groups_per_row = ceildiv(K, G)
    conv_subblocks = M * subblocks_per_row
    conv_groups = M * groups_per_row
    conv_cycles = (
        waves(conv_subblocks, spec['converter_engines'], spec['converter_ii_cycles'],
              spec.get('converter_latency_cycles', 0))
        + ceildiv(conv_groups, spec['converter_engines']) * spec.get('converter_group_setup_cycles', 0)
    )

    # Idealized DRAM lower-bound traffic: W read ONCE per GEMM, BF16 activations
    # read once, BF16 outputs written once. No repeats, spills or cache misses.
    # A conversion metadata is generated on-chip; W metadata stored with weights.
    weight_bits = N * K * spec.get('weight_bits', 4)
    weight_payload_bytes = ceildiv(weight_bits, 8)
    weight_exp_bytes = N * groups_per_row * spec.get('shared_exp_bytes_per_group', 1)
    weight_cfg_bits = N * subblocks_per_row * spec.get('config_bits_per_subblock', 0)
    weight_hier_bits = N * subblocks_per_row * spec.get('hier1_bits_per_subblock', 0)
    weight_metadata_bytes = weight_exp_bytes + ceildiv(weight_cfg_bits + weight_hier_bits, 8)
    a_read_bytes = M * K * shared['activation_input_bytes_per_elem']
    output_bytes = M * N * shared['output_bytes_per_elem']
    total_bytes = weight_payload_bytes + weight_metadata_bytes + a_read_bytes + output_bytes
    mem_bytes_per_cycle = shared['dram_bandwidth_gbps'] * 1000 / spec['frequency_mhz']
    mem_cycles = math.ceil(total_bytes / mem_bytes_per_cycle)

    # Two explicitly distinct assumptions; no claim of actual cycle accuracy.
    ideal_overlap = max(mac_cycles, rot_cycles, conv_cycles, mem_cycles)
    all_serial = mac_cycles + rot_cycles + conv_cycles + mem_cycles
    # Another optional pipeline assumption: rotation and conversion are serial,
    # but the aggregate preprocessing, memory and GEMM may overlap.
    preproc_serial_overlap = max(mac_cycles, rot_cycles + conv_cycles, mem_cycles)
    cycle_ns = 1000 / spec['frequency_mhz']
    return {
        'design': name, 'M': M, 'N': N, 'K': K, 'G': G, 'S': S,
        'freq_MHz': spec['frequency_mhz'], 'parallel_TG': spec['parallel_tgs'],
        'MAC_tasks': tile_tasks, 'useful_MAC': macs,
        'padded_MAC': padded_macs,
        'tiling_utilization_pct': round(100 * macs / padded_macs, 3),
        'rotation_blocks_R': rot_blocks,
        'conversion_subblocks_S': conv_subblocks,
        'conversion_groups_G': conv_groups,
        'mac_cycles': mac_cycles, 'rotation_cycles': rot_cycles,
        'conversion_cycles': conv_cycles, 'dram_min_cycles': mem_cycles,
        'ideal_overlap_cycles_LB': ideal_overlap,
        'serial_preprocess_overlap_cycles_est': preproc_serial_overlap,
        'serial_sum_cycles_reference': all_serial,
        'ideal_overlap_us_LB': round(ideal_overlap * cycle_ns / 1000, 3),
        'serial_preprocess_overlap_us_est': round(preproc_serial_overlap * cycle_ns / 1000, 3),
        'serial_sum_us_reference': round(all_serial * cycle_ns / 1000, 3),
        'weight_data_MiB': round(mib(weight_payload_bytes), 6),
        'weight_metadata_MiB': round(mib(weight_metadata_bytes), 6),
        'ideal_memory_traffic_MiB': round(mib(total_bytes), 6),
        'rotation_share_in_serial_pct': round(100 * rot_cycles / all_serial, 3) if all_serial else 0,
    }


def read_cases(s: str) -> list[tuple[int, int, int]]:
    ans = []
    for item in s.split(';'):
        if item.strip():
            v = [int(x.strip()) for x in item.split(',')]
            if len(v) != 3 or min(v) <= 0:
                raise ValueError('Case must be M,N,K (positive integers)')
            ans.append(tuple(v))
    if not ans:
        raise ValueError('No valid GEMM cases supplied')
    return ans


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True, help='Hardware parameter JSON')
    p.add_argument('--g', type=int, default=256, help='Shared exponent block size')
    p.add_argument('--s', type=int, default=32, help='Adaptive format subblock size')
    p.add_argument('--cases', default='256,256,256;512,512,512;1024,1024,1024',
                   help='Semicolon separated GEMM shapes M,N,K')
    p.add_argument('--out', default='gemm_results.csv', help='Output CSV file')
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    shared = cfg['shared']
    rows = []
    for M, N, K in read_cases(args.cases):
        for name, spec in cfg['designs'].items():
            rows.append(evaluate(M, N, K, args.g, args.s, shared, name, spec))
    with Path(args.out).open('w', newline='', encoding='utf-8-sig') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print('DISCLAIMER: illustrative first-order model. Replace template values with RTL measurements.')
    print('ideal_overlap = optimistic LOWER BOUND; serial_sum = fully-serial REFERENCE, not a guaranteed upper bound.\n')
    for M, N, K in read_cases(args.cases):
        print(f'GEMM M={M}, N={N}, K={K}, G={args.g}, S={args.s}')
        rr = [r for r in rows if (r['M'],r['N'],r['K'])==(M,N,K)]
        base = next((x for x in rr if x['design']=='MXFFP'), rr[0])
        for r in rr:
            ratio = r['serial_preprocess_overlap_us_est']/base['serial_preprocess_overlap_us_est']
            print(f"  {r['design']:<7s} MAC {r['mac_cycles']:>9,}  ROT {r['rotation_cycles']:>9,} "
                  f"CONV {r['conversion_cycles']:>9,}  DRAM_min {r['dram_min_cycles']:>9,} "
                  f"PIPE_est {r['serial_preprocess_overlap_us_est']:>10,.3f} us "
                  f"vs MXFFP: {ratio:.4f}x time")
        print('')
    print(f'CSV written to: {args.out}')


if __name__ == '__main__':
    main()
