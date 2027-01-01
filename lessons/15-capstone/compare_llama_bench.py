#!/usr/bin/env python3
"""Compare b7999 llama-bench JSON without mixing unlike workloads."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys

# These fields describe both the workload and kernel configuration. Do not
# silently compare different models just because their human-readable names match.
FIXED = (
    'build_commit', 'model_filename', 'model_type', 'model_size', 'model_n_params',
    'cpu_info', 'n_batch', 'n_ubatch', 'n_threads', 'cpu_mask', 'cpu_strict', 'poll',
    'type_k', 'type_v', 'n_gpu_layers', 'n_cpu_moe', 'no_kv_offload', 'flash_attn',
    'tensor_buft_overrides', 'use_mmap', 'use_direct_io', 'embeddings',
    'no_op_offload', 'no_host', 'n_prompt', 'n_gen', 'n_depth',
)
PLACEMENT = ('gpu_info', 'backends', 'devices', 'split_mode', 'tensor_split', 'main_gpu')


def load(path: Path, fields: tuple[str, ...], min_repeats: int):
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, list) or not data:
        raise ValueError(f'{path}: expected nonempty JSON array')
    result = {}
    for row in data:
        missing = [k for k in (*FIXED, *PLACEMENT, 'samples_ts') if k not in row]
        if missing:
            raise ValueError(f'{path}: missing required fields {missing}; expected b7999 schema')
        samples = row['samples_ts']
        if (not isinstance(samples, list) or len(samples) < min_repeats or
                any(isinstance(v, bool) or not isinstance(v, (int,float)) or not math.isfinite(v) or v <= 0 for v in samples)):
            raise ValueError(f'{path}: invalid or insufficient positive samples_ts')
        key = tuple(json.dumps(row[k], sort_keys=True) for k in fields)
        if key in result:
            raise ValueError(f'{path}: duplicate workload; isolate different placements into separate runs')
        result[key] = row
    return result


def label(row):
    return f"pp={row['n_prompt']} tg={row['n_gen']} depth={row['n_depth']} batch={row['n_batch']} ub={row['n_ubatch']}"


def describe(samples):
    med = statistics.median(samples)
    return med, f"{med:.3f} [{min(samples):.3f}, {max(samples):.3f}] n={len(samples)}"


def compare(base, candidate, allow_placement_change=False, min_repeats=3):
    # Even placement A/B must keep backend family unchanged: CPU vs CUDA is
    # not a GPU sharding experiment. Different code commits require independent
    # validation; this lab compares build options at the same pinned source.
    fields = (*FIXED, 'backends') if allow_placement_change else (*FIXED, *PLACEMENT)
    left, right = load(base, fields, min_repeats), load(candidate, fields, min_repeats)
    if left.keys() != right.keys():
        unmatched = [label(row) for key,row in left.items() if key not in right]
        unmatched += [label(row) for key,row in right.items() if key not in left]
        raise ValueError(f'workloads do not match ({len(left)} vs {len(right)}); unmatched {unmatched}. Do not compute speedup.')
    lines = []
    for key, a in left.items():
        b = right[key]
        va, sa = describe(a['samples_ts'])
        vb, sb = describe(b['samples_ts'])
        lines.append(f'{label(a)}: {sa} -> {sb} tok/s; median delta {(vb/va-1)*100:+.2f}%')
        if max(a['samples_ts']) >= min(b['samples_ts']) and max(b['samples_ts']) >= min(a['samples_ts']):
            lines.append('  Диапазоны повторов пересекаются: нужен дополнительный прогон; это не проверка статистической значимости.')
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('--allow-placement-change', action='store_true', help='Compare GPU placement deliberately, not different backend families.')
    p.add_argument('--min-repeats', type=int, default=3)
    args = p.parse_args()
    if args.min_repeats < 2:
        p.error('at least two repetitions required')
    try:
        print('\n'.join(compare(args.baseline, args.candidate, args.allow_placement_change, args.min_repeats)))
    except (OSError, ValueError, TypeError) as e:
        print(f'Comparison rejected: {e}', file=sys.stderr)
        return 2
    print('Проверьте SHA256 GGUF, логи реального offload/P2P и условия прогонов; JSON не подтверждает их самостоятельно.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
