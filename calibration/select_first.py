#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def is_anchor_row(row: Mapping[str, Any]) -> bool:
    """True for the first generated/boundary group rows in the existing observers."""
    try:
        seg = int(row['seg_idx'])
        g = int(row['group_idx'])
    except Exception:
        return False
    role = str(row.get('group_role', ''))
    # Segment 1 has no prefix; first generated group is group 0 with role seg1_new.
    # Segment 2 has one prefix group; first newly generated group is group 1 with role first_new.
    return (seg == 1 and role == 'seg1_new' and g == 0) or (seg == 2 and role == 'first_new' and g == 1)


def percentile(values: Sequence[float], q: float) -> float:
    vals = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not vals:
        return float('inf')
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] * (hi - pos) + vals[hi] * (pos - lo)


def aggregate_values(values: Sequence[float], mode: str) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if not vals:
        return float('inf')
    if mode == 'mean':
        return sum(vals) / len(vals)
    if mode == 'p90':
        return percentile(vals, 90)
    if mode == 'p95':
        return percentile(vals, 95)
    if mode == 'max':
        return max(vals)
    raise ValueError(f'unknown aggregate={mode}')


def build_edge_costs(obs_csv: Path, *, metric: str = 'pred_l2_rel', aggregate: str = 'p90') -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], int]]:
    buckets: Dict[Tuple[int, int], List[float]] = defaultdict(list)
    with obs_csv.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not is_anchor_row(row):
                continue
            try:
                k = int(float(row['group_local_step']))
                jump = int(float(row['jump_len']))
                dst = k + jump
                val = float(row[metric])
            except Exception:
                continue
            if k < 0 or dst > 50 or dst <= k or not math.isfinite(val):
                continue
            buckets[(k, dst)].append(val)
    costs: Dict[Tuple[int, int], float] = {}
    counts: Dict[Tuple[int, int], int] = {}
    for edge, vals in buckets.items():
        # Tiny deterministic tie-breaker discourages needlessly long jumps when proxy cost ties.
        costs[edge] = aggregate_values(vals, aggregate) + 1e-4 * (edge[1] - edge[0])
        counts[edge] = len(vals)
    return costs, counts


def best_exact_budget_path(
    costs: Mapping[Tuple[int, int], float],
    *,
    budget_nonterminal: int = 30,
    forced_prefix: Sequence[int] = (0, 1, 2, 3),
    topk: int = 8,
) -> List[Dict[str, Any]]:
    """Return top-k minimum-cost paths with exactly `budget_nonterminal` nodes before terminal 50.

    A path includes terminal 50, so len(nodes) == budget_nonterminal + 1.
    """
    forced = list(map(int, forced_prefix))
    if not forced or forced[0] != 0 or forced[-1] >= 50:
        raise ValueError(f'invalid forced_prefix={forced_prefix}')
    if any(a >= b for a, b in zip(forced, forced[1:])):
        raise ValueError(f'forced_prefix must be strictly increasing: {forced_prefix}')
    if budget_nonterminal < len(forced):
        raise ValueError('budget_nonterminal smaller than forced prefix length')
    total_nodes = budget_nonterminal + 1  # includes terminal 50
    edges_needed = total_nodes - len(forced)
    start = forced[-1]
    max_jump = max((dst - src for src, dst in costs), default=1)

    # key: (current_node, edges_used_after_forced_prefix); value: bounded heap of best states.
    states: Dict[Tuple[int, int], List[Tuple[float, float, List[int]]]] = {(start, 0): [(0.0, 0.0, forced)]}
    for _ in range(edges_needed):
        new: Dict[Tuple[int, int], List[Tuple[float, float, List[int]]]] = defaultdict(list)
        for (node, used), items in states.items():
            for _, cost_so_far, path in items:
                for dst in range(node + 1, min(50, node + max_jump) + 1):
                    edge = (node, dst)
                    if edge not in costs:
                        continue
                    next_used = used + 1
                    if next_used > edges_needed:
                        continue
                    remaining_edges = edges_needed - next_used
                    if dst < 50 and remaining_edges <= 0:
                        continue
                    if dst == 50 and remaining_edges != 0:
                        continue
                    new_cost = cost_so_far + float(costs[edge])
                    new_path = path + [dst]
                    key = (dst, next_used)
                    heapq.heappush(new[key], (-new_cost, new_cost, new_path))
                    if len(new[key]) > topk:
                        heapq.heappop(new[key])
        states = {k: sorted(v, reverse=True) for k, v in new.items()}
    finals = states.get((50, edges_needed), [])
    out = []
    for _, cost, path in sorted(finals, key=lambda x: x[1])[:topk]:
        out.append({'score': float(cost), 'nodes': path, 'gaps': [b - a for a, b in zip(path, path[1:])]})
    return out


def make_candidate_record(name: str, aggregate: str, budget_nonterminal: int, rank: int, score: float, nodes: Sequence[int]) -> Dict[str, Any]:
    nodes = list(map(int, nodes))
    return {
        'name': name,
        'aggregate': aggregate,
        'budget_nonterminal': int(budget_nonterminal),
        'rank': int(rank),
        'score': float(score),
        'nodes': nodes,
        'gaps': [int(b - a) for a, b in zip(nodes, nodes[1:])],
    }


def write_candidates_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['name', 'aggregate', 'budget_nonterminal', 'rank', 'score', 'nodes', 'gaps']
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({
                'name': r['name'],
                'aggregate': r['aggregate'],
                'budget_nonterminal': r['budget_nonterminal'],
                'rank': r['rank'],
                'score': r['score'],
                'nodes': json.dumps(r['nodes']),
                'gaps': json.dumps(r['gaps']),
            })


def main() -> int:
    ap = argparse.ArgumentParser(description='Select first-group-only boundary schedule from observer proxy errors.')
    ap.add_argument('--obs_csv', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--metric', default='pred_l2_rel')
    ap.add_argument('--aggregates', default='p90,mean')
    ap.add_argument('--budget_nonterminal', type=int, default=30)
    ap.add_argument('--topk', type=int, default=8)
    ap.add_argument('--forced_prefix', default='0,1,2,3')
    ap.add_argument('--select_aggregate', default='p90')
    ap.add_argument('--select_rank', type=int, default=0)
    args = ap.parse_args()

    obs_csv = Path(args.obs_csv)
    out_dir = Path(args.out_dir)
    forced_prefix = [int(x) for x in args.forced_prefix.split(',') if x.strip()]
    all_records: List[Dict[str, Any]] = []
    debug: Dict[str, Any] = {}
    selected: Dict[str, Any] | None = None

    for agg in [x.strip() for x in args.aggregates.split(',') if x.strip()]:
        costs, counts = build_edge_costs(obs_csv, metric=args.metric, aggregate=agg)
        paths = best_exact_budget_path(
            costs,
            budget_nonterminal=args.budget_nonterminal,
            forced_prefix=forced_prefix,
            topk=args.topk,
        )
        debug[agg] = {
            'num_edges': len(costs),
            'max_jump': max((dst - src for src, dst in costs), default=None),
            'min_count': min(counts.values()) if counts else None,
            'max_count': max(counts.values()) if counts else None,
        }
        for rank, item in enumerate(paths):
            rec = make_candidate_record(args.name, agg, args.budget_nonterminal, rank, item['score'], item['nodes'])
            all_records.append(rec)
            if agg == args.select_aggregate and rank == args.select_rank:
                selected = rec
    if selected is None:
        raise RuntimeError(f'no selected record aggregate={args.select_aggregate} rank={args.select_rank}')

    write_json(out_dir / 'candidate_boundary_paths.json', {'name': args.name, 'obs_csv': str(obs_csv), 'metric': args.metric, 'debug': debug, 'candidates': all_records})
    write_candidates_csv(out_dir / 'candidate_boundary_paths.csv', all_records)
    write_json(out_dir / 'selected_boundary_schedule.json', {'nodes': selected['nodes'], 'selected': selected, 'source': str(obs_csv), 'metric': args.metric})
    print(json.dumps({'selected': selected, 'out_dir': str(out_dir)}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
