from __future__ import annotations
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Tuple


def top_m_dp_paths(graph: Mapping[Tuple[int, int, int], Any], num_steps: int, budget: int, warmup: int = 3, M: int = 8, transition_T=None, lam: float = 0.0) -> List[Dict[str, Any]]:
    """Top-M DP for triplet-aware MeanCache graph.

    graph: keyed by (ref, src, dst), values exposing at least `.robust_weight`
    budget: total number of edges (thus nodes = budget+1 if starting at 0)
    warmup: force dense prefix 0->1->...->warmup
    transition_T: optional mapping from ((ref,src,dst),(src,dst,nxt)) -> penalty
    lam: transition penalty multiplier
    """
    n = int(num_steps)
    warm = int(warmup)
    if warm < 1:
        warm = 1
    if warm >= n:
        warm = n - 1
    if budget < warm + 1:
        raise ValueError(f"budget={budget} is too small for warmup_steps={warm}; need at least {warm+1}")

    init_path = tuple(range(warm + 1))
    # state (prev,curr) -> list[(cost,path)]
    dp: Dict[Tuple[int, int], List[Tuple[float, Tuple[int, ...]]]] = {(warm - 1, warm): [(0.0, init_path)]}
    best_at_end: List[Tuple[int, float, Tuple[int, ...]]] = []

    for b in range(warm, budget):
        next_dp: Dict[Tuple[int, int], List[Tuple[float, Tuple[int, ...]]]] = defaultdict(list)
        for (prev, curr), plist in dp.items():
            if curr == n:
                best_at_end.extend((b, c, p) for c, p in plist)
                continue
            for (ref, src, dst), edge in graph.items():
                if ref != prev or src != curr:
                    continue
                if dst <= curr or dst > n:
                    continue
                base_cost = float(edge.robust_weight)
                trans_pen = 0.0
                if transition_T is not None and lam != 0.0:
                    trans_pen = float(transition_T.get((prev, curr, dst), 0.0))
                edge_cost = base_cost + float(lam) * trans_pen
                key = (curr, dst)
                for cost, path in plist:
                    next_dp[key].append((cost + edge_cost, path + (dst,)))
        # keep top-M per state
        pruned: Dict[Tuple[int, int], List[Tuple[float, Tuple[int, ...]]]] = {}
        for key, vals in next_dp.items():
            vals.sort(key=lambda x: x[0])
            pruned[key] = vals[:M]
        dp = pruned
        for (prev, curr), plist in dp.items():
            if curr == n:
                best_at_end.extend((b + 1, c, p) for c, p in plist)
        if not dp:
            break

    candidates = [x for x in best_at_end if x[0] == budget]
    if not candidates:
        candidates = best_at_end
    if not candidates:
        return []
    candidates.sort(key=lambda x: (x[1], abs(x[0] - budget), x[2]))
    out = []
    seen = set()
    for _, cost, path in candidates:
        if path in seen:
            continue
        seen.add(path)
        out.append({'score': float(cost), 'nodes': [int(v) for v in path]})
        if len(out) >= M:
            break
    return out
