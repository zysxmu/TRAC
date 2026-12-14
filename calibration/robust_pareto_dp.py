#!/usr/bin/env python3
"""Prompt-wise robust Pareto-DP selector for ideaD schedule calibration.

This version implements the Section-66 edge risk definition:

    r_p(i,j) = sum_{t=i+1}^j w_t * ell_p(i,t)

where ell_p(i,t) is the observed prompt-wise local transition risk for the
jump from group-local step i to t.  This is different from directly using the
single observed jump metric ell_p(i,j) as the edge risk.  The cumulative form
lets robustness/global path risk enter the offline path construction itself.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

EdgeKey = Tuple[int, int, int]  # (previous_node, current_node, next_node)
BaseKey = Tuple[int, int, int]  # (prompt_id, src, dst)


def _finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean requires non-empty values")
    return float(sum(float(x) for x in values) / len(values))


def std_population(values: Sequence[float]) -> float:
    m = mean(values)
    return float(math.sqrt(sum((float(x) - m) ** 2 for x in values) / len(values)))


def cvar_upper(values: Sequence[float], tau: float) -> float:
    """Mean of upper (1 - tau) tail; for small sets this reduces to max."""
    if not values:
        raise ValueError("cvar_upper requires at least one value")
    if not (0.0 <= float(tau) < 1.0):
        raise ValueError("tau must satisfy 0 <= tau < 1")
    xs = sorted(float(x) for x in values)
    tail_n = max(1, int(math.ceil((1.0 - float(tau)) * len(xs))))
    return float(sum(xs[-tail_n:]) / tail_n)


def aggregate(values: Sequence[float], mode: str) -> float:
    xs = sorted(float(x) for x in values if _finite(x))
    if not xs:
        raise ValueError("cannot aggregate empty/non-finite values")
    if mode == "mean":
        return float(sum(xs) / len(xs))
    if mode in {"p50", "median"}:
        q = 0.50
    elif mode == "p90":
        q = 0.90
    elif mode == "p95":
        q = 0.95
    else:
        raise ValueError(f"unsupported aggregate mode: {mode}")
    pos = q * (len(xs) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return float(xs[lo])
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def step_weight(t: int, *, num_steps: int, mode: str = "ones") -> float:
    """Weight w_t for Section-66 cumulative edge risk.

    - ones: first implementation, exactly w_t = 1.
    - endpoint_linear: earlier local steps get larger remaining-horizon weight.
    - endpoint_sqrt: milder endpoint-propagation weighting.
    """
    t = int(t)
    n = int(num_steps)
    if mode == "ones":
        return 1.0
    remaining = max(1.0, float(n - t + 1))
    base = remaining / float(max(1, n))
    if mode == "endpoint_linear":
        return float(base)
    if mode == "endpoint_sqrt":
        return float(math.sqrt(base))
    raise ValueError(f"unsupported weight_mode: {mode}")


@dataclass(frozen=True)
class Label:
    nodes: Tuple[int, ...]
    risk: Tuple[float, ...]
    local_cost: float

    def extend(self, dst: int, edge_risk: Sequence[float], edge_local: float) -> "Label":
        if len(self.risk) != len(edge_risk):
            raise ValueError("risk vector dimension mismatch")
        return Label(
            nodes=self.nodes + (int(dst),),
            risk=tuple(float(a) + float(b) for a, b in zip(self.risk, edge_risk)),
            local_cost=float(self.local_cost + float(edge_local)),
        )


def dominates(a: Label, b: Label, tol: float = 1e-12) -> bool:
    if len(a.risk) != len(b.risk):
        raise ValueError("risk vector dimension mismatch")
    no_worse = all(x <= y + tol for x, y in zip(a.risk, b.risk)) and a.local_cost <= b.local_cost + tol
    strictly_better = any(x < y - tol for x, y in zip(a.risk, b.risk)) or a.local_cost < b.local_cost - tol
    return bool(no_worse and strictly_better)


def pareto_prune(labels: Iterable[Label], *, max_labels: Optional[int] = None) -> List[Label]:
    """Deduplicate and remove dominated labels; optionally keep a bounded frontier."""
    unique: Dict[Tuple[Tuple[int, ...], Tuple[float, ...], float], Label] = {}
    for label in labels:
        key = (label.nodes, tuple(round(x, 15) for x in label.risk), round(label.local_cost, 15))
        unique[key] = label
    ordered = sorted(unique.values(), key=lambda x: (mean(x.risk), std_population(x.risk), x.local_cost, x.nodes))
    keep: List[Label] = []
    for candidate in ordered:
        if any(dominates(existing, candidate) for existing in keep):
            continue
        keep = [existing for existing in keep if not dominates(candidate, existing)]
        keep.append(candidate)
    if max_labels is not None and max_labels > 0 and len(keep) > max_labels:
        keep = sorted(keep, key=lambda x: (mean(x.risk), std_population(x.risk), cvar_upper(x.risk, 0.8), x.local_cost, x.nodes))[: int(max_labels)]
    return keep


def score_label(label: Label, *, local_min: float, local_max: float, eta: float, rho: float, lam: float, cvar_tau: float) -> Dict[str, Any]:
    mu = mean(label.risk)
    sigma = std_population(label.risk)
    tail = cvar_upper(label.risk, cvar_tau)
    denom = float(local_max - local_min)
    q = 0.0 if denom <= 1e-12 else float((label.local_cost - local_min) / denom)
    score = mu + float(eta) * sigma + float(rho) * tail + float(lam) * q
    return {
        "nodes": list(label.nodes),
        "risk": [float(x) for x in label.risk],
        "endpoint_mean_proxy": float(mu),
        "endpoint_std_proxy": float(sigma),
        "endpoint_cvar_proxy": float(tail),
        "endpoint_max_proxy": float(max(label.risk)),
        "local_cost": float(label.local_cost),
        "proxy_norm": float(q),
        "global_risk_score": float(score),
    }


def robust_pareto_search(
    *,
    edge_risks: Mapping[EdgeKey, Sequence[float]],
    edge_local_costs: Mapping[EdgeKey, float],
    num_steps: int,
    budget: int,
    warmup: int,
    eta: float,
    rho: float,
    lam: float,
    cvar_tau: float,
    max_labels_per_state: Optional[int] = 512,
) -> Dict[str, Any]:
    """Search the observed full feasible graph with prompt-wise risk labels."""
    n = int(num_steps)
    b_total = int(budget)
    warm = int(warmup)
    if n <= 1:
        raise ValueError("num_steps must be > 1")
    if warm < 1 or warm >= n:
        raise ValueError("warmup must satisfy 1 <= warmup < num_steps")
    if b_total < warm:
        raise ValueError("budget is smaller than warmup edge count")
    if not edge_risks:
        raise ValueError("edge_risks is empty")
    dims = {len(v) for v in edge_risks.values()}
    if len(dims) != 1 or next(iter(dims)) == 0:
        raise ValueError("all edge risk vectors must share a non-zero dimension")
    for edge, risk in edge_risks.items():
        if edge not in edge_local_costs:
            raise ValueError(f"missing local cost for edge {edge}")
        if not all(_finite(x) for x in risk):
            raise ValueError(f"non-finite risk on edge {edge}")
        if not _finite(edge_local_costs[edge]):
            raise ValueError(f"non-finite local cost on edge {edge}")

    risk_dim = next(iter(dims))
    states: Dict[Tuple[int, int, int], List[Label]] = {
        (warm, warm - 1, warm): [Label(nodes=tuple(range(warm + 1)), risk=tuple(0.0 for _ in range(risk_dim)), local_cost=0.0)]
    }
    edge_order: Dict[Tuple[int, int], List[Tuple[int, EdgeKey]]] = defaultdict(list)
    for edge in edge_risks:
        ref, src, dst = map(int, edge)
        if ref < src < dst <= n:
            edge_order[(ref, src)].append((dst, edge))
    for key in edge_order:
        edge_order[key].sort(key=lambda x: x[0])

    expanded_labels = 0
    pruned_labels = 0
    bounded_pruned_labels = 0
    max_state_labels_seen = 1
    for used in range(warm, b_total):
        current_items = [(key, labels) for key, labels in states.items() if key[0] == used]
        for (used_edges, prev, curr), labels in current_items:
            del states[(used_edges, prev, curr)]
            for dst, edge in edge_order.get((prev, curr), []):
                target_key = (used + 1, curr, dst)
                extended = [label.extend(dst, edge_risks[edge], edge_local_costs[edge]) for label in labels]
                expanded_labels += len(extended)
                before = len(states.get(target_key, []))
                exact = pareto_prune(states.get(target_key, []) + extended, max_labels=None)
                pruned_labels += max(0, before + len(extended) - len(exact))
                bounded = pareto_prune(exact, max_labels=max_labels_per_state)
                bounded_pruned_labels += max(0, len(exact) - len(bounded))
                max_state_labels_seen = max(max_state_labels_seen, len(bounded))
                states[target_key] = bounded

    terminal: List[Label] = []
    for (used, _prev, curr), labels in states.items():
        if used == b_total and curr == n:
            terminal.extend(labels)
    terminal = pareto_prune(terminal, max_labels=None)
    if not terminal:
        raise ValueError("no terminal path satisfies graph and budget")

    local_values = [label.local_cost for label in terminal]
    local_min, local_max = min(local_values), max(local_values)
    scored = [score_label(label, local_min=local_min, local_max=local_max, eta=eta, rho=rho, lam=lam, cvar_tau=cvar_tau) for label in terminal]
    scored.sort(key=lambda row: (row["global_risk_score"], row["endpoint_mean_proxy"], row["local_cost"], row["nodes"]))
    selected = scored[0]
    runner_up = scored[1] if len(scored) > 1 else None
    margin = None if runner_up is None else float(runner_up["global_risk_score"] - selected["global_risk_score"])
    nodes = selected["nodes"]
    return {
        "selected_nodes": nodes,
        "selected_edges": [[nodes[i], nodes[i + 1], nodes[i + 2]] for i in range(len(nodes) - 2)],
        "selected": selected,
        "runner_up": runner_up,
        "selection_margin": margin,
        "terminal_label_count": len(terminal),
        "terminal_ranked": scored,
        "expanded_labels": expanded_labels,
        "pruned_labels": pruned_labels,
        "bounded_pruned_labels": bounded_pruned_labels,
        "max_state_labels_seen": max_state_labels_seen,
        "budget": b_total,
        "warmup": warm,
        "num_steps": n,
        "num_prompts": risk_dim,
        "eta": float(eta),
        "rho": float(rho),
        "lambda": float(lam),
        "cvar_tau": float(cvar_tau),
        "max_labels_per_state": max_labels_per_state,
    }


def _interp_from_points(points: Mapping[int, float], t: int, *, policy: str) -> Tuple[float, bool]:
    """Return value at dst=t from sparse observed dst->value map."""
    t = int(t)
    if t in points:
        return float(points[t]), False
    if policy == "drop":
        raise KeyError(t)
    if not points:
        raise KeyError(t)
    keys = sorted(int(k) for k in points)
    if policy == "nearest":
        k = min(keys, key=lambda x: (abs(x - t), x))
        return float(points[k]), True
    if policy == "interpolate":
        lows = [k for k in keys if k < t]
        highs = [k for k in keys if k > t]
        if lows and highs:
            lo = max(lows)
            hi = min(highs)
            ratio = (t - lo) / float(hi - lo)
            return float(points[lo] + (points[hi] - points[lo]) * ratio), True
        k = max(lows) if lows else min(highs)
        return float(points[k]), True
    raise ValueError(f"unsupported missing_policy: {policy}")


def load_prompt_edge_risks(
    csv_path: str | Path,
    *,
    prompt_ids: Sequence[int],
    metric_key: str = "pred_l2_rel",
    per_prompt_agg: str = "p90",
    global_local_agg: str = "p90",
    roles: Sequence[str] = ("seg1_new", "first_new", "later_new"),
    num_steps: int = 50,
    accumulation: str = "prefix_sum",
    weight_mode: str = "ones",
    missing_policy: str = "drop",
) -> Dict[str, Any]:
    """Convert observer CSV rows into prompt-wise edge risks.

    accumulation="prefix_sum" implements Section 66:
        r_p(i,j) = sum_{t=i+1}^j w_t ell_p(i,t)

    Some early anchors may not contain every intermediate jump length even when
    the final long jump was observed. `missing_policy=interpolate` fills only
    these missing intermediate ell_p(i,t) values from neighboring observed jumps
    of the same (prompt, src), avoiding deletion of an otherwise legal path while
    keeping the Section-66 cumulative risk form. This is not a path anchor; it is
    an observation-coverage fallback.
    """
    if accumulation not in {"prefix_sum", "prefix_delta", "direct"}:
        raise ValueError("accumulation must be prefix_sum, prefix_delta, or direct")
    if missing_policy not in {"drop", "nearest", "interpolate"}:
        raise ValueError("missing_policy must be drop, nearest, or interpolate")
    prompt_ids_sorted = sorted({int(x) for x in prompt_ids})
    prompt_set = set(prompt_ids_sorted)
    role_set = set(roles)
    base_bucket: MutableMapping[BaseKey, List[float]] = defaultdict(list)
    local_bucket: MutableMapping[Tuple[int, int], List[float]] = defaultdict(list)
    rows_seen = 0
    rows_used = 0

    with Path(csv_path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"prompt_index", "group_role", "group_local_step", "jump_len", metric_key}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"obs csv missing fields: {sorted(missing)}")
        for row in reader:
            rows_seen += 1
            pid = int(row["prompt_index"])
            if pid not in prompt_set:
                continue
            if row.get("group_role", "") not in role_set:
                continue
            src = int(row["group_local_step"])
            jump = int(row["jump_len"])
            dst = src + jump
            if not (0 <= src < dst <= int(num_steps)):
                continue
            val = row.get(metric_key)
            if not _finite(val):
                continue
            x = float(val)
            base_bucket[(pid, src, dst)].append(x)
            local_bucket[(src, dst)].append(x)
            rows_used += 1

    prompt_points: Dict[Tuple[int, int], Dict[int, float]] = defaultdict(dict)
    prompt_counts: Dict[Tuple[int, int, int], int] = {}
    for (pid, src, dst), vals in base_bucket.items():
        prompt_points[(pid, src)][dst] = aggregate(vals, per_prompt_agg)
        prompt_counts[(pid, src, dst)] = len(vals)
    local_points: Dict[int, Dict[int, float]] = defaultdict(dict)
    for (src, dst), vals in local_bucket.items():
        local_points[src][dst] = aggregate(vals, global_local_agg)

    src_values = sorted(local_points)
    edge_risks: Dict[EdgeKey, List[float]] = {}
    edge_local: Dict[EdgeKey, float] = {}
    edge_counts: Dict[str, Any] = {}
    dropped_missing = 0
    imputed_prompt_values = 0
    imputed_local_values = 0

    for src in src_values:
        max_dst = min(int(num_steps), max(local_points[src]))
        for dst in range(src + 1, max_dst + 1):
            risk_vec: List[float] = []
            per_prompt_counts: Dict[str, Any] = {}
            ok = True
            for pid in prompt_ids_sorted:
                if accumulation == "direct":
                    vals = base_bucket.get((pid, src, dst), [])
                    if not vals:
                        ok = False
                        break
                    risk_val = aggregate(vals, per_prompt_agg)
                    per_prompt_counts[str(pid)] = {"observed_count": len(vals), "imputed_terms": 0}
                else:
                    risk_val = 0.0
                    observed_count = 0
                    imputed_terms = 0
                    pts = prompt_points.get((pid, src), {})
                    prev_ell = 0.0
                    for t in range(src + 1, dst + 1):
                        try:
                            ell, imputed = _interp_from_points(pts, t, policy=missing_policy)
                        except KeyError:
                            ok = False
                            break
                        term = ell if accumulation == "prefix_sum" else max(0.0, ell - prev_ell)
                        risk_val += step_weight(t, num_steps=num_steps, mode=weight_mode) * term
                        prev_ell = ell
                        if imputed:
                            imputed_terms += 1
                            imputed_prompt_values += 1
                        else:
                            observed_count += prompt_counts.get((pid, src, t), 0)
                    if not ok:
                        break
                    per_prompt_counts[str(pid)] = {"observed_count": observed_count, "imputed_terms": imputed_terms}
                risk_vec.append(float(risk_val))
            if not ok:
                dropped_missing += 1
                continue

            if accumulation == "direct":
                vals = local_bucket.get((src, dst), [])
                if not vals:
                    dropped_missing += 1
                    continue
                local_val = aggregate(vals, global_local_agg)
            else:
                local_val = 0.0
                pts = local_points.get(src, {})
                try:
                    prev_ell = 0.0
                    for t in range(src + 1, dst + 1):
                        ell, imputed = _interp_from_points(pts, t, policy=missing_policy)
                        term = ell if accumulation == "prefix_sum" else max(0.0, ell - prev_ell)
                        local_val += step_weight(t, num_steps=num_steps, mode=weight_mode) * term
                        prev_ell = ell
                        if imputed:
                            imputed_local_values += 1
                except KeyError:
                    dropped_missing += 1
                    continue

            refs = [0] if src == 0 else range(0, src)
            for ref in refs:
                if ref < src < dst:
                    edge = (int(ref), int(src), int(dst))
                    edge_risks[edge] = list(risk_vec)
                    edge_local[edge] = float(local_val)
                    edge_counts["%d,%d,%d" % edge] = dict(per_prompt_counts)

    return {
        "edge_risks": edge_risks,
        "edge_local_costs": edge_local,
        "edge_counts": edge_counts,
        "prompt_ids": prompt_ids_sorted,
        "metric_key": metric_key,
        "per_prompt_agg": per_prompt_agg,
        "global_local_agg": global_local_agg,
        "roles": list(roles),
        "num_steps": int(num_steps),
        "accumulation": accumulation,
        "weight_mode": weight_mode,
        "missing_policy": missing_policy,
        "risk_formula": (
            "r_p(i,j)=sum_{t=i+1}^j w_t ell_p(i,t)" if accumulation == "prefix_sum"
            else "r_p(i,j)=sum_{t=i+1}^j w_t max(0, ell_p(i,t)-ell_p(i,t-1))" if accumulation == "prefix_delta"
            else "r_p(i,j)=ell_p(i,j)"
        ),
        "rows_seen": rows_seen,
        "rows_used": rows_used,
        "base_transition_count": len(local_bucket),
        "num_edges": len(edge_risks),
        "dropped_missing_src_dst": dropped_missing,
        "imputed_prompt_values": imputed_prompt_values,
        "imputed_local_values": imputed_local_values,
    }


def edge_map_to_json(edge_risks: Mapping[EdgeKey, Sequence[float]], edge_local: Mapping[EdgeKey, float]) -> Dict[str, Any]:
    return {
        "%d,%d,%d" % tuple(map(int, edge)): {
            "risk": [float(x) for x in risk],
            "local_cost": float(edge_local[edge]),
        }
        for edge, risk in sorted(edge_risks.items())
    }
