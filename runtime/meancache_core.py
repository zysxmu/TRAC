"""Core math and DP utilities for robust MeanCache schedule calibration.

Index convention used here:

- A dense trajectory with N model evaluations has states z[0], ..., z[N].
- Velocities v[i] are model outputs at z[i] for i=0, ..., N-1.
- sigmas has length N+1 and is decreasing to the final sigma, usually 0.
- An edge is src -> dst where 0 <= src < dst <= N and src < N.
- A MeanCache JVP edge additionally uses a reference state ref < src.

V1 online-available reference convention:

- During schedule solving, a MeanCache edge src -> dst uses ref = previous schedule node.
- The compact calibration stats are therefore keyed by triplets (ref, src, dst).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - allows lightweight JSON/DP use without torch import in odd envs
    torch = None  # type: ignore


EPS_DEFAULT = 1.0e-8


def parse_int_list(text: str | Sequence[int]) -> List[int]:
    if isinstance(text, str):
        if not text.strip():
            return []
        return [int(x.strip()) for x in text.split(",") if x.strip()]
    return [int(x) for x in text]


def robust_quantile_name_to_q(name: str) -> float:
    name = name.lower().strip()
    if name in {"mean", "avg", "average"}:
        return math.nan
    if name in {"median", "p50"}:
        return 0.50
    if name.startswith("p"):
        return float(name[1:]) / 100.0
    raise ValueError(f"Unsupported robust_stat: {name!r}. Use mean/median/p75/p90/p95/...")


def aggregate_values(values: np.ndarray, stat: str, axis: int = 0) -> np.ndarray:
    stat_l = stat.lower().strip()
    if stat_l in {"mean", "avg", "average"}:
        return np.nanmean(values, axis=axis)
    if stat_l in {"median", "p50"}:
        return np.nanquantile(values, 0.50, axis=axis)
    if stat_l.startswith("p"):
        return np.nanquantile(values, float(stat_l[1:]) / 100.0, axis=axis)
    raise ValueError(f"Unsupported robust_stat: {stat!r}")


# ------------------------- torch MeanCache formulas -------------------------

def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("torch is required for tensor MeanCache math")


def mean_abs(x: "torch.Tensor") -> "torch.Tensor":
    return x.float().abs().mean()


def compute_jvp(
    z_src: "torch.Tensor",
    z_ref: "torch.Tensor",
    v_ref: "torch.Tensor",
    sigma_src: float | "torch.Tensor",
    sigma_ref: float | "torch.Tensor",
    eps: float = EPS_DEFAULT,
) -> "torch.Tensor":
    """Finite-difference JVP estimator used by MeanCache.

    jvp = (z_src - z_ref - (sigma_src - sigma_ref) * v_ref) / (sigma_src - sigma_ref)^2
    """
    _require_torch()
    delta_ref = sigma_src - sigma_ref
    return (z_src - z_ref - delta_ref * v_ref) / (delta_ref * delta_ref + eps)


def meancache_jump(
    z_src: "torch.Tensor",
    v_src: "torch.Tensor",
    jvp: "torch.Tensor",
    sigma_src: float | "torch.Tensor",
    sigma_dst: float | "torch.Tensor",
) -> "torch.Tensor":
    """Taylor/MeanCache jump from src to dst in sigma time."""
    _require_torch()
    delta = sigma_dst - sigma_src
    return z_src + delta * v_src + delta * delta * jvp


def edge_average_velocity(
    z_src: "torch.Tensor",
    z_dst: "torch.Tensor",
    sigma_src: float | "torch.Tensor",
    sigma_dst: float | "torch.Tensor",
    eps: float = EPS_DEFAULT,
) -> "torch.Tensor":
    _require_torch()
    delta = sigma_dst - sigma_src
    return (z_dst - z_src) / (delta + (eps if float(delta) >= 0 else -eps))


def sigma_calib_from_residual(
    z_src: "torch.Tensor",
    z_ref: "torch.Tensor",
    v_ref: "torch.Tensor",
    sigma_src: float | "torch.Tensor",
    sigma_ref: float | "torch.Tensor",
    eps: float = EPS_DEFAULT,
) -> "torch.Tensor":
    _require_torch()
    delta_ref = sigma_src - sigma_ref
    residual = z_src - z_ref - delta_ref * v_ref
    return mean_abs(residual) / (mean_abs(z_src - z_ref) + eps)


def edge_weight_from_triplet(
    z_ref: "torch.Tensor",
    z_src: "torch.Tensor",
    z_dst: "torch.Tensor",
    v_ref: "torch.Tensor",
    v_src: "torch.Tensor",
    sigma_ref: float | "torch.Tensor",
    sigma_src: float | "torch.Tensor",
    sigma_dst: float | "torch.Tensor",
    eps: float = EPS_DEFAULT,
) -> Tuple[float, float, float]:
    """Return (nominal_weight, sigma_calib, amp_ratio) for triplet ref<src<dst."""
    _require_torch()
    delta_ref = sigma_src - sigma_ref
    delta = sigma_dst - sigma_src
    residual = z_src - z_ref - delta_ref * v_ref
    jvp = residual / (delta_ref * delta_ref + eps)
    u_true = (z_dst - z_src) / (delta + (eps if float(delta) >= 0 else -eps))
    u_hat = v_src + delta * jvp
    nominal = mean_abs(u_true - u_hat)
    sigma_c = mean_abs(residual) / (mean_abs(z_src - z_ref) + eps)
    amp = (float(delta) ** 2) / (float(delta_ref) ** 2 + eps)
    return float(nominal.detach().cpu()), float(sigma_c.detach().cpu()), float(amp)


def compute_triplet_edge_stats_from_trace(
    z_trace: Sequence["torch.Tensor"],
    v_trace: Sequence["torch.Tensor"],
    sigmas: Sequence[float],
    k_candidates: Sequence[int],
    max_jump: int,
    device: str | "torch.device" = "cuda",
    eps: float = EPS_DEFAULT,
    metric_dtype: str = "float32",
) -> Dict[str, np.ndarray]:
    """Compute compact scalar edge stats for all candidate triplets.

    This function stacks the trace on `device` for speed. It intentionally stores only
    scalar edge statistics, not full latent traces.
    """
    _require_torch()
    if len(z_trace) != len(sigmas):
        raise ValueError(f"len(z_trace)={len(z_trace)} must equal len(sigmas)={len(sigmas)}")
    if len(v_trace) != len(sigmas) - 1:
        raise ValueError(f"len(v_trace)={len(v_trace)} must equal len(sigmas)-1={len(sigmas)-1}")
    n_steps = len(v_trace)
    k_set = sorted({int(k) for k in k_candidates if int(k) > 0})
    if not k_set:
        raise ValueError("k_candidates must contain positive integers")

    dtype = torch.float32 if metric_dtype == "float32" else torch.float16
    z = torch.stack([t.detach().to("cpu") for t in z_trace], dim=0).to(device=device, dtype=dtype)
    v = torch.stack([t.detach().to("cpu") for t in v_trace], dim=0).to(device=device, dtype=dtype)
    sig = torch.tensor(list(map(float, sigmas)), device=device, dtype=torch.float32)

    keys: List[Tuple[int, int, int]] = []
    k_values: List[int] = []
    jump_values: List[int] = []
    nominal_values: List[float] = []
    sigma_values: List[float] = []
    amp_values: List[float] = []
    delta_values: List[float] = []
    delta_ref_values: List[float] = []

    # src must be < n_steps because v_src is required. dst may be n_steps (final state).
    for src in range(1, n_steps):
        for k in k_set:
            ref = src - k
            if ref < 0:
                continue
            sigma_src = sig[src]
            sigma_ref = sig[ref]
            delta_ref = sigma_src - sigma_ref
            # Avoid degenerate references. In normal decreasing sigma schedule this is negative.
            if abs(float(delta_ref.detach().cpu())) < eps:
                continue
            residual = z[src] - z[ref] - delta_ref * v[ref]
            jvp = residual / (delta_ref * delta_ref + eps)
            sigma_c_t = mean_abs(residual) / (mean_abs(z[src] - z[ref]) + eps)
            sigma_c = float(sigma_c_t.detach().cpu())
            for dst in range(src + 1, min(n_steps, src + int(max_jump)) + 1):
                sigma_dst = sig[dst]
                delta = sigma_dst - sigma_src
                if abs(float(delta.detach().cpu())) < eps:
                    continue
                u_true = (z[dst] - z[src]) / (delta + (eps if float(delta.detach().cpu()) >= 0 else -eps))
                u_hat = v[src] + delta * jvp
                nominal = float(mean_abs(u_true - u_hat).detach().cpu())
                amp = (float(delta.detach().cpu()) ** 2) / (float(delta_ref.detach().cpu()) ** 2 + eps)
                keys.append((ref, src, dst))
                k_values.append(k)
                jump_values.append(dst - src)
                nominal_values.append(nominal)
                sigma_values.append(sigma_c)
                amp_values.append(amp)
                delta_values.append(float(delta.detach().cpu()))
                delta_ref_values.append(float(delta_ref.detach().cpu()))

    # Prompt-local tensors can be released by caller after this returns.
    return {
        "edge_keys": np.asarray(keys, dtype=np.int16),
        "k": np.asarray(k_values, dtype=np.int16),
        "jump": np.asarray(jump_values, dtype=np.int16),
        "nominal_weight": np.asarray(nominal_values, dtype=np.float32),
        "sigma_calib": np.asarray(sigma_values, dtype=np.float32),
        "amp_ratio": np.asarray(amp_values, dtype=np.float32),
        "delta": np.asarray(delta_values, dtype=np.float32),
        "delta_ref": np.asarray(delta_ref_values, dtype=np.float32),
    }


# ------------------------- schedule building / DP -------------------------

@dataclass
class EdgeAggregate:
    ref: int
    src: int
    dst: int
    k: int
    jump: int
    robust_weight: float
    nominal_agg: float
    sigma_agg: float
    amp_agg: float
    prompt_count: int


def load_edge_npz(path: str | Path) -> Dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    out = {k: data[k] for k in data.files}
    return out


def load_edge_stats_dir(edge_stats_dir: str | Path) -> Tuple[List[Path], List[Dict[str, Any]]]:
    p = Path(edge_stats_dir)
    files = sorted(p.glob("prompt_*_edges.npz"))
    if not files:
        files = sorted(p.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No edge stats .npz files found in {p}")
    return files, [load_edge_npz(f) for f in files]


def aggregate_edge_stats(
    stats_list: Sequence[Mapping[str, Any]],
    robust_stat: str = "p90",
    lambda_sigma: float = 0.5,
    nominal_stat: str = "mean",
) -> Dict[Tuple[int, int, int], EdgeAggregate]:
    """Aggregate per-prompt edge stats into a robust graph keyed by (ref,src,dst)."""
    buckets: Dict[Tuple[int, int, int], Dict[str, List[float]]] = {}
    meta: Dict[Tuple[int, int, int], Tuple[int, int]] = {}

    for st in stats_list:
        keys = np.asarray(st["edge_keys"])
        nominal = np.asarray(st["nominal_weight"], dtype=np.float64)
        sigma_c = np.asarray(st["sigma_calib"], dtype=np.float64)
        amp = np.asarray(st["amp_ratio"], dtype=np.float64)
        kvals = np.asarray(st["k"], dtype=np.int64)
        jumps = np.asarray(st["jump"], dtype=np.int64)
        robust_values = nominal + float(lambda_sigma) * sigma_c * amp
        for idx, key_arr in enumerate(keys):
            key = tuple(map(int, key_arr.tolist()))  # type: ignore[assignment]
            b = buckets.setdefault(key, {"robust": [], "nominal": [], "sigma": [], "amp": []})
            b["robust"].append(float(robust_values[idx]))
            b["nominal"].append(float(nominal[idx]))
            b["sigma"].append(float(sigma_c[idx]))
            b["amp"].append(float(amp[idx]))
            meta.setdefault(key, (int(kvals[idx]), int(jumps[idx])))

    graph: Dict[Tuple[int, int, int], EdgeAggregate] = {}
    for key, b in buckets.items():
        k, jump = meta[key]
        robust_arr = np.asarray(b["robust"], dtype=np.float64)
        nom_arr = np.asarray(b["nominal"], dtype=np.float64)
        sig_arr = np.asarray(b["sigma"], dtype=np.float64)
        amp_arr = np.asarray(b["amp"], dtype=np.float64)
        robust = float(aggregate_values(robust_arr, robust_stat, axis=0))
        nom = float(aggregate_values(nom_arr, nominal_stat, axis=0))
        sig = float(aggregate_values(sig_arr, robust_stat, axis=0))
        ampv = float(aggregate_values(amp_arr, "mean", axis=0))
        ref, src, dst = key
        graph[key] = EdgeAggregate(
            ref=ref,
            src=src,
            dst=dst,
            k=k,
            jump=jump,
            robust_weight=robust,
            nominal_agg=nom,
            sigma_agg=sig,
            amp_agg=ampv,
            prompt_count=len(robust_arr),
        )
    return graph


def solve_schedule_dp(
    graph: Mapping[Tuple[int, int, int], EdgeAggregate],
    num_inference_steps: int,
    budget: int,
    warmup_steps: int = 3,
    exact_budget: bool = True,
    peak_gamma: float = 0.0,
) -> Dict[str, Any]:
    """Solve a fixed online-available-reference schedule.

    The first `warmup_steps` edges are forced dense/Euler: 0->1->...->warmup_steps.
    Thereafter an edge src->dst uses ref=previous schedule node.
    """
    n = int(num_inference_steps)
    if n <= 0:
        raise ValueError("num_inference_steps must be positive")
    warm = int(warmup_steps)
    if warm < 1:
        warm = 1
    if warm >= n:
        warm = n - 1
    if budget < warm + 1:
        raise ValueError(f"budget={budget} is too small for warmup_steps={warm}; need at least {warm+1}")

    # dp maps (prev,curr) -> (cost,path_tuple) after b used edges.
    init_path = tuple(range(warm + 1))
    dp: Dict[Tuple[int, int], Tuple[float, Tuple[int, ...]]] = {(warm - 1, warm): (0.0, init_path)}
    all_layers: Dict[int, Dict[Tuple[int, int], Tuple[float, Tuple[int, ...]]]] = {warm: dp}

    best_at_end: List[Tuple[int, float, Tuple[int, ...]]] = []

    for b in range(warm, budget):
        next_dp: Dict[Tuple[int, int], Tuple[float, Tuple[int, ...]]] = {}
        for (prev, curr), (cost, path) in dp.items():
            if curr == n:
                # Already reached final; only meaningful for <= budget mode.
                if not exact_budget:
                    best_at_end.append((b, cost, path))
                continue
            # Candidate next states are exactly those for which the calibrated triplet exists.
            # This keeps K/ref constraints identical to calibration.
            for (ref, src, dst), edge in graph.items():
                if ref != prev or src != curr:
                    continue
                if dst <= curr or dst > n:
                    continue
                edge_cost = edge.robust_weight + float(peak_gamma) * edge.robust_weight * edge.robust_weight
                new_cost = cost + edge_cost
                key = (curr, dst)
                old = next_dp.get(key)
                if old is None or new_cost < old[0]:
                    next_dp[key] = (new_cost, path + (dst,))
        dp = next_dp
        all_layers[b + 1] = dp
        for (prev, curr), (cost, path) in dp.items():
            if curr == n:
                best_at_end.append((b + 1, cost, path))
        if not dp:
            break

    if exact_budget:
        candidates = [(b, cost, path) for (b, cost, path) in best_at_end if b == budget]
        if not candidates:
            # Fall back to any path <= budget rather than failing silently.
            candidates = best_at_end
    else:
        candidates = best_at_end
    if not candidates:
        raise RuntimeError(
            f"No schedule path found to final state {n} with budget={budget}, warmup={warm}. "
            "Try larger budget, smaller warmup, larger max_jump, or broader k_candidates."
        )
    used_budget, best_cost, path = min(candidates, key=lambda x: (x[1], abs(x[0] - budget)))

    edges: List[Dict[str, Any]] = []
    for idx in range(len(path) - 1):
        src = int(path[idx])
        dst = int(path[idx + 1])
        if idx < warm:
            edges.append({
                "src": src,
                "dst": dst,
                "ref": None,
                "K": None,
                "mode": "euler_warmup",
                "robust_weight": 0.0,
                "nominal_weight": 0.0,
                "sigma_calib": 0.0,
                "amp_ratio": 0.0,
            })
        else:
            ref = int(path[idx - 1])
            key = (ref, src, dst)
            edge = graph[key]
            edges.append({
                "src": src,
                "dst": dst,
                "ref": ref,
                "K": int(edge.k),
                "mode": "meancache",
                "robust_weight": float(edge.robust_weight),
                "nominal_weight": float(edge.nominal_agg),
                "sigma_calib": float(edge.sigma_agg),
                "amp_ratio": float(edge.amp_agg),
                "jump": int(edge.jump),
                "prompt_count": int(edge.prompt_count),
            })

    return {
        "nodes": [int(x) for x in path],
        "edges": edges,
        "budget_used": int(used_budget),
        "objective": float(best_cost),
        "warmup_steps": int(warm),
    }


def save_json(obj: Mapping[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def load_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
