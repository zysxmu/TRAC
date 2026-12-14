#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import imageio.v2 as imageio
import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity

from backend import REPO_ROOT
ME_DIR = Path(__file__).resolve().parent
BASE_DIR = ME_DIR
THIS_DIR = Path(__file__).resolve().parent
for p in [REPO_ROOT, ME_DIR, BASE_DIR, THIS_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

spec = importlib.util.spec_from_file_location('base_group_runner', BASE_DIR / 'run_group_shared_schedule_eval.py')
if spec is None or spec.loader is None:
    raise RuntimeError('failed to load base group runner')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
mod = runner.mod


def now_str() -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())


def log(msg: str, **fields: Any) -> None:
    parts = [f'[{now_str()}] {msg}']
    for k, v in fields.items():
        parts.append(f'{k}={v}')
    print(' '.join(parts), flush=True)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def append_csv_row(path: Path, fieldnames: Sequence[str], row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(fieldnames))
        if write_header:
            wr.writeheader()
        wr.writerow(row)
        f.flush()


def parse_int_set(text: Optional[str]) -> Set[int]:
    if text is None:
        return set()
    text = str(text).strip()
    if not text:
        return set()
    out: Set[int] = set()
    for part in text.split(','):
        part = part.strip()
        if part:
            out.add(int(part))
    return out


def parse_nodes(text: Optional[str], default_nodes: Sequence[int]) -> List[int]:
    if text is None or not str(text).strip():
        return list(default_nodes)
    nodes = sorted(parse_int_set(text))
    if not nodes or nodes[-1] != 50:
        nodes = [x for x in nodes if x != 50] + [50]
    return nodes


def default_boundary30_nodes() -> List[int]:
    # Budget10 first-group offline proxy30 schedule selected from
    # firstgroupdeal/tools/lixian_migrated_20260707/budget10_boundary_calib_proxy30.
    return [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
        20, 22, 24, 26, 27, 29, 32, 35, 38, 42,
        50,
    ]


def default_boundary_cfg_keep_nodes() -> List[int]:
    return [0, 1, 2, 3, 5, 7, 10, 14, 20, 28, 36, 45, 50]


def load_shared_nodes(path: Path) -> List[int]:
    obj = json.loads(path.read_text(encoding='utf-8'))
    if 'nodes' in obj:
        return [int(x) for x in obj['nodes']]
    if 'candidate_paths' in obj and obj['candidate_paths']:
        return [int(x) for x in obj['candidate_paths'][0]['nodes']]
    raise RuntimeError(f'cannot parse shared nodes from {path}')


def combine_cfg(cond: torch.Tensor, uncond: torch.Tensor, guidance_scale: float) -> torch.Tensor:
    return uncond + guidance_scale * (cond - uncond)


def combine_cfg_from_delta(cond: torch.Tensor, delta: torch.Tensor, guidance_scale: float) -> torch.Tensor:
    return cond + (guidance_scale - 1.0) * delta


def tensor_feature_stats(x: torch.Tensor) -> Dict[str, Any]:
    y = x.detach().float().reshape(-1)
    n = int(y.numel())
    if n == 0:
        feat: List[float] = []
    else:
        dim = int(getattr(run_firstgroupdeal_video, '_feature_dim', 128)) if 'run_firstgroupdeal_video' in globals() else 128
        dim = max(1, min(dim, n))
        if dim >= n:
            sample = y
        else:
            idx = torch.linspace(0, n - 1, steps=dim, device=y.device).round().long()
            sample = y.index_select(0, idx)
        rms = torch.sqrt(torch.mean(sample * sample) + 1e-12)
        feat = [float(v) for v in (sample / rms).detach().cpu().tolist()]
    return {
        'mean': float(y.mean().cpu()),
        'std': float(y.std(unbiased=False).cpu()),
        'l2': float(torch.linalg.vector_norm(y).cpu()),
        'abs_mean': float(y.abs().mean().cpu()),
        'feature_dim': int(len(feat)),
        'feature': feat,
    }


def shape_key_from_tensor(x: torch.Tensor) -> str:
    return 'x'.join(str(int(v)) for v in x.shape)


def rel_key_from_indices(rel: Sequence[int]) -> str:
    return ','.join(str(int(v)) for v in rel)


def rel_indices_for_group(infos: Sequence[Dict[str, Any]], group_id: int, vs: int) -> List[int]:
    rel: List[int] = []
    for info in infos:
        if info.get('role') == 'prefix':
            continue
        if int(info.get('g')) != int(group_id):
            continue
        rel.extend(int(idx) - int(vs) for idx in info.get('active_global', []))
    return rel


def predict_delta_taylor(
    last_delta: torch.Tensor,
    prev_delta: Optional[torch.Tensor],
    alpha: float,
    clip_rho: float = 0.0,
) -> torch.Tensor:
    """Damped first-order Taylor prediction for a cached CFG delta.

    The predictor is intentionally conservative: missing/mismatched history or
    alpha=0 falls back to zero-order reuse. When clip_rho>0, the correction
    norm is clipped to clip_rho * ||last_delta|| using tensor-side operations.
    """
    if prev_delta is None:
        return last_delta
    if tuple(prev_delta.shape) != tuple(last_delta.shape):
        return last_delta
    a = float(alpha)
    if a == 0.0:
        return last_delta
    update = a * (last_delta - prev_delta)
    rho = float(clip_rho)
    if rho > 0.0:
        upd_norm = torch.linalg.vector_norm(update.float())
        base_norm = torch.linalg.vector_norm(last_delta.float()).clamp_min(1e-12)
        max_norm = rho * base_norm
        scale = torch.clamp(max_norm / upd_norm.clamp_min(1e-12), max=1.0).to(
            device=update.device, dtype=update.dtype
        )
        update = update * scale

    return last_delta + update


def predict_delta_adaptive_secant(
    last_delta: torch.Tensor,
    prev_delta: Optional[torch.Tensor],
    *,
    alpha_max: float = 0.25,
    alpha_min: float = -0.20,
    norm_cap_ratio: float = 1.10,
) -> torch.Tensor:
    """Damped two-delta adaptive correction, not fixed-alpha Taylor.

    It trusts the secant direction only when consecutive cached CFG deltas
    have compatible direction, adapts the coefficient to norm growth/shrinkage,
    and caps the predicted norm. Missing history falls back to last_delta.
    """
    if prev_delta is None or last_delta is None:
        return last_delta
    eps = 1e-8
    last = last_delta
    prev = prev_delta.to(device=last.device, dtype=last.dtype)
    trend = last - prev
    lf = last.float().reshape(-1)
    pf = prev.float().reshape(-1)
    ln = torch.linalg.vector_norm(lf).clamp_min(eps)
    pn = torch.linalg.vector_norm(pf).clamp_min(eps)
    cosine = torch.sum(lf * pf) / (ln * pn)
    cosine = torch.nan_to_num(cosine, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1.0, 1.0)
    growth = (ln / pn - 1.0).clamp(-1.0, 1.0)
    trust = ((cosine - 0.10) / 0.90).clamp(0.0, 1.0)
    alpha = (0.50 * growth * trust).clamp(float(alpha_min), float(alpha_max))
    pred = last + alpha.to(dtype=last.dtype, device=last.device) * trend
    pred_norm = torch.linalg.vector_norm(pred.float().reshape(-1)).clamp_min(eps)
    max_norm = float(norm_cap_ratio) * ln
    if bool(pred_norm > max_norm):
        pred = pred * (max_norm / pred_norm).to(dtype=pred.dtype, device=pred.device)
    return pred


def predict_delta_adaptive_blend(
    last_delta: torch.Tensor,
    prev_delta: Optional[torch.Tensor],
    *,
    blend_min: float = 0.05,
    blend_max: float = 0.40,
    norm_cap_ratio: float = 1.05,
) -> torch.Tensor:
    """Two-delta conservative EMA reuse correction.

    Unlike fixed Taylor/secant extrapolation, this damps the reused CFG delta
    toward the previous cached delta only when the two cached deltas disagree
    in direction or norm. It is intended for hard top40 prompts where reused
    uncond delta spikes create aesthetic/imaging artifacts, while preserving
    the GCRS refresh graph and model-call count.
    """
    if prev_delta is None or last_delta is None:
        return last_delta
    eps = 1e-8
    last = last_delta
    prev = prev_delta.to(device=last.device, dtype=last.dtype)
    lf = last.float().reshape(-1)
    pf = prev.float().reshape(-1)
    ln = torch.linalg.vector_norm(lf).clamp_min(eps)
    pn = torch.linalg.vector_norm(pf).clamp_min(eps)
    cosine = torch.sum(lf * pf) / (ln * pn)
    cosine = torch.nan_to_num(cosine, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1.0, 1.0)
    # Direction disagreement and large norm jumps are signs that pure last-delta
    # reuse is stale; blend more in those cases, but keep the correction small.
    norm_jump = torch.abs(torch.log((ln / pn).clamp_min(eps))).clamp(0.0, 1.0)
    disagree = (1.0 - cosine).clamp(0.0, 2.0) * 0.5
    blend = (float(blend_min) + 0.45 * disagree + 0.20 * norm_jump).clamp(float(blend_min), float(blend_max))
    b = blend.to(dtype=last.dtype, device=last.device)
    pred = (1.0 - b) * last + b * prev
    pred_norm = torch.linalg.vector_norm(pred.float().reshape(-1)).clamp_min(eps)
    max_norm = float(norm_cap_ratio) * ln
    if bool(pred_norm > max_norm):
        pred = pred * (max_norm / pred_norm).to(dtype=pred.dtype, device=pred.device)
    return pred


def predict_delta_norm_trend(
    last_delta: torch.Tensor,
    prev_delta: Optional[torch.Tensor],
    *,
    alpha_max: float = 0.12,
    alpha_min: float = -0.12,
) -> torch.Tensor:
    """Direction-preserving two-delta correction.

    Fixed Taylor changes direction and was empirically weak here. This variant
    keeps the last cached CFG-delta direction and only adjusts its magnitude
    according to the previous-to-last norm trend under a cosine trust gate.
    """
    if prev_delta is None or last_delta is None:
        return last_delta
    eps = 1e-8
    last = last_delta
    prev = prev_delta.to(device=last.device, dtype=last.dtype)
    lf = last.float().reshape(-1)
    pf = prev.float().reshape(-1)
    ln = torch.linalg.vector_norm(lf).clamp_min(eps)
    pn = torch.linalg.vector_norm(pf).clamp_min(eps)
    cosine = torch.sum(lf * pf) / (ln * pn)
    cosine = torch.nan_to_num(cosine, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1.0, 1.0)
    growth = (ln / pn - 1.0).clamp(-1.0, 1.0)
    trust = ((cosine - 0.25) / 0.75).clamp(0.0, 1.0)
    alpha = (0.45 * growth * trust).clamp(float(alpha_min), float(alpha_max))
    return last * (1.0 + alpha.to(dtype=last.dtype, device=last.device))


def lowpass_nd_delta(x: torch.Tensor, sigma: float = 0.125) -> torch.Tensor:
    """Cheap FreqForcing-inspired low-pass filter for CFG-delta tensors.

    We filter only spatio-temporal dimensions, not batch/channel.  Typical
    SkyReels tensors are [B,T,C,H,W], while some paths may expose [B,N,C].
    The function falls back safely to 1D filtering over the group/token axis.
    """
    if x is None:
        return x
    xf = x.float()
    if xf.ndim <= 1:
        return xf
    if xf.ndim >= 5:
        # [B,T,C,H,W] common latent/video layout: filter T/H/W, keep C separate.
        dims = (1, 3, 4)
    elif xf.ndim == 4:
        # [B,T,N,C] or [B,T,H,W]-like: avoid the last dim as channel when possible.
        dims = (1, 2)
    else:
        # [B,T,C] / [B,N,C]
        dims = (1,)
    dims = tuple(d for d in dims if d < xf.ndim and xf.shape[d] > 1)
    if not dims:
        return xf
    spec = torch.fft.fftn(xf, dim=dims)
    filt = None
    for d in dims:
        freq = torch.fft.fftfreq(xf.shape[d], device=xf.device, dtype=xf.dtype)
        h = torch.exp(-0.5 * (freq / float(sigma)).pow(2))
        shape = [1] * xf.ndim
        shape[d] = xf.shape[d]
        h = h.reshape(shape)
        filt = h if filt is None else filt * h
    low = torch.fft.ifftn(spec * filt, dim=dims).real
    return low


def predict_delta_freq_anchor(
    last_delta: torch.Tensor,
    prev_delta: Optional[torch.Tensor],
    *,
    anchor_delta: Optional[torch.Tensor] = None,
    lambda_lf: float = 0.35,
    sigma: float = 0.125,
    update_cap_ratio: float = 0.08,
    trigger_ratio: float = 0.0,
    trigger_width: float = 0.05,
) -> torch.Tensor:
    """Frequency-aware CFG-delta reuse correction.

    FreqForcing says trajectory drift mostly lives in low frequencies.  For our
    GCRS reuse, keep the current cached delta's high-frequency detail, but pull
    only its low-frequency component toward the previous reliable refresh delta:

        delta' = last_delta + lambda * LPF(anchor_delta - last_delta)

    When trigger_ratio>0, the correction is drift-triggered: tiny low-frequency
    mismatches are left as plain GCRS reuse, while larger LF drift ramps up
    smoothly.  This keeps ideaD/fg/GCRS fixed: no new model calls, no attention
    branch, no dynamic graph; only reused CFG deltas are shaped before CFG combine.
    """
    if last_delta is None:
        return last_delta
    ref_delta = anchor_delta if anchor_delta is not None else prev_delta
    if ref_delta is None:
        return last_delta
    last = last_delta
    prev = ref_delta.to(device=last.device, dtype=last.dtype)
    diff = prev - last
    upd = lowpass_nd_delta(diff, sigma=float(sigma)).to(device=last.device, dtype=last.dtype)
    base_norm = torch.linalg.vector_norm(last.float().reshape(-1)).clamp_min(1e-8)
    if float(trigger_ratio) > 0.0:
        lf_norm = torch.linalg.vector_norm(upd.float().reshape(-1))
        drift_ratio = lf_norm / base_norm
        # Smooth sparse schedule from FreqForcing notes: avoid over-anchoring when
        # LF drift is already small, but allow stronger pull for real drift.
        denom = max(float(trigger_width), 1e-8)
        strength = ((drift_ratio - float(trigger_ratio)) / denom).clamp(0.0, 1.0)
        if bool(strength <= 0):
            return last_delta
        upd = upd * strength.to(device=upd.device, dtype=upd.dtype)
    upd = upd * float(lambda_lf)
    if float(update_cap_ratio) > 0.0:
        upd_norm = torch.linalg.vector_norm(upd.float().reshape(-1))
        max_norm = float(update_cap_ratio) * base_norm
        if bool(upd_norm > max_norm):
            upd = upd * (max_norm / upd_norm.clamp_min(1e-8)).to(dtype=upd.dtype, device=upd.device)
    return last + upd


def predict_delta_freq_anchor_norm(
    last_delta: torch.Tensor,
    prev_delta: Optional[torch.Tensor],
    *,
    anchor_delta: Optional[torch.Tensor] = None,
    lambda_lf: float = 0.35,
    sigma: float = 0.125,
    update_cap_ratio: float = 0.08,
) -> torch.Tensor:
    """Norm-preserving low-frequency anchoring.

    Compared with the base freq_anchor correction, this keeps the high-frequency
    residue from the last reused delta unchanged, and only swaps the low-frequency
    component after matching the anchor LF norm to the current LF norm.
    """
    if last_delta is None:
        return last_delta
    ref_delta = anchor_delta if anchor_delta is not None else prev_delta
    if ref_delta is None:
        return last_delta
    last = last_delta
    prev = ref_delta.to(device=last.device, dtype=last.dtype)
    lf_last = lowpass_nd_delta(last, sigma=float(sigma)).to(device=last.device, dtype=last.dtype)
    lf_prev = lowpass_nd_delta(prev, sigma=float(sigma)).to(device=last.device, dtype=last.dtype)
    hf_last = last - lf_last
    eps = 1e-8
    last_lf_norm = torch.linalg.vector_norm(lf_last.float().reshape(-1)).clamp_min(eps)
    prev_lf_norm = torch.linalg.vector_norm(lf_prev.float().reshape(-1)).clamp_min(eps)
    lf_prev = lf_prev * (last_lf_norm / prev_lf_norm)
    upd = (lf_prev - lf_last) * float(lambda_lf)
    if float(update_cap_ratio) > 0.0:
        upd_norm = torch.linalg.vector_norm(upd.float().reshape(-1))
        max_norm = float(update_cap_ratio) * torch.linalg.vector_norm(last.float().reshape(-1)).clamp_min(eps)
        if bool(upd_norm > max_norm):
            upd = upd * (max_norm / upd_norm.clamp_min(eps)).to(dtype=upd.dtype, device=upd.device)
    return hf_last + lf_last + upd


def predict_reused_delta(
    *, last_delta: torch.Tensor, prev_delta: Optional[torch.Tensor],
    reuse_delta_mode: str, alpha: float, clip_rho: float,
    anchor_delta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if str(reuse_delta_mode) == 'adaptive_secant':
        return predict_delta_adaptive_secant(last_delta, prev_delta)
    if str(reuse_delta_mode) == 'adaptive_blend':
        return predict_delta_adaptive_blend(last_delta, prev_delta)
    if str(reuse_delta_mode) == 'norm_trend':
        return predict_delta_norm_trend(last_delta, prev_delta)
    if str(reuse_delta_mode) == 'freq_anchor':
        return predict_delta_freq_anchor(last_delta, prev_delta, anchor_delta=anchor_delta, lambda_lf=0.35, sigma=0.125, update_cap_ratio=0.08)
    if str(reuse_delta_mode) == 'freq_anchor_strong':
        return predict_delta_freq_anchor(last_delta, prev_delta, anchor_delta=anchor_delta, lambda_lf=0.55, sigma=0.125, update_cap_ratio=0.12)
    if str(reuse_delta_mode) == 'freq_anchor_adaptive':
        return predict_delta_freq_anchor(last_delta, prev_delta, anchor_delta=anchor_delta, lambda_lf=0.55, sigma=0.125, update_cap_ratio=0.10, trigger_ratio=0.012, trigger_width=0.050)
    if str(reuse_delta_mode) == 'freq_anchor_norm':
        return predict_delta_freq_anchor_norm(last_delta, prev_delta, anchor_delta=anchor_delta, lambda_lf=0.40, sigma=0.125, update_cap_ratio=0.08)
    if str(reuse_delta_mode) == 'freq_anchor_persist':
        return predict_delta_freq_anchor(last_delta, prev_delta, anchor_delta=anchor_delta, lambda_lf=0.30, sigma=0.125, update_cap_ratio=0.06, trigger_ratio=0.010, trigger_width=0.045)
    if str(reuse_delta_mode) == 'freq_anchor_soft':
        return predict_delta_freq_anchor(last_delta, prev_delta, anchor_delta=anchor_delta, lambda_lf=0.25, sigma=0.125, update_cap_ratio=0.06)
    if float(alpha) != 0.0:
        return predict_delta_taylor(last_delta=last_delta, prev_delta=prev_delta, alpha=alpha, clip_rho=clip_rho)
    return last_delta


def reuse_scale_factor(
    base_scale: float,
    scale_schedule: str = '',
    *,
    group_k: Optional[int] = None,
    event_idx: Optional[int] = None,
    stale_gap: Optional[int] = None,
) -> float:
    """Small method-preserving reused-CFG-delta scale schedules.

    The default empty schedule exactly preserves the scalar reused_delta_scale
    behavior. Named schedules only change cached/predicted CFG deltas on reuse
    events; refresh events and the fixed GCRS graph are unchanged.
    """
    scale = float(base_scale)
    mode = str(scale_schedule or '').strip()
    if not mode or mode.lower() in {'none', 'constant', 'flat'}:
        return scale
    k = -1 if group_k is None else int(group_k)
    stale = 0 if stale_gap is None else max(0, int(stale_gap))
    # Conservative reuse-scale schedules.
    if mode == 'late_boost_108':
        if k >= 40:
            scale *= 1.08
        elif k >= 30:
            scale *= 1.04
    elif mode == 'late_boost_112':
        if k >= 40:
            scale *= 1.12
        elif k >= 30:
            scale *= 1.06
    elif mode == 'late_decay_096':
        if k >= 40:
            scale *= 0.96
        elif k >= 30:
            scale *= 0.98
    elif mode == 'early_boost_106':
        if 0 <= k <= 20:
            scale *= 1.06
        elif 20 < k <= 30:
            scale *= 1.03
    elif mode == 'mid_boost_106':
        if 20 <= k <= 38:
            scale *= 1.06
    elif mode == 'stale_boost_104':
        scale *= 1.0 + 0.04 * min(stale, 4) / 4.0
    elif mode == 'stale_decay_096':
        scale *= 1.0 - 0.04 * min(stale, 4) / 4.0
    elif mode.startswith('piecewise:'):
        # Format: piecewise:0-20=1.02,21-35=1.05,36-50=1.08
        spec = mode.split(':', 1)[1]
        for part in spec.split(','):
            part = part.strip()
            if not part or '=' not in part:
                continue
            rng, val = part.split('=', 1)
            try:
                lo, hi = [int(x) for x in rng.split('-', 1)]
                mult = float(val)
            except Exception:
                continue
            if lo <= k <= hi:
                scale *= mult
                break
    return float(scale)


class GateState:
    def __init__(self, last_refresh_k: int, last_seen_k: int, acc_gap: int = 0) -> None:
        self.last_refresh_k = int(last_refresh_k)
        self.last_seen_k = int(last_seen_k)
        self.acc_gap = int(acc_gap)


class GateDecision:
    def __init__(
        self,
        refresh: bool,
        reason: str,
        triggering_group: Optional[int],
        triggering_k: Optional[int],
    ) -> None:
        self.refresh = bool(refresh)
        self.reason = str(reason)
        self.triggering_group = None if triggering_group is None else int(triggering_group)
        self.triggering_k = None if triggering_k is None else int(triggering_k)


def decide_gate_refresh(
    *,
    states: Dict[int, GateState],
    group_k_pairs: Sequence[Tuple[int, int]],
    gate_mode: str,
    early_protect_until: int,
    gap_threshold: int,
    acc_threshold: int,
    step_threshold: int = 999,
) -> GateDecision:
    if not group_k_pairs:
        return GateDecision(True, 'no_full_group', None, None)
    mode = str(gate_mode)
    use_gap = mode in {'early_gap', 'early_gap_acc'}
    use_acc = mode in {'early_acc', 'early_gap_acc', 'early_step_acc'}
    use_step = mode in {'early_step', 'early_step_acc'}
    for group_id, local_k in group_k_pairs:
        gid = int(group_id)
        k = int(local_k)
        state = states.get(gid)
        if state is None:
            return GateDecision(True, 'no_group_cache', gid, k)
        if k <= int(early_protect_until) and k != int(state.last_refresh_k):
            return GateDecision(True, 'early_protect', gid, k)
        step_gap = max(0, k - int(state.last_seen_k))
        if use_gap and (k - int(state.last_refresh_k)) >= int(gap_threshold):
            return GateDecision(True, 'gap_threshold', gid, k)
        if use_step and step_gap >= int(step_threshold):
            return GateDecision(True, 'step_threshold', gid, k)
        if use_acc and (int(state.acc_gap) + step_gap) >= int(acc_threshold):
            return GateDecision(True, 'acc_threshold', gid, k)
    return GateDecision(False, 'reuse_delta', None, None)


def update_gate_states_after_decision(
    states: Dict[int, GateState],
    *,
    group_k_pairs: Sequence[Tuple[int, int]],
    refresh: bool,
) -> None:
    for group_id, local_k in group_k_pairs:
        gid = int(group_id)
        k = int(local_k)
        state = states.get(gid)
        if state is None:
            states[gid] = GateState(last_refresh_k=k, last_seen_k=k, acc_gap=0)
            continue
        if refresh:
            state.last_refresh_k = k
            state.last_seen_k = k
            state.acc_gap = 0
        else:
            step_gap = max(0, k - int(state.last_seen_k))
            state.acc_gap = int(state.acc_gap) + step_gap
            state.last_seen_k = k


def _anchor_group_from_prefix(prefix_groups: Any) -> int:
    if isinstance(prefix_groups, (set, frozenset, list, tuple)):
        return int(min(prefix_groups)) if prefix_groups else 0
    return int(prefix_groups)


def rel_indices_for_group(infos: Sequence[Dict[str, Any]], group_id: int, vs: int) -> List[int]:
    rel: List[int] = []
    for info in infos:
        if info.get('role') == 'prefix':
            continue
        if int(info.get('g')) != int(group_id):
            continue
        rel.extend(int(idx) - int(vs) for idx in info.get('active_global', []))
    return rel


def update_anchor_delta_cache_from_row(
    *,
    full_cond: torch.Tensor,
    full_uncond: torch.Tensor,
    infos: Sequence[Dict[str, Any]],
    anchor_group: int,
    vs: int,
) -> Optional[torch.Tensor]:
    """Return the anchor group's CFG delta slice from a row where uncond was computed.

    This helper is intentionally slice-based for tests/diagnostics. Runtime currently keeps a
    full-row delta cache so prefix positions in the same transformer call remain valid too.
    """
    rel = rel_indices_for_group(infos, anchor_group, vs)
    if not rel:
        return None
    return (full_cond - full_uncond)[:, rel].detach()


def combine_anchor_slice_from_cached_delta(
    *,
    full_cond: torch.Tensor,
    delta: torch.Tensor,
    infos: Sequence[Dict[str, Any]],
    anchor_group: int,
    vs: int,
    guidance_scale: float,
) -> torch.Tensor:
    """Create a tensor whose anchor slice uses cached CFG delta.

    Non-anchor entries are left zero by design; the main runner only uses this helper for
    unit-level validation, while runtime reuse keeps the full-row cache to preserve prefix noise.
    """
    rel = rel_indices_for_group(infos, anchor_group, vs)
    if not rel:
        raise ValueError(f'anchor group {anchor_group} not active in row')
    if tuple(delta.shape) != tuple(full_cond[:, rel].shape):
        raise ValueError(f'anchor delta shape mismatch: cached={tuple(delta.shape)} current={tuple(full_cond[:, rel].shape)}')
    out = torch.zeros_like(full_cond)
    out[:, rel] = combine_cfg_from_delta(full_cond[:, rel], delta.to(device=full_cond.device, dtype=full_cond.dtype), guidance_scale)
    return out


def save_video(path: Path, video: np.ndarray, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(path), video, fps=fps, quality=8, output_params=['-loglevel', 'error'])


def load_video_rgb(path: Path) -> np.ndarray:
    reader = imageio.get_reader(str(path))
    frames = [np.asarray(frame, dtype=np.uint8) for frame in reader]
    reader.close()
    if not frames:
        raise RuntimeError(f'failed to load frames from {path}')
    return np.stack(frames, axis=0)


def align_videos(ref: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    t = min(ref.shape[0], test.shape[0])
    if ref.shape[1:] != test.shape[1:]:
        raise ValueError(f'shape mismatch {ref.shape} vs {test.shape}')
    return ref[:t], test[:t]


def compute_metrics_from_arrays(ref_rgb: np.ndarray, test_rgb: np.ndarray, lpips_fn: torch.nn.Module, device: torch.device) -> Dict[str, float]:
    ref_rgb, test_rgb = align_videos(ref_rgb, test_rgb)
    psnr_vals: List[float] = []
    ssim_vals: List[float] = []
    lpips_vals: List[float] = []
    with torch.no_grad():
        for ref_f, test_f in zip(ref_rgb, test_rgb):
            ref01 = ref_f.astype(np.float32) / 255.0
            test01 = test_f.astype(np.float32) / 255.0
            mse = float(np.mean((ref01 - test01) ** 2))
            psnr_vals.append(float(20.0 * np.log10(1.0) - 10.0 * np.log10(max(mse, 1e-12))))
            ssim_vals.append(float(structural_similarity(ref01, test01, channel_axis=2, data_range=1.0)))
            ref_t = torch.from_numpy(ref_f).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
            test_t = torch.from_numpy(test_f).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
            ref_t = ref_t * 2.0 - 1.0
            test_t = test_t * 2.0 - 1.0
            lpips_vals.append(float(lpips_fn(ref_t, test_t).mean().detach().cpu()))
    return {
        'psnr_mean': float(np.mean(psnr_vals)),
        'ssim_mean': float(np.mean(ssim_vals)),
        'lpips_mean': float(np.mean(lpips_vals)),
    }


def is_generated_anchor(info: Dict[str, Any], prefix_groups: int) -> bool:
    return info.get('role') != 'prefix' and int(info['g']) == int(prefix_groups)


def decide_full_groups_firstgroupdeal(
    infos: List[Dict[str, Any]],
    *,
    interior_keep_set: Set[int],
    boundary_keep_set: Set[int],
    mode: str,
    prefix_groups: Any = 0,
    scheme: str = 'first_full_then_shared',
) -> Set[int]:
    """Select full groups for first-group offline boundary + shared-node schedule.

    The anchor group (the first generated group after prefix) uses boundary_keep_set;
    later generated groups use interior_keep_set. If any later generated group is
    full in the row, the anchor is forced full to preserve the base runner's
    contiguous-prefix full transformer-call invariant.
    """
    _ = scheme  # kept for compatibility with older tests/call sites.
    gen_infos = [x for x in infos if x.get('role') != 'prefix']
    anchor_g = _anchor_group_from_prefix(prefix_groups)
    if mode in {'baseline', 'boundary_cfg_reuse'}:
        out: Set[int] = set()
        for x in gen_infos:
            g = int(x['g'])
            k = x.get('k')
            if g == anchor_g:
                out.add(g)
            elif k in interior_keep_set:
                out.add(g)
        return out
    if mode == 'boundary_schedule':
        out: Set[int] = set()
        anchor_active = False
        anchor_keep = False
        for x in gen_infos:
            g = int(x['g'])
            k = x.get('k')
            if g == anchor_g:
                anchor_active = True
                anchor_keep = k in boundary_keep_set
            elif k in interior_keep_set:
                out.add(g)
        if anchor_active and (anchor_keep or bool(out)):
            out.add(anchor_g)
        return out
    raise ValueError(f'unknown mode={mode}')


def run_firstgroupdeal_video(
    pipe,
    *,
    prompt: str,
    shared_nodes: Sequence[int],
    boundary_nodes: Sequence[int],
    boundary_cfg_nodes: Sequence[int],
    mode: str,
    height: int,
    width: int,
    num_frames: int,
    base_num_frames: int,
    overlap_history: int,
    addnoise_condition: int,
    ar_step: int,
    causal_block_size: int,
    num_inference_steps: int,
    shift: float,
    guidance_scale: float,
    fps: int,
    seed: int,
    cfg_mode: str,
    gate_mode: str,
    early_protect_until: int,
    gap_threshold: int,
    acc_threshold: int,
    step_threshold: int,
    taylor_alpha: float,
    taylor_clip_rho: float,
    reused_delta_scale: float = 1.0,
    reused_delta_scale_schedule: str = '',
    reuse_delta_mode: str = 'last',
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    if mode not in {'baseline', 'boundary_schedule', 'boundary_cfg_reuse'}:
        raise ValueError(f'unknown mode={mode}')
    if cfg_mode not in {'baseline', 'delta_reuse', 'collect_full', 'fixed_graph'}:
        raise ValueError(f'unknown cfg_mode={cfg_mode}')
    if reuse_delta_mode not in {'last', 'adaptive_secant', 'adaptive_blend', 'norm_trend', 'freq_anchor', 'freq_anchor_strong', 'freq_anchor_adaptive', 'freq_anchor_norm', 'freq_anchor_persist', 'freq_anchor_soft'}:
        raise ValueError(f'unknown reuse_delta_mode={reuse_delta_mode}')
    mod.set_seed(seed)
    latent_height = height // 8
    latent_width = width // 8
    latent_length = (num_frames - 1) // 4 + 1
    base_latent = (base_num_frames - 1) // 4 + 1
    overlap_latent = (overlap_history - 1) // 4 + 1
    interior_keep_set = set(int(x) for x in shared_nodes[:-1])
    boundary_keep_set = set(int(x) for x in boundary_nodes[:-1])
    boundary_cfg_keep_set = set(int(x) for x in boundary_cfg_nodes[:-1])
    interior_edge_order = mod.build_edge_order_from_nodes(num_inference_steps, shared_nodes)
    boundary_edge_order = mod.build_edge_order_from_nodes(num_inference_steps, boundary_nodes)
    args_obj = mod.make_runtime_args(use_kvrange=False, use_compress=False, kvrange=0, budget_block=0, nooptimize=False)
    prompt_embeds, negative_prompt_embeds, fps_embeds = mod._prepare_text(pipe, prompt, mod.NEGATIVE_PROMPT, guidance_scale, fps)
    pipe.scheduler.set_timesteps(num_inference_steps, device=prompt_embeds.device, shift=shift)
    init_timesteps = pipe.scheduler.timesteps
    mod._reset_segment_state(
        pipe,
        base_num_frames_latent=base_latent,
        overlap_history_frames=overlap_latent,
        causal_block_size=causal_block_size,
        num_inference_steps=num_inference_steps,
        args=args_obj,
    )
    n_iter = 1 + (latent_length - base_latent - 1) // (base_latent - overlap_latent) + 1
    gen = torch.Generator(device='cuda').manual_seed(seed)
    output_video = None
    gate_states: Dict[int, GateState] = {}
    fixed_refresh_event_indices: Set[int] = set(int(x) for x in getattr(run_firstgroupdeal_video, '_fixed_refresh_event_indices', set()))
    cfg_event_idx = 0
    stats: Dict[str, Any] = {
        'mode': mode,
        'cfg_mode': cfg_mode,
        'gate_mode': str(gate_mode),
        'early_protect_until': int(early_protect_until),
        'gap_threshold': int(gap_threshold),
        'acc_threshold': int(acc_threshold),
        'step_threshold': int(step_threshold),
        'taylor_alpha': float(taylor_alpha),
        'taylor_clip_rho': float(taylor_clip_rho),
        'reused_delta_scale': float(reused_delta_scale),
        'reused_delta_scale_schedule': str(reused_delta_scale_schedule or ''),
        'reuse_delta_mode': str(reuse_delta_mode),
        'taylor_order': 1,
        'shared_nodes': list(map(int, shared_nodes)),
        'boundary_nodes': list(map(int, boundary_nodes)),
        'boundary_cfg_nodes': list(map(int, boundary_cfg_nodes)),
        'cond_calls': 0,
        'uncond_calls': 0,
        'uncond_reuse_calls': 0,
        'group_aware_reuse_events': 0,
        'coverage_mismatch_reuse': 0,
        'anchor_full_events': 0,
        'anchor_jvp_events': 0,
        'later_full_events': 0,
        'later_jvp_events': 0,
        'refresh_reasons': {},
        'events': [],
        'cfg_event_records': [],
        'fixed_refresh_event_indices': sorted(int(x) for x in fixed_refresh_event_indices),
        'kv_bank_branch_mode': 'explicit_cfg_branch',
        'kv_bank_branch_mismatch_events': 0,
        'kv_bank_branch_modes': [],
        'clean_audit_pass': False,
    }
    log('RUN_START', mode=mode, prompt=prompt[:48])
    torch.cuda.empty_cache(); gc.collect(); torch.cuda.synchronize()
    t0 = time.time()
    with torch.cuda.amp.autocast(dtype=pipe.transformer.dtype), torch.no_grad():
        persistent_lf_anchor_delta_by_group: Dict[int, torch.Tensor] = {}
        for seg_idx in range(n_iter):
            mod._reset_per_iter_state(pipe, args=args_obj)
            last_delta_by_group: Dict[int, torch.Tensor] = {}
            prev_delta_by_group: Dict[int, Optional[torch.Tensor]] = {}
            # FreqForcing-inspired segment-local EMA anchor, updated only from
            # true refresh deltas; persistent_lf_anchor_delta_by_group is kept
            # across AR segments for the p66 persistent-anchor mode.
            lf_anchor_delta_by_group: Dict[int, torch.Tensor] = {}
            last_delta_meta_by_group: Dict[int, Dict[str, Any]] = {}
            gate_states = {}
            latents, prefix_latent_len, base_num_frames_iter = mod.prepare_segment_iteration(
                pipe,
                output_video=output_video,
                prompt_device=prompt_embeds.device,
                overlap_history=overlap_history,
                base_latent=base_latent,
                overlap_latent=overlap_latent,
                latent_length=latent_length,
                seg_idx=seg_idx,
                causal_block_size=causal_block_size,
                latent_height=latent_height,
                latent_width=latent_width,
                generator=gen,
            )
            step_matrix, step_update_mask, valid_interval, sample_schedulers, pre_map, post_map = mod.build_segment_runtime(
                pipe=pipe,
                base_num_frames_iter=base_num_frames_iter,
                init_timesteps=init_timesteps,
                ar_step=ar_step,
                prefix_latent_len=prefix_latent_len,
                causal_block_size=causal_block_size,
                num_inference_steps=num_inference_steps,
                prompt_device=prompt_embeds.device,
                shift=shift,
            )
            num_groups = base_num_frames_iter // causal_block_size
            prefix_groups = prefix_latent_len // causal_block_size
            anchor_group = int(prefix_groups)
            group_map = runner.build_group_map(base_num_frames_iter, causal_block_size)
            group_step_counter = [0] * num_groups
            group_logs = runner.init_group_logs(num_groups, prefix_groups)
            pipe.transformer.to(pipe.device)
            log('SEG_START', mode=mode, seg=seg_idx + 1, rows=step_matrix.shape[0], num_groups=num_groups, prefix_groups=prefix_groups)
            for row_idx, timestep_i in enumerate(step_matrix):
                update_mask_i = step_update_mask[row_idx]
                vs, ve = valid_interval[row_idx]
                infos = runner.active_group_infos(group_map, update_mask_i, timestep_i, vs, ve, prefix_groups, seg_idx, group_step_counter)
                if not infos:
                    continue
                full_groups = decide_full_groups_firstgroupdeal(
                    infos,
                    interior_keep_set=interior_keep_set,
                    boundary_keep_set=boundary_keep_set,
                    mode=mode,
                    prefix_groups=prefix_groups,
                )
                prefix_ok, last_full_g = runner.contiguous_prefix_full(infos, full_groups)
                full_noise_pred = None
                if not prefix_ok:
                    # Safety fallback mirrors base runner. This should not happen for planned modes,
                    # because anchor is forced full whenever later full groups are active.
                    full_groups = {int(x['g']) for x in infos if x['role'] != 'prefix'}
                    last_full_g = max(full_groups) if full_groups else None
                elif full_groups:
                    last_full_g = max(full_groups)
                else:
                    last_full_g = None

                if last_full_g is not None:
                    timestep_full = timestep_i[None, vs:ve].clone()
                    latent_model_input = [latents[0][:, vs:ve, :, :].clone()]
                    update_mask_i_full = torch.zeros_like(update_mask_i)
                    cutoff = (last_full_g + 1) * causal_block_size
                    for idx in range(vs, min(ve, cutoff)):
                        update_mask_i_full[idx] = update_mask_i[idx]
                    if addnoise_condition > 0 and vs < prefix_latent_len:
                        noise_factor = 0.001 * addnoise_condition
                        limit_abs = min(prefix_latent_len, ve)
                        if limit_abs > vs:
                            local_limit = limit_abs - vs
                            latent_model_input[0][:, :local_limit] = (
                                latent_model_input[0][:, :local_limit] * (1.0 - noise_factor)
                                + torch.randn_like(latent_model_input[0][:, :local_limit]) * noise_factor
                            )
                            timestep_full[:, :local_limit] = addnoise_condition
                    if not pipe.do_classifier_free_guidance:
                        full_noise_pred = pipe.transformer(
                            torch.stack([latent_model_input[0]]),
                            t=timestep_full,
                            context=prompt_embeds,
                            fps=fps_embeds,
                            update_mask_i=update_mask_i_full,
                            cfg_branch='cond',
                        )[0]
                    else:
                        full_cond = pipe.transformer(
                            torch.stack([latent_model_input[0]]),
                            t=timestep_full,
                            context=prompt_embeds,
                            fps=fps_embeds,
                            update_mask_i=update_mask_i_full,
                            cfg_branch='cond',
                        )[0]
                        if getattr(pipe.transformer, '_flowcache_last_cfg_branch', None) != 'cond':
                            stats['kv_bank_branch_mismatch_events'] += 1
                            raise RuntimeError('KVBank branch mismatch: cond call did not use cond/even bank')
                        mode_now = getattr(pipe.transformer, '_flowcache_kv_bank_branch_mode', None)
                        if mode_now and mode_now not in stats['kv_bank_branch_modes']:
                            stats['kv_bank_branch_modes'].append(mode_now)
                        stats['cond_calls'] += 1
                        full_group_k_pairs = sorted(
                            (int(x['g']), int(x['k'])) for x in infos
                            if x['role'] != 'prefix' and int(x['g']) in full_groups and x.get('k') is not None
                        )
                        full_k_values = [int(k) for _, k in full_group_k_pairs]
                        current_event_idx = int(cfg_event_idx)
                        cfg_event_idx += 1
                        shape_key = shape_key_from_tensor(full_cond)
                        target_groups = sorted(int(g) for g in full_groups)
                        target_group_k_by_group = {int(g): int(k) for g, k in full_group_k_pairs}
                        target_group_rel_by_group: Dict[int, List[int]] = {}
                        target_group_slice_shape_by_group: Dict[int, str] = {}
                        cache_hit_groups: List[int] = []
                        cache_miss_groups: List[int] = []
                        cache_source_event_by_group: Dict[int, Optional[int]] = {}
                        cache_source_group_k_by_group: Dict[int, Optional[int]] = {}
                        cache_source_rel_key_by_group: Dict[int, Optional[str]] = {}
                        cache_source_shape_key_by_group: Dict[int, Optional[str]] = {}
                        prefix_active = any(info.get('role') == 'prefix' for info in infos)
                        for g in target_groups:
                            rel = rel_indices_for_group(infos, g, vs)
                            target_group_rel_by_group[g] = rel
                            target_group_slice_shape_by_group[g] = shape_key_from_tensor(full_cond[:, rel])
                            cache_source_event_by_group[g] = None
                            cache_source_group_k_by_group[g] = None
                            cache_source_rel_key_by_group[g] = None
                            cache_source_shape_key_by_group[g] = None
                            cached_delta = last_delta_by_group.get(g)
                            cached_meta = last_delta_meta_by_group.get(g)
                            hit = (
                                cached_delta is not None
                                and cached_meta is not None
                                and int(cached_meta.get('seg_idx', -1)) == int(seg_idx)
                                and tuple(int(x) for x in cached_meta.get('rel', [])) == tuple(int(x) for x in rel)
                                and tuple(cached_delta.shape) == tuple(full_cond[:, rel].shape)
                            )
                            if hit:
                                cache_hit_groups.append(g)
                                cache_source_event_by_group[g] = int(cached_meta.get('event_idx', -1))
                                cache_source_group_k_by_group[g] = int(cached_meta.get('group_k', -1))
                                cache_source_rel_key_by_group[g] = str(cached_meta.get('rel_key', ''))
                                cache_source_shape_key_by_group[g] = str(cached_meta.get('slice_shape_key', ''))
                            else:
                                cache_miss_groups.append(g)
                        event_delta_for_log: Optional[torch.Tensor] = None
                        group_aware_reuse = False
                        if cfg_mode == 'baseline':
                            refresh, reason = True, 'baseline'
                            gate_decision = GateDecision(True, 'baseline', None, None)
                        elif cfg_mode == 'collect_full':
                            refresh, reason = True, 'collect_full'
                            gate_decision = GateDecision(True, 'collect_full', None, None)
                        elif cfg_mode == 'fixed_graph':
                            if current_event_idx in fixed_refresh_event_indices:
                                refresh, reason = True, 'fixed_graph_refresh'
                            elif prefix_active:
                                refresh, reason = True, 'prefix_active_refresh'
                            elif cache_miss_groups:
                                refresh, reason = True, 'group_cache_miss'
                            else:
                                refresh, reason = False, 'fixed_graph_reuse'
                                group_aware_reuse = True
                            gate_decision = GateDecision(bool(refresh), str(reason), None, None)
                        else:
                            gate_decision = decide_gate_refresh(
                                states=gate_states,
                                group_k_pairs=full_group_k_pairs,
                                gate_mode=gate_mode,
                                early_protect_until=early_protect_until,
                                gap_threshold=gap_threshold,
                                acc_threshold=acc_threshold,
                                step_threshold=step_threshold,
                            )
                            refresh, reason = bool(gate_decision.refresh), str(gate_decision.reason)
                            if not refresh:
                                if prefix_active:
                                    refresh, reason = True, 'prefix_active_refresh'
                                elif cache_miss_groups:
                                    refresh, reason = True, 'group_cache_miss'
                                else:
                                    reason = 'group_cache_taylor_reuse'
                                    group_aware_reuse = True
                        stats['refresh_reasons'][reason] = int(stats['refresh_reasons'].get(reason, 0)) + 1
                        if group_aware_reuse and (prefix_active or cache_miss_groups or not target_groups):
                            stats['coverage_mismatch_reuse'] += 1
                            raise RuntimeError(
                                f'coverage mismatch reuse blocked at event {current_event_idx}: '
                                f'prefix_active={prefix_active}, misses={cache_miss_groups}, target_groups={target_groups}'
                            )
                        if refresh:
                            full_uncond = pipe.transformer(
                                torch.stack([latent_model_input[0]]),
                                t=timestep_full,
                                context=negative_prompt_embeds,
                                fps=fps_embeds,
                                update_mask_i=update_mask_i_full,
                                cfg_branch='uncond',
                            )[0]
                            if getattr(pipe.transformer, '_flowcache_last_cfg_branch', None) != 'uncond':
                                stats['kv_bank_branch_mismatch_events'] += 1
                                raise RuntimeError('KVBank branch mismatch: uncond call did not use uncond/odd bank')
                            mode_now = getattr(pipe.transformer, '_flowcache_kv_bank_branch_mode', None)
                            if mode_now and mode_now not in stats['kv_bank_branch_modes']:
                                stats['kv_bank_branch_modes'].append(mode_now)
                            stats['uncond_calls'] += 1
                            new_delta = (full_cond - full_uncond).detach()
                            event_delta_for_log = new_delta
                            update_gate_states_after_decision(gate_states, group_k_pairs=full_group_k_pairs, refresh=True)
                            full_noise_pred = combine_cfg(full_cond, full_uncond, guidance_scale)
                            for g in target_groups:
                                rel = target_group_rel_by_group[g]
                                slice_delta = new_delta[:, rel].detach()
                                last_delta_meta_by_group[g] = {
                                    'event_idx': current_event_idx,
                                    'seg_idx': int(seg_idx),
                                    'row_idx': int(row_idx),
                                    'group_id': int(g),
                                    'group_k': int(target_group_k_by_group[g]),
                                    'rel': [int(x) for x in rel],
                                    'rel_key': rel_key_from_indices(rel),
                                    'slice_shape_key': shape_key_from_tensor(slice_delta),
                                }
                                prev_delta_by_group[g] = last_delta_by_group.get(g)
                                if str(reuse_delta_mode) in {'freq_anchor', 'freq_anchor_strong', 'freq_anchor_adaptive', 'freq_anchor_norm', 'freq_anchor_soft'}:
                                    old_anchor = lf_anchor_delta_by_group.get(g)
                                    if old_anchor is None or tuple(old_anchor.shape) != tuple(slice_delta.shape):
                                        lf_anchor_delta_by_group[g] = slice_delta.detach()
                                    else:
                                        # Slow EMA over reliable refresh deltas: a compact spectral self-anchor.
                                        anc = old_anchor.to(device=slice_delta.device, dtype=slice_delta.dtype)
                                        lf_anchor_delta_by_group[g] = (0.90 * anc + 0.10 * slice_delta.detach()).detach()
                                if str(reuse_delta_mode) in {'freq_anchor_persist'}:
                                    old_persist = persistent_lf_anchor_delta_by_group.get(g)
                                    if old_persist is None or tuple(old_persist.shape) != tuple(slice_delta.shape):
                                        persistent_lf_anchor_delta_by_group[g] = lowpass_nd_delta(slice_delta).detach()
                                last_delta_by_group[g] = slice_delta
                                cache_source_event_by_group[g] = current_event_idx
                                cache_source_group_k_by_group[g] = int(target_group_k_by_group[g])
                                cache_source_rel_key_by_group[g] = rel_key_from_indices(rel)
                                cache_source_shape_key_by_group[g] = shape_key_from_tensor(slice_delta)
                        else:
                            stats['uncond_reuse_calls'] += 1
                            if group_aware_reuse:
                                stats['group_aware_reuse_events'] += 1
                            update_gate_states_after_decision(gate_states, group_k_pairs=full_group_k_pairs, refresh=False)
                            delta_log = torch.zeros_like(full_cond)
                            full_noise_pred = full_cond.clone()
                            if cfg_mode == 'fixed_graph':
                                for g in target_groups:
                                    rel = target_group_rel_by_group[g]
                                    # Keep the same fixed guidance refresh graph,
                                    # but optionally predict reused CFG delta with clipped first-order
                                    # group-local Taylor extrapolation. alpha=0 preserves original behavior.
                                    anchor_ref = lf_anchor_delta_by_group.get(g)
                                    if str(reuse_delta_mode) in {'freq_anchor_persist'}:
                                        anchor_ref = persistent_lf_anchor_delta_by_group.get(g, anchor_ref)
                                    predicted_delta = predict_reused_delta(
                                        last_delta=last_delta_by_group[g],
                                        prev_delta=prev_delta_by_group.get(g),
                                        reuse_delta_mode=reuse_delta_mode,
                                        alpha=taylor_alpha,
                                        clip_rho=taylor_clip_rho,
                                        anchor_delta=anchor_ref,
                                    ).to(device=full_cond.device, dtype=full_cond.dtype)
                                    scale_factor = reuse_scale_factor(
                                        reused_delta_scale, reused_delta_scale_schedule,
                                        group_k=target_group_k_by_group.get(g),
                                        event_idx=current_event_idx,
                                        stale_gap=current_event_idx - int(cache_source_event_by_group.get(g, current_event_idx)),
                                    )
                                    if float(scale_factor) != 1.0:
                                        predicted_delta = predicted_delta * float(scale_factor)
                                    delta_log[:, rel] = predicted_delta
                                    full_noise_pred[:, rel] = combine_cfg_from_delta(
                                        full_cond[:, rel],
                                        predicted_delta,
                                        guidance_scale,
                                    )
                            else:
                                for g in target_groups:
                                    rel = target_group_rel_by_group[g]
                                    anchor_ref = lf_anchor_delta_by_group.get(g)
                                    if str(reuse_delta_mode) in {'freq_anchor_persist'}:
                                        anchor_ref = persistent_lf_anchor_delta_by_group.get(g, anchor_ref)
                                    predicted_delta = predict_reused_delta(
                                        last_delta=last_delta_by_group[g],
                                        prev_delta=prev_delta_by_group.get(g),
                                        reuse_delta_mode=reuse_delta_mode,
                                        alpha=taylor_alpha,
                                        clip_rho=taylor_clip_rho,
                                        anchor_delta=anchor_ref,
                                    ).to(device=full_cond.device, dtype=full_cond.dtype)
                                    scale_factor = reuse_scale_factor(
                                        reused_delta_scale, reused_delta_scale_schedule,
                                        group_k=target_group_k_by_group.get(g),
                                        event_idx=current_event_idx,
                                        stale_gap=current_event_idx - int(cache_source_event_by_group.get(g, current_event_idx)),
                                    )
                                    if float(scale_factor) != 1.0:
                                        predicted_delta = predicted_delta * float(scale_factor)
                                    delta_log[:, rel] = predicted_delta
                                    full_noise_pred[:, rel] = combine_cfg_from_delta(
                                        full_cond[:, rel],
                                        predicted_delta,
                                        guidance_scale,
                                    )
                            event_delta_for_log = delta_log
                        if len(stats['cfg_event_records']) < int(getattr(run_firstgroupdeal_video, '_event_log_limit', 20000)) and event_delta_for_log is not None:
                            feat = tensor_feature_stats(event_delta_for_log)
                            stats['cfg_event_records'].append({
                                'event_idx': current_event_idx,
                                'seg_idx': int(seg_idx),
                                'row_idx': int(row_idx),
                                'full_group_k_pairs': [(int(g), int(k)) for g, k in full_group_k_pairs],
                                'full_k_values': full_k_values,
                                'target_groups': [int(g) for g in target_groups],
                                'target_group_k_by_group': {str(g): int(target_group_k_by_group[g]) for g in target_groups},
                                'target_group_rel_key_by_group': {str(g): rel_key_from_indices(target_group_rel_by_group[g]) for g in target_groups},
                                'target_group_shape_key_by_group': {str(g): target_group_slice_shape_by_group[g] for g in target_groups},
                                'cache_hit_groups': [int(g) for g in cache_hit_groups],
                                'cache_miss_groups': [int(g) for g in cache_miss_groups],
                                'cache_source_event_by_group': {str(g): cache_source_event_by_group[g] for g in target_groups},
                                'cache_source_group_k_by_group': {str(g): cache_source_group_k_by_group[g] for g in target_groups},
                                'cache_source_rel_key_by_group': {str(g): cache_source_rel_key_by_group[g] for g in target_groups},
                                'cache_source_shape_key_by_group': {str(g): cache_source_shape_key_by_group[g] for g in target_groups},
                                'shape_key': shape_key,
                                'refreshed_uncond': bool(refresh),
                                'group_aware_reuse': bool(group_aware_reuse),
                                'prefix_active': bool(prefix_active),
                                'reason': reason,
                                'gate_reason': str(gate_decision.reason),
                                **feat,
                            })
                        if len(stats['events']) < 800:
                            stats['events'].append({
                                'event_idx': current_event_idx,
                                'seg_idx': int(seg_idx),
                                'row_idx': int(row_idx),
                                'target_groups': [int(g) for g in target_groups],
                                'anchor_group': int(anchor_group),
                                'full_group_k_pairs': [(int(g), int(k)) for g, k in full_group_k_pairs],
                                'full_k_values': full_k_values,
                                'target_group_k_by_group': {str(g): int(target_group_k_by_group[g]) for g in target_groups},
                                'target_group_rel_key_by_group': {str(g): rel_key_from_indices(target_group_rel_by_group[g]) for g in target_groups},
                                'cache_hit_groups': [int(g) for g in cache_hit_groups],
                                'cache_miss_groups': [int(g) for g in cache_miss_groups],
                                'cache_source_event_by_group': {str(g): cache_source_event_by_group[g] for g in target_groups},
                                'group_aware_reuse': bool(group_aware_reuse),
                                'prefix_active': bool(prefix_active),
                                'cfg_reason': reason,
                                'gate_reason': str(gate_decision.reason),
                                'refreshed_uncond': bool(refresh),
                                'cfg_mode': str(cfg_mode),
                                'gate_mode': str(gate_mode),
                                'taylor_alpha': float(taylor_alpha),
                                'taylor_clip_rho': float(taylor_clip_rho),
                                'reused_delta_scale': float(reused_delta_scale),
                                'reused_delta_scale_schedule': str(reused_delta_scale_schedule or ''),
                                'has_prev_delta': bool(any(v is not None for v in prev_delta_by_group.values())),
                                'triggering_group': None if gate_decision.triggering_group is None else int(gate_decision.triggering_group),
                                'triggering_k': None if gate_decision.triggering_k is None else int(gate_decision.triggering_k),
                            })
                for info in infos:
                    g = int(info['g'])
                    active_global = info['active_global']
                    role = info['role']
                    rep_t = int(info['rep_t'])
                    used_noise = None
                    is_anchor = (role != 'prefix' and g == anchor_group)
                    if role == 'prefix':
                        if full_noise_pred is None:
                            continue
                        used_noise = full_noise_pred[:, [idx - vs for idx in active_global]]
                    elif g in full_groups:
                        if full_noise_pred is None:
                            raise RuntimeError('full group without full prediction')
                        used_noise = full_noise_pred[:, [idx - vs for idx in active_global]]
                        if is_anchor:
                            stats['anchor_full_events'] += 1
                        else:
                            stats['later_full_events'] += 1
                    else:
                        k = int(info['k'])
                        gl = group_logs[g]
                        if len(gl['v']) == 0:
                            raise RuntimeError(f'group {g} skipped before any full history at row {row_idx}')
                        if is_anchor and mode == 'boundary_schedule':
                            gap = boundary_edge_order[max(0, k - 1)] if k > 0 else 1
                        else:
                            gap = interior_edge_order[max(0, k - 1)] if k > 0 else 1
                        jvp_cur = mod.compute_current_jvp(gl, gl['v'], steps=gap)
                        if jvp_cur is None:
                            raise RuntimeError(f'JVP unavailable for group {g} at row {row_idx}')
                        jvp_cur = jvp_cur.squeeze(0)
                        target_device = latents[0].device
                        target_dtype = latents[0].dtype
                        jvp_pred = jvp_cur.to(device=target_device, dtype=target_dtype)
                        s_start = torch.tensor(pre_map[rep_t], device=target_device, dtype=target_dtype)
                        s_end = torch.tensor(post_map[rep_t], device=target_device, dtype=target_dtype)
                        denom_b = s_end - s_start
                        while denom_b.dim() < gl['latents_pre'][-1].dim():
                            denom_b = denom_b.unsqueeze(-1)
                        denom_b = denom_b.to(device=target_device, dtype=target_dtype)
                        prev_v = gl['v'][-1].to(device=target_device, dtype=target_dtype)
                        used_noise = prev_v - jvp_pred * denom_b
                        if is_anchor:
                            stats['anchor_jvp_events'] += 1
                        else:
                            stats['later_jvp_events'] += 1
                    if role != 'prefix':
                        gl = group_logs[g]
                        gl['latents_pre'].append(latents[0][:, active_global].detach().to(torch.float32).cpu())
                        gl['timesteps'].append(torch.tensor(rep_t, dtype=torch.float32))
                        gl['sigmas_pre'].append(torch.tensor(pre_map[rep_t], dtype=torch.float32))
                        gl['sigmas'].append(torch.tensor(post_map[rep_t], dtype=torch.float32))
                        gl['v'].append(used_noise.detach().to(torch.float32).cpu())
                    for j, idx in enumerate(active_global):
                        latents[0][:, idx] = sample_schedulers[idx].step(
                            used_noise[:, j],
                            timestep_i[idx],
                            latents[0][:, idx],
                            return_dict=False,
                            generator=gen,
                        )[0]
                    if role != 'prefix':
                        gl['latents'].append(latents[0][:, active_global].detach().to(torch.float32).cpu())
                        group_step_counter[g] += 1
            output_video = mod.append_decoded_output_video(pipe, latents=latents, output_video=output_video, overlap_history=overlap_history)
            log('SEG_DONE', mode=mode, seg=seg_idx + 1)
            del latents, sample_schedulers, group_logs
            gc.collect(); torch.cuda.empty_cache()
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    log('RUN_DONE', mode=mode, elapsed_sec=f'{elapsed:.3f}', prompt=prompt[:48])
    output_video_np = [(output_video / 2 + 0.5).clamp(0, 1)]
    output_video_np = [video.permute(1, 2, 3, 0) * 255 for video in output_video_np]
    output_video_np = [video.cpu().numpy().astype(np.uint8) for video in output_video_np]
    stats['elapsed_sec'] = float(elapsed)
    stats['clean_audit_pass'] = (
        int(stats.get('coverage_mismatch_reuse', 0)) == 0
        and int(stats.get('kv_bank_branch_mismatch_events', 0)) == 0
        and 'explicit_cfg_branch' in list(stats.get('kv_bank_branch_modes', []))
    )
    return output_video_np[0], elapsed, stats


def eval_firstgroupdeal(args: argparse.Namespace, shared_nodes: Sequence[int], out_dir: Path, lpips_fn, device) -> Dict[str, Any]:
    prompts = mod.read_prompts(args.prompt_file)
    prompt_indices = [int(x) for x in args.prompt_indices.split(',') if x.strip()][:args.max_prompts]
    height, width = mod.get_resolution(args.resolution)
    boundary_nodes = parse_nodes(args.boundary_nodes, default_boundary30_nodes())
    boundary_cfg_nodes = parse_nodes(args.boundary_cfg_nodes, default_boundary_cfg_keep_nodes())
    rows: List[Dict[str, Any]] = []
    stats_by_prompt: List[Dict[str, Any]] = []
    for prompt_index in prompt_indices:
        prompt = prompts[prompt_index]
        dense_dir = Path(args.dense_ref_dir) / f'holdout_prompt_{prompt_index:04d}'
        dense_video = load_video_rgb(dense_dir / 'dense.mp4')
        dense_meta = json.loads((dense_dir / 'dense_meta.json').read_text(encoding='utf-8'))
        dense_elapsed = float(dense_meta['elapsed_sec'])
        pipe = mod.init_copy_exact_pipe(args.model_id, offload=args.offload)
        run_firstgroupdeal_video._fixed_refresh_event_indices = set(parse_int_set(getattr(args, 'fixed_refresh_event_indices', '')))
        run_firstgroupdeal_video._event_log_limit = int(getattr(args, 'event_log_limit', 20000))
        run_firstgroupdeal_video._feature_dim = int(getattr(args, 'feature_dim', 128))
        test_video, elapsed, branch_stats = run_firstgroupdeal_video(
            pipe,
            prompt=prompt,
            shared_nodes=shared_nodes,
            boundary_nodes=boundary_nodes,
            boundary_cfg_nodes=boundary_cfg_nodes,
            mode=args.mode,
            height=height,
            width=width,
            num_frames=args.num_frames,
            base_num_frames=args.base_num_frames,
            overlap_history=args.overlap_history,
            addnoise_condition=args.addnoise_condition,
            ar_step=args.ar_step,
            causal_block_size=args.causal_block_size,
            num_inference_steps=args.num_inference_steps,
            shift=args.shift,
            guidance_scale=args.guidance_scale,
            fps=args.fps,
            seed=args.seed,
            cfg_mode=args.cfg_mode,
            gate_mode=args.gate_mode,
            early_protect_until=args.early_protect_until,
            gap_threshold=args.gap_threshold,
            acc_threshold=args.acc_threshold,
            step_threshold=args.step_threshold,
            taylor_alpha=args.taylor_alpha,
            taylor_clip_rho=args.taylor_clip_rho,
            reused_delta_scale=args.reused_delta_scale,
            reused_delta_scale_schedule=args.reused_delta_scale_schedule,
        )
        prompt_out_dir = out_dir / f'holdout_prompt_{prompt_index:04d}'
        save_video(prompt_out_dir / f'{args.mode}_{args.cfg_mode}_taylor.mp4', test_video, args.fps)
        test_video_rgb = load_video_rgb(prompt_out_dir / f'{args.mode}_{args.cfg_mode}_taylor.mp4')
        metrics = compute_metrics_from_arrays(dense_video, test_video_rgb, lpips_fn, device)
        row = {
            'prompt_index': prompt_index,
            'prompt': prompt,
            'mode': args.mode,
            'cfg_mode': args.cfg_mode,
            'gate_mode': args.gate_mode,
            'early_protect_until': int(args.early_protect_until),
            'gap_threshold': int(args.gap_threshold),
            'acc_threshold': int(args.acc_threshold),
            'step_threshold': int(args.step_threshold),
            'taylor_alpha': float(args.taylor_alpha),
            'taylor_clip_rho': float(args.taylor_clip_rho),
            'reused_delta_scale': float(args.reused_delta_scale),
            'taylor_order': 1,
            'dense_elapsed_sec': dense_elapsed,
            'scheme_elapsed_sec': float(elapsed),
            'cond_calls': int(branch_stats['cond_calls']),
            'uncond_calls': int(branch_stats['uncond_calls']),
            'uncond_reuse_calls': int(branch_stats['uncond_reuse_calls']),
            'anchor_full_events': int(branch_stats['anchor_full_events']),
            'anchor_jvp_events': int(branch_stats['anchor_jvp_events']),
            'later_full_events': int(branch_stats['later_full_events']),
            'later_jvp_events': int(branch_stats['later_jvp_events']),
            **metrics,
        }
        write_json(prompt_out_dir / f'{args.mode}_{args.cfg_mode}_taylor_meta.json', row)
        write_json(prompt_out_dir / f'{args.mode}_{args.cfg_mode}_taylor_stats.json', branch_stats)
        rows.append(row)
        stats_by_prompt.append(branch_stats)
        append_csv_row(out_dir / 'full_combo_rows.csv', list(row.keys()), row)
        del pipe, test_video, test_video_rgb, dense_video
        gc.collect(); torch.cuda.empty_cache()
    summary = {
        'mode': args.mode,
        'cfg_mode': args.cfg_mode,
        'gate_mode': args.gate_mode,
        'early_protect_until': int(args.early_protect_until),
        'gap_threshold': int(args.gap_threshold),
        'acc_threshold': int(args.acc_threshold),
        'step_threshold': int(args.step_threshold),
        'taylor_alpha': float(args.taylor_alpha),
        'taylor_clip_rho': float(args.taylor_clip_rho),
        'reused_delta_scale': float(args.reused_delta_scale),
        'reused_delta_scale_schedule': str(args.reused_delta_scale_schedule or ''),
        'taylor_order': 1,
        'shared_nodes': list(map(int, shared_nodes)),
        'boundary_nodes': boundary_nodes,
        'boundary_cfg_nodes': boundary_cfg_nodes,
        'dense_ref_dir': args.dense_ref_dir,
        'num_prompts': len(rows),
        'mean_dense_elapsed_sec': float(np.mean([r['dense_elapsed_sec'] for r in rows])),
        'mean_scheme_elapsed_sec': float(np.mean([r['scheme_elapsed_sec'] for r in rows])),
        'mean_psnr': float(np.mean([r['psnr_mean'] for r in rows])),
        'mean_ssim': float(np.mean([r['ssim_mean'] for r in rows])),
        'mean_lpips': float(np.mean([r['lpips_mean'] for r in rows])),
        'mean_cond_calls': float(np.mean([r['cond_calls'] for r in rows])),
        'mean_uncond_calls': float(np.mean([r['uncond_calls'] for r in rows])),
        'mean_uncond_reuse_calls': float(np.mean([r['uncond_reuse_calls'] for r in rows])),
        'mean_anchor_full_events': float(np.mean([r['anchor_full_events'] for r in rows])),
        'mean_anchor_jvp_events': float(np.mean([r['anchor_jvp_events'] for r in rows])),
        'rows': rows,
        'stats_by_prompt': stats_by_prompt,
        'branch_stats_by_prompt': stats_by_prompt,
        'finished_at': now_str(),
    }
    write_json(out_dir / 'summary.json', summary)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_id', default='models/SkyReels-V2-DF-1.3B-540P')
    ap.add_argument('--prompt_file', default=str(Path(__file__).resolve().parents[1] / 'data' / 'calibration_prompts.txt'))
    ap.add_argument('--shared_schedule_json', default=str(ME_DIR / 'group_schedule_doing/buget10/jump_extend_try/fix_mp4_eval_budget10_extendjump_final_latent_deltaz/shared_nodes.json'))
    ap.add_argument('--dense_ref_dir', default=str(ME_DIR / '30promptsyanzheng/vanilla'))
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--prompt_indices', default='0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29')
    ap.add_argument('--max_prompts', type=int, default=30)
    ap.add_argument('--mode', choices=['baseline', 'boundary_schedule', 'boundary_cfg_reuse'], default='boundary_schedule')
    ap.add_argument('--boundary_nodes', default='')
    ap.add_argument('--boundary_cfg_nodes', default='')
    ap.add_argument('--resolution', default='540P')
    ap.add_argument('--num_frames', type=int, default=177)
    ap.add_argument('--base_num_frames', type=int, default=97)
    ap.add_argument('--overlap_history', type=int, default=17)
    ap.add_argument('--addnoise_condition', type=int, default=20)
    ap.add_argument('--ar_step', type=int, default=5)
    ap.add_argument('--causal_block_size', type=int, default=5)
    ap.add_argument('--num_inference_steps', type=int, default=50)
    ap.add_argument('--shift', type=float, default=8.0)
    ap.add_argument('--guidance_scale', type=float, default=6.0)
    ap.add_argument('--fps', type=int, default=24)
    ap.add_argument('--seed', type=int, default=1024)
    ap.add_argument('--offload', action='store_true')
    ap.add_argument('--cfg_mode', choices=['baseline', 'delta_reuse', 'collect_full', 'fixed_graph'], default='delta_reuse')
    ap.add_argument('--fixed_refresh_event_indices', default='', help='comma-separated global CFG event indices to refresh for fixed_graph')
    ap.add_argument('--event_log_limit', type=int, default=20000)
    ap.add_argument('--feature_dim', type=int, default=128)
    ap.add_argument('--gate_mode', choices=['early_gap', 'early_acc', 'early_gap_acc', 'early_step', 'early_step_acc'], default='early_acc')
    ap.add_argument('--early_protect_until', type=int, default=3)
    ap.add_argument('--gap_threshold', type=int, default=999)
    ap.add_argument('--acc_threshold', type=int, default=10)
    ap.add_argument('--step_threshold', type=int, default=999)
    ap.add_argument('--taylor_alpha', type=float, default=0.05)
    ap.add_argument('--taylor_clip_rho', type=float, default=0.05)
    ap.add_argument('--reused_delta_scale', type=float, default=1.0)
    ap.add_argument('--reused_delta_scale_schedule', default='')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / 'status.json'
    write_json(out_dir / 'args.json', vars(args))
    write_json(status_path, {'status': 'running', 'started_at': now_str()})
    try:
        shared_nodes = load_shared_nodes(Path(args.shared_schedule_json))
        write_json(out_dir / 'shared_nodes.json', {'nodes': shared_nodes})
        write_json(out_dir / 'boundary_nodes.json', {'nodes': parse_nodes(args.boundary_nodes, default_boundary30_nodes())})
        write_json(out_dir / 'boundary_cfg_nodes.json', {'nodes': parse_nodes(args.boundary_cfg_nodes, default_boundary_cfg_keep_nodes())})
        device = torch.device('cuda')
        lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
        summary = eval_firstgroupdeal(args, shared_nodes, out_dir, lpips_fn, device)
        write_json(status_path, {'status': 'done', 'finished_at': now_str()})
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        (out_dir / 'traceback.txt').write_text(tb, encoding='utf-8')
        write_json(status_path, {'status': 'failed', 'finished_at': now_str(), 'error': str(exc)})
        print(tb, file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
