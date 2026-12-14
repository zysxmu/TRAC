#!/usr/bin/env python3
"""FramePack-local TRAC generation runtime."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import torch
from PIL import Image
from rcs_core import make_rcs_observer_row, rcs_nodes_to_model_steps

CACHE_METHODS = {"trac"}
BASE_METHODS = set()
ALL_METHODS = sorted(BASE_METHODS | CACHE_METHODS)


def _fp_seed_all(seed: int) -> None:
    """Reset every RNG used before/during one video, including VAE posterior sampling."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s % (2**32))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)



def _fp_validate_rcs_observer_contract(*, method: str, cfg: float, enable_atgs: bool, disable_ssc: bool, max_jump: int) -> None:
    if str(method) != 'trac' or float(cfg) <= 1.0 or bool(enable_atgs) or not bool(disable_ssc):
        raise ValueError('final RCS observer requires method=trac, cfg>1 full guided teacher, SSC off, ATGS off')
    if int(max_jump) < 1:
        raise ValueError('observer max jump must be >=1')

def write_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jobs(path: Path) -> List[Dict[str, Any]]:
    if path.suffix == ".jsonl":
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(dict(r))
    return rows


def parse_int_csv(text: str) -> List[int]:
    text = str(text or "").strip()
    if not text:
        return []
    out: List[int] = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return sorted(set(out))


def read_schedule_steps(path_or_csv: str, key_candidates=("steps", "nodes", "refresh_steps", "refresh_nodes")) -> List[int]:
    text = str(path_or_csv or "").strip()
    if not text:
        return []
    p = Path(text)
    if p.exists():
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            return sorted(set(int(x) for x in obj))
        if isinstance(obj, dict):
            for k in key_candidates:
                if k in obj:
                    return sorted(set(int(x) for x in obj[k]))
        raise ValueError(f"cannot parse schedule from {p}")
    return parse_int_csv(text)


def load_models(repo: Path, weight_root: Path):
    sys.path.insert(0, str(repo))
    from diffusers import AutoencoderKLHunyuanVideo
    from transformers import LlamaModel, CLIPTextModel, LlamaTokenizerFast, CLIPTokenizer, SiglipImageProcessor, SiglipVisionModel
    from diffusers_helper.models.hunyuan_video_packed import HunyuanVideoTransformer3DModelPacked
    from diffusers_helper.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller

    hv = str(weight_root / "HunyuanVideo") if (weight_root / "HunyuanVideo").exists() else "hunyuanvideo-community/HunyuanVideo"
    flux = str(weight_root / "flux_redux_bfl") if (weight_root / "flux_redux_bfl").exists() else "lllyasviel/flux_redux_bfl"
    fp = str(weight_root / "FramePack_F1_I2V_HY_20250503") if (weight_root / "FramePack_F1_I2V_HY_20250503").exists() else "lllyasviel/FramePack_F1_I2V_HY_20250503"

    high_vram = get_cuda_free_memory_gb(gpu) > 60
    text_encoder = LlamaModel.from_pretrained(hv, subfolder="text_encoder", torch_dtype=torch.float16).cpu().eval()
    text_encoder_2 = CLIPTextModel.from_pretrained(hv, subfolder="text_encoder_2", torch_dtype=torch.float16).cpu().eval()
    tokenizer = LlamaTokenizerFast.from_pretrained(hv, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(hv, subfolder="tokenizer_2")
    vae = AutoencoderKLHunyuanVideo.from_pretrained(hv, subfolder="vae", torch_dtype=torch.float16).cpu().eval()
    feature_extractor = SiglipImageProcessor.from_pretrained(flux, subfolder="feature_extractor")
    image_encoder = SiglipVisionModel.from_pretrained(flux, subfolder="image_encoder", torch_dtype=torch.float16).cpu().eval()
    transformer = HunyuanVideoTransformer3DModelPacked.from_pretrained(fp, torch_dtype=torch.bfloat16).cpu().eval()
    transformer.high_quality_fp32_output_for_inference = True
    transformer.to(dtype=torch.bfloat16)
    vae.to(dtype=torch.float16)
    image_encoder.to(dtype=torch.float16)
    text_encoder.to(dtype=torch.float16)
    text_encoder_2.to(dtype=torch.float16)
    for m in [vae, text_encoder, text_encoder_2, image_encoder, transformer]:
        m.requires_grad_(False)
    if high_vram:
        text_encoder.cuda(); text_encoder_2.cuda(); image_encoder.cuda(); vae.cuda(); transformer.cuda()
    else:
        vae.enable_slicing(); vae.enable_tiling()
        DynamicSwapInstaller.install_model(transformer, device=gpu)
        DynamicSwapInstaller.install_model(text_encoder, device=gpu)
    return dict(text_encoder=text_encoder, text_encoder_2=text_encoder_2, tokenizer=tokenizer, tokenizer_2=tokenizer_2, vae=vae, feature_extractor=feature_extractor, image_encoder=image_encoder, transformer=transformer, high_vram=high_vram)


_FP_FINAL_NOVEDIO_SHARED_NODES_50 = [0, 1, 2, 3, 10, 15, 20, 26, 34, 42, 50]
_FP_FINAL_NOVEDIO_BOUNDARY_NODES_50 = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 22, 24, 25, 27, 29, 32, 35, 38, 42, 50,
]



def _fp_normalize_rcs_schedule_nodes(nodes: List[int], num_steps: int) -> List[int]:
    xs=sorted(set(int(x) for x in nodes))
    if xs and xs[-1]==int(num_steps):
        return rcs_nodes_to_model_steps(xs,int(num_steps))
    if any(x<0 or x>=int(num_steps) for x in xs):
        raise ValueError(f'legacy RCS model-step schedule must be in [0,{int(num_steps)-1}]: {xs}')
    return xs

def _map_final_nodes50_to_framepack_steps(nodes50: List[int], steps: int) -> List[int]:
    """Map final_novedio 50-step schedule nodes to FramePack's 0..steps-1 indices."""
    steps = max(1, int(steps))
    mapped = sorted({min(steps - 1, max(0, int(round(float(x) * float(steps - 1) / 50.0)))) for x in nodes50})
    if 0 not in mapped:
        mapped.insert(0, 0)
    if steps - 1 not in mapped:
        mapped.append(steps - 1)
    return mapped


def _cache_params(method: str, steps: int) -> Dict[str, Any]:
    # Conservative defaults for first validated port.  They can be swept later.
    if method == "flowcache_fast":
        return dict(mode="flowcache", rel_l1_thresh=0.15, ret_steps=max(2, round(0.12 * steps)), cutoff_tail=1, motion_force_thresh=math.inf, refresh_steps=None)
    if method == "flowcache_slow":
        return dict(mode="flowcache", rel_l1_thresh=0.10, ret_steps=max(3, round(0.16 * steps)), cutoff_tail=1, motion_force_thresh=math.inf, refresh_steps=None)
    if method == "motioncache":
        return dict(mode="motioncache", rel_l1_thresh=0.11, ret_steps=max(3, round(0.16 * steps)), cutoff_tail=1, motion_force_thresh=0.055, refresh_steps=None)
    if method == "trac":
        # final_novedio-style TRAC for FramePack-F1.  Because FramePack has a
        # single active packed window rather than SkyReels' multiple causal
        # groups, we conservatively use the P66 first-group/boundary schedule as
        # the section-local RCS refresh graph.  SSC is applied by the attention
        # processor patch below.  ATGS/GCRS is only meaningful when cfg>1; the
        # official FramePack-F1 default cfg=1 skips the negative branch.
        refresh = _map_final_nodes50_to_framepack_steps(_FP_FINAL_NOVEDIO_BOUNDARY_NODES_50, int(steps))
        return dict(
            mode="trac_final_novedio_rcs_ssc",
            rel_l1_thresh=1.0e9,
            ret_steps=0,
            cutoff_tail=0,
            motion_force_thresh=math.inf,
            refresh_steps=set(refresh),
            trac_source="final_novedio:RCS(P66 boundary mapped)+SSC(LowResSSA); GCRS inactive at FramePack cfg=1",
            trac_source_nodes50=_FP_FINAL_NOVEDIO_BOUNDARY_NODES_50,
            trac_mapped_refresh_steps=refresh,
            lowres_ssa_enable=True,
            lowres_ssa_pool=4,
            lowres_ssa_lambda=0.40,
            lowres_ssa_clip_rho=0.25,
            lowres_ssa_layer_min=22,
            lowres_ssa_layer_max=31,
            lowres_ssa_anchor_groups=1,
            lowres_ssa_start_group=1,
            lowres_ssa_motion_gate_enable=True,
            lowres_ssa_abs_motion_tau_low=0.08,
            lowres_ssa_abs_motion_tau_high=0.20,
            lowres_ssa_abs_motion_floor=0.25,
            lowres_ssa_group_gate_strength=0.50,
            lowres_ssa_abs_motion_gamma=1.0,
            lowres_ssa_filter_mode="smooth",
            lowres_ssa_smooth_kernel=3,
        )
    raise ValueError(method)


def _fp_pool_spatial_tokens(x: torch.Tensor, frames: int, height: int, width: int, pool: int, stats: Optional[Dict[str, Any]] = None):
    if x is None or int(pool) <= 1:
        return x, int(height), int(width)
    bsz, tokens, nheads, hdim = x.shape
    frames = int(frames); height = int(height); width = int(width); pool = int(pool)
    if frames <= 0 or height <= 0 or width <= 0 or int(tokens) != frames * height * width:
        if stats is not None:
            stats["lowres_ssa_shape_mismatch"] = int(stats.get("lowres_ssa_shape_mismatch", 0)) + 1
        return None, 0, 0
    y = x.reshape(bsz, frames, height, width, nheads, hdim)
    y = y.permute(0, 1, 4, 5, 2, 3).contiguous().reshape(bsz * frames * nheads, hdim, height, width)
    y = torch.nn.functional.avg_pool2d(y.float(), kernel_size=pool, stride=pool, ceil_mode=True)
    h2, w2 = int(y.shape[-2]), int(y.shape[-1])
    y = y.to(dtype=x.dtype)
    y = y.reshape(bsz, frames, nheads, hdim, h2, w2).permute(0, 1, 4, 5, 2, 3).contiguous()
    y = y.reshape(bsz, frames * h2 * w2, nheads, hdim)
    return y, h2, w2


def _fp_upsample_spatial_tokens(x_low: torch.Tensor, frames: int, h2: int, w2: int, height: int, width: int, stats: Optional[Dict[str, Any]] = None):
    bsz, tokens, nheads, hdim = x_low.shape
    frames = int(frames); h2 = int(h2); w2 = int(w2); height = int(height); width = int(width)
    if frames <= 0 or tokens != frames * h2 * w2:
        if stats is not None:
            stats["lowres_ssa_shape_mismatch"] = int(stats.get("lowres_ssa_shape_mismatch", 0)) + 1
        return None
    y = x_low.reshape(bsz, frames, h2, w2, nheads, hdim)
    y = y.permute(0, 1, 4, 5, 2, 3).contiguous().reshape(bsz * frames * nheads, hdim, h2, w2)
    y = torch.nn.functional.interpolate(y.float(), size=(height, width), mode="bilinear", align_corners=False)
    y = y.to(dtype=x_low.dtype)
    y = y.reshape(bsz, frames, nheads, hdim, height, width).permute(0, 1, 4, 5, 2, 3).contiguous()
    y = y.reshape(bsz, frames * height * width, nheads, hdim)
    return y


def _fp_smooth_low_tokens(x_low: torch.Tensor, frames: int, h2: int, w2: int, kernel: int, stats: Optional[Dict[str, Any]] = None):
    kernel = int(kernel)
    if kernel <= 1:
        return x_low
    if kernel % 2 == 0:
        kernel += 1
    bsz, tokens, nheads, hdim = x_low.shape
    frames = int(frames); h2 = int(h2); w2 = int(w2)
    if tokens != frames * h2 * w2:
        if stats is not None:
            stats["lowres_ssa_shape_mismatch"] = int(stats.get("lowres_ssa_shape_mismatch", 0)) + 1
        return x_low
    y = x_low.reshape(bsz, frames, h2, w2, nheads, hdim)
    y = y.permute(0, 1, 4, 5, 2, 3).contiguous().reshape(bsz * frames * nheads, hdim, h2, w2)
    y = torch.nn.functional.avg_pool2d(y.float(), kernel_size=kernel, stride=1, padding=kernel // 2)
    if int(y.shape[-2]) != h2 or int(y.shape[-1]) != w2:
        y = torch.nn.functional.interpolate(y, size=(h2, w2), mode="bilinear", align_corners=False)
    y = y.to(dtype=x_low.dtype)
    y = y.reshape(bsz, frames, nheads, hdim, h2, w2).permute(0, 1, 4, 5, 2, 3).contiguous()
    return y.reshape(bsz, tokens, nheads, hdim)


def _fp_clip_residual(residual: torch.Tensor, ref: torch.Tensor, clip_rho: float):
    clip_rho = float(clip_rho)
    if clip_rho <= 0:
        return residual
    bsz = residual.shape[0]
    r_norm = residual.float().reshape(bsz, -1).norm(dim=1).clamp_min(1e-6)
    ref_norm = ref.float().reshape(bsz, -1).norm(dim=1).clamp_min(1e-6)
    scale = torch.clamp((clip_rho * ref_norm) / r_norm, max=1.0).to(device=residual.device, dtype=residual.dtype)
    return residual * scale.reshape(bsz, 1, 1, 1)


def _fp_abs_motion_gate_from_source(x_src_low: torch.Tensor, frames: int, h2: int, w2: int, cfg: Dict[str, Any], stats: Optional[Dict[str, Any]] = None, state_bank: Optional[Dict[Any, torch.Tensor]] = None, state_key: Any = None):
    """final_novedio-aligned abs_frame_delta gate for LowResSSA.

    final_novedio uses the raw/block self-attention input as motion_source and
    maps |x_t-x_prev|/(|x_prev|+eps) through a smoothstep threshold to attenuate
    the anchor residual.  This FramePack port applies the same gate inside each
    packed F1 section.  RCS/ATGS calibration runs pass --trac_disable_ssc, so
    this branch is only used by final TRAC generation, not schedule selection.
    """
    frames = int(frames); h2 = int(h2); w2 = int(w2)
    if x_src_low is None or frames <= 0 or h2 <= 0 or w2 <= 0:
        return None
    bsz, tokens, nheads, hdim = x_src_low.shape
    if tokens != frames * h2 * w2:
        if stats is not None:
            stats["lowres_ssa_shape_mismatch"] = int(stats.get("lowres_ssa_shape_mismatch", 0)) + 1
        return None
    try:
        y = x_src_low.float().reshape(bsz, frames, h2, w2, nheads, hdim)
        motion = torch.zeros((bsz, frames, h2, w2), device=x_src_low.device, dtype=torch.float32)
        eps = 1e-8
        def relative_delta(cur, prev):
            diff = (cur - prev).abs().mean(dim=(-1, -2))
            base = prev.abs().mean(dim=(-1, -2)).clamp_min(eps)
            return diff / base
        prev_last = state_bank.get(state_key) if state_bank is not None and state_key is not None else None
        for fi in range(frames):
            if fi == 0:
                if isinstance(prev_last, torch.Tensor) and tuple(prev_last.shape) == tuple(y[:, fi].shape):
                    motion[:, fi] = relative_delta(y[:, fi], prev_last.to(device=y.device, dtype=y.dtype))
                else:
                    motion[:, fi] = relative_delta(y[:, 1], y[:, 0]) if frames > 1 else 0.0
            else:
                motion[:, fi] = relative_delta(y[:, fi], y[:, fi - 1])
        if state_bank is not None and state_key is not None:
            state_bank[state_key] = y[:, -1].detach()
        tau_low = float(cfg.get("lowres_ssa_abs_motion_tau_low", 0.08))
        tau_high = float(cfg.get("lowres_ssa_abs_motion_tau_high", 0.20))
        if tau_high <= tau_low:
            tau_high = tau_low + 1e-6
        floor = max(0.0, min(1.0, float(cfg.get("lowres_ssa_abs_motion_floor", 0.25))))
        gamma = max(0.05, float(cfg.get("lowres_ssa_abs_motion_gamma", 1.0)))
        z = ((motion - tau_low) / (tau_high - tau_low)).clamp(0.0, 1.0)
        risk = z * z * (3.0 - 2.0 * z)
        if gamma != 1.0:
            risk = risk.pow(gamma)
        gate = (1.0 - risk * (1.0 - floor)).clamp(floor, 1.0)
        if stats is not None:
            stats["lowres_ssa_motion_gate_events"] = int(stats.get("lowres_ssa_motion_gate_events", 0)) + 1
            vals = stats.setdefault("lowres_ssa_motion_mean_values", [])
            if len(vals) < 128:
                vals.append(float(motion.mean().detach().cpu().item()))
        return gate.reshape(bsz, frames * h2 * w2, 1, 1).to(dtype=x_src_low.dtype)
    except Exception:
        if stats is not None:
            stats["lowres_ssa_shape_mismatch"] = int(stats.get("lowres_ssa_shape_mismatch", 0)) + 1
        return None


def _framepack_trac_lowres_ssa_fuse(attn, image_out: torch.Tensor, q_img: torch.Tensor, k_img: torch.Tensor, v_img: torch.Tensor, x_src_img: Optional[torch.Tensor] = None):
    ctx = getattr(attn, "_fp_trac_ssc_ctx", None)
    if not ctx or not bool(ctx.get("enable", False)):
        return image_out
    stats: Dict[str, Any] = ctx.get("stats") or {}
    cfg: Dict[str, Any] = ctx.get("config") or {}
    # v5 keeps v4 bugfix: --trac_disable_ssc sets lowres_ssa_enable=False in config.
    # v3 only checked ctx["enable"], so calibration runs still fused SSC.
    if not bool(cfg.get("lowres_ssa_enable", False)):
        return image_out
    layer_id = int(ctx.get("layer_id", -1))
    if layer_id < int(cfg.get("lowres_ssa_layer_min", 0)) or layer_id > int(cfg.get("lowres_ssa_layer_max", -1)):
        return image_out
    pool = int(cfg.get("lowres_ssa_pool", 4))
    lam = float(cfg.get("lowres_ssa_lambda", 0.40))
    if lam == 0.0:
        return image_out
    active_start = int(ctx.get("active_start", -1)); active_len = int(ctx.get("active_len", -1))
    frames = int(ctx.get("frames", 0)); height = int(ctx.get("height", 0)); width = int(ctx.get("width", 0))
    branch = str(ctx.get("branch", "cond")); section_index = int(ctx.get("section_index", 0)); step_idx = int(ctx.get("step_idx", 0))
    hw = height * width
    if active_start < 0 or frames <= 1 or hw <= 0 or active_len != frames * hw or image_out.shape[1] < active_start + active_len:
        stats["lowres_ssa_shape_mismatch"] = int(stats.get("lowres_ssa_shape_mismatch", 0)) + 1
        return image_out
    anchor_groups = max(1, int(cfg.get("lowres_ssa_anchor_groups", 1)))
    anchor_groups = min(anchor_groups, frames - 1)
    start_group = max(anchor_groups, int(cfg.get("lowres_ssa_start_group", 1)))
    if start_group >= frames:
        stats["lowres_ssa_missing_anchor"] = int(stats.get("lowres_ssa_missing_anchor", 0)) + 1
        return image_out
    anchor_start = active_start
    anchor_end = active_start + anchor_groups * hw
    target_start = active_start + start_group * hw
    target_end = active_start + frames * hw
    target_frames = frames - start_group
    q_target = q_img[:, target_start:target_end]
    local_target = image_out[:, target_start:target_end]
    k_anchor = k_img[:, anchor_start:anchor_end]
    v_anchor = v_img[:, anchor_start:anchor_end]
    x_src_target = None
    if x_src_img is not None:
        try:
            x_src_target = x_src_img[:, target_start:target_end]
            if x_src_target.ndim == 3:
                x_src_target = x_src_target.reshape(local_target.shape)
        except Exception:
            x_src_target = None
    q_low, h2, w2 = _fp_pool_spatial_tokens(q_target, target_frames, height, width, pool, stats)
    local_low, lh2, lw2 = _fp_pool_spatial_tokens(local_target, target_frames, height, width, pool, stats)
    k_low, kh2, kw2 = _fp_pool_spatial_tokens(k_anchor, anchor_groups, height, width, pool, stats)
    v_low, vh2, vw2 = _fp_pool_spatial_tokens(v_anchor, anchor_groups, height, width, pool, stats)
    anchor_bank = getattr(attn, "_fp_trac_persistent_anchor_bank", None)
    if anchor_bank is None:
        anchor_bank = {}; attn._fp_trac_persistent_anchor_bank = anchor_bank
    anchor_key = (branch, step_idx)
    saved_anchor = anchor_bank.get(anchor_key)
    if section_index == 0 or saved_anchor is None:
        if k_low is not None and v_low is not None:
            anchor_bank[anchor_key] = (k_low.detach(), v_low.detach(), int(h2), int(w2), int(anchor_groups))
            stats["lowres_ssa_persistent_anchor_store"] = int(stats.get("lowres_ssa_persistent_anchor_store", 0)) + 1
    else:
        sk, sv, sh, sw, sag = saved_anchor
        if tuple(sk.shape) == tuple(k_low.shape) and tuple(sv.shape) == tuple(v_low.shape) and int(sh)==int(h2) and int(sw)==int(w2):
            k_low = sk.to(device=k_low.device, dtype=k_low.dtype); v_low = sv.to(device=v_low.device, dtype=v_low.dtype)
            stats["lowres_ssa_persistent_anchor_use"] = int(stats.get("lowres_ssa_persistent_anchor_use", 0)) + 1
        else:
            stats["lowres_ssa_persistent_anchor_mismatch"] = int(stats.get("lowres_ssa_persistent_anchor_mismatch", 0)) + 1
    src_low, sh2, sw2 = _fp_pool_spatial_tokens(x_src_target, target_frames, height, width, pool, stats) if x_src_target is not None else (None, 0, 0)
    if q_low is None or local_low is None or k_low is None or v_low is None or (h2, w2) != (lh2, lw2) or (h2, w2) != (kh2, kw2) or (h2, w2) != (vh2, vw2) or (src_low is not None and (h2, w2) != (sh2, sw2)):
        stats["lowres_ssa_shape_mismatch"] = int(stats.get("lowres_ssa_shape_mismatch", 0)) + 1
        return image_out
    try:
        anchor_low = torch.nn.functional.scaled_dot_product_attention(
            q_low.transpose(1, 2), k_low.transpose(1, 2), v_low.transpose(1, 2)
        ).transpose(1, 2).contiguous()
        residual_low = anchor_low - local_low
        residual_low = _fp_smooth_low_tokens(residual_low, target_frames, h2, w2, int(cfg.get("lowres_ssa_smooth_kernel", 3)), stats)
        if bool(cfg.get("lowres_ssa_motion_gate_enable", True)):
            motion_bank = getattr(attn, "_fp_trac_motion_prev_last_bank", None)
            if motion_bank is None:
                motion_bank = {}; attn._fp_trac_motion_prev_last_bank = motion_bank
            gate = _fp_abs_motion_gate_from_source(src_low, target_frames, h2, w2, cfg, stats, state_bank=motion_bank, state_key=(branch, step_idx))
            if gate is not None:
                residual_low = residual_low * gate
        residual_low = _fp_clip_residual(residual_low, local_low, float(cfg.get("lowres_ssa_clip_rho", 0.25)))
        residual = _fp_upsample_spatial_tokens(residual_low, target_frames, h2, w2, height, width, stats)
        if residual is None or tuple(residual.shape) != tuple(local_target.shape):
            stats["lowres_ssa_shape_mismatch"] = int(stats.get("lowres_ssa_shape_mismatch", 0)) + 1
            return image_out
        out = image_out.clone()
        out[:, target_start:target_end] = out[:, target_start:target_end] + float(lam) * residual.to(dtype=out.dtype, device=out.device)
        stats["lowres_ssa_fused_events"] = int(stats.get("lowres_ssa_fused_events", 0)) + 1
        stats["lowres_ssa_anchor_group_events"] = int(stats.get("lowres_ssa_anchor_group_events", 0)) + int(anchor_groups)
        stats["lowres_ssa_anchor_token_events"] = int(stats.get("lowres_ssa_anchor_token_events", 0)) + int(anchor_end - anchor_start)
        return out
    except Exception:
        stats["lowres_ssa_shape_mismatch"] = int(stats.get("lowres_ssa_shape_mismatch", 0)) + 1
        return image_out


def install_framepack_cache_port(transformer):
    if getattr(transformer, "_framepack_cache_port_installed", False):
        return

    import importlib
    model_mod = importlib.import_module(transformer.__class__.__module__)
    get_cu_seqlens = model_mod.get_cu_seqlens
    Transformer2DModelOutput = model_mod.Transformer2DModelOutput
    einops = model_mod.einops
    attn_varlen_func = model_mod.attn_varlen_func
    apply_rotary_emb_transposed = model_mod.apply_rotary_emb_transposed

    class FramePackTracDoubleProcessor:
        def __call__(self, attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb):
            cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv = attention_mask
            raw_image_hidden_states = hidden_states
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)
            query = query.unflatten(2, (attn.heads, -1))
            key = key.unflatten(2, (attn.heads, -1))
            value = value.unflatten(2, (attn.heads, -1))
            query = attn.norm_q(query)
            key = attn.norm_k(key)
            query = apply_rotary_emb_transposed(query, image_rotary_emb)
            key = apply_rotary_emb_transposed(key, image_rotary_emb)
            image_query, image_key, image_value = query, key, value

            encoder_query = attn.add_q_proj(encoder_hidden_states)
            encoder_key = attn.add_k_proj(encoder_hidden_states)
            encoder_value = attn.add_v_proj(encoder_hidden_states)
            encoder_query = encoder_query.unflatten(2, (attn.heads, -1))
            encoder_key = encoder_key.unflatten(2, (attn.heads, -1))
            encoder_value = encoder_value.unflatten(2, (attn.heads, -1))
            encoder_query = attn.norm_added_q(encoder_query)
            encoder_key = attn.norm_added_k(encoder_key)

            query = torch.cat([query, encoder_query], dim=1)
            key = torch.cat([key, encoder_key], dim=1)
            value = torch.cat([value, encoder_value], dim=1)
            attn_out = attn_varlen_func(query, key, value, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv)
            txt_length = encoder_hidden_states.shape[1]
            hidden_states, encoder_hidden_states = attn_out[:, :-txt_length], attn_out[:, -txt_length:]
            hidden_states = _framepack_trac_lowres_ssa_fuse(attn, hidden_states, image_query, image_key, image_value, raw_image_hidden_states)
            hidden_states = hidden_states.flatten(-2)
            encoder_hidden_states = encoder_hidden_states.flatten(-2)
            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
            return hidden_states, encoder_hidden_states

    class FramePackTracSingleProcessor:
        def __call__(self, attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb):
            cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv = attention_mask
            text_seq_length = encoder_hidden_states.shape[1]
            raw_image_hidden_states = hidden_states
            hidden_states_cat = torch.cat([hidden_states, encoder_hidden_states], dim=1)
            query = attn.to_q(hidden_states_cat)
            key = attn.to_k(hidden_states_cat)
            value = attn.to_v(hidden_states_cat)
            query = query.unflatten(2, (attn.heads, -1))
            key = key.unflatten(2, (attn.heads, -1))
            value = value.unflatten(2, (attn.heads, -1))
            query = attn.norm_q(query)
            key = attn.norm_k(key)
            query = torch.cat([apply_rotary_emb_transposed(query[:, :-text_seq_length], image_rotary_emb), query[:, -text_seq_length:]], dim=1)
            key = torch.cat([apply_rotary_emb_transposed(key[:, :-text_seq_length], image_rotary_emb), key[:, -text_seq_length:]], dim=1)
            image_query, image_key, image_value = query[:, :-text_seq_length], key[:, :-text_seq_length], value[:, :-text_seq_length]
            attn_out = attn_varlen_func(query, key, value, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv)
            hidden_states, encoder_hidden_states = attn_out[:, :-text_seq_length], attn_out[:, -text_seq_length:]
            hidden_states = _framepack_trac_lowres_ssa_fuse(attn, hidden_states, image_query, image_key, image_value, raw_image_hidden_states)
            hidden_states = hidden_states.flatten(-2)
            encoder_hidden_states = encoder_hidden_states.flatten(-2)
            return hidden_states, encoder_hidden_states

    def _set_processor(attn, processor):
        if hasattr(attn, "set_processor"):
            attn.set_processor(processor)
        else:
            attn.processor = processor

    for _block in getattr(transformer, "transformer_blocks", []):
        if not isinstance(getattr(_block.attn, "processor", None), FramePackTracDoubleProcessor):
            _set_processor(_block.attn, FramePackTracDoubleProcessor())
    for _block in getattr(transformer, "single_transformer_blocks", []):
        if not isinstance(getattr(_block.attn, "processor", None), FramePackTracSingleProcessor):
            _set_processor(_block.attn, FramePackTracSingleProcessor())

    def initialize_framepack_cache_port(self, *, method: str, num_steps: int):
        p = _cache_params(method, int(num_steps))
        if method == "trac":
            override = getattr(self, "_fp_trac_override_refresh_steps", None)
            if override:
                steps_i = int(num_steps)
                refresh = sorted({min(steps_i - 1, max(0, int(x))) for x in override})
                if 0 not in refresh:
                    refresh.insert(0, 0)
                if steps_i - 1 not in refresh:
                    refresh.append(steps_i - 1)
                p["refresh_steps"] = set(refresh)
                p["trac_source"] = "FramePack-local calibrated RCS schedule"
                p["trac_source_nodes50"] = None
                p["trac_mapped_refresh_steps"] = refresh
            if bool(getattr(self, "_fp_trac_disable_ssc", False)):
                p["lowres_ssa_enable"] = False
                p["trac_source"] = str(p.get("trac_source", "")) + "; SSC disabled for RCS/ATGS calibration"
        self.enable_teacache = False
        self._fp_cache_method = method
        self._fp_cache_mode = p["mode"]
        self._fp_cache_num_steps = int(num_steps)
        self._fp_cache_cnt = 0
        self._fp_cache_rel_l1_thresh = float(p["rel_l1_thresh"])
        self._fp_cache_ret_steps = int(p["ret_steps"])
        self._fp_cache_cutoff_tail = int(p["cutoff_tail"])
        self._fp_cache_motion_force_thresh = float(p["motion_force_thresh"])
        self._fp_cache_refresh_steps = set(int(x) for x in (p.get("refresh_steps") or set()))
        self._fp_cache_accumulated_rel_l1_distance = 0.0
        self._fp_cache_previous_modulated_input = None
        self._fp_cache_previous_active_modulated_input = None
        self._fp_cache_previous_residual = None
        # Keep FramePack's calibrated Hunyuan residual-cache polynomial; this is
        # safer for F1 than reusing SkyReels-specific coefficients.
        self._fp_cache_rescale_func = np.poly1d([7.33226126e+02, -4.01131952e+02, 6.75869174e+01, -3.14987800e+00, 9.61237896e-02])
        self._fp_cache_stats = {
            "method": method,
            "mode": p["mode"],
            "num_steps": int(num_steps),
            "rel_l1_thresh": float(p["rel_l1_thresh"]),
            "ret_steps": int(p["ret_steps"]),
            "cutoff_tail": int(p["cutoff_tail"]),
            "motion_force_thresh": None if math.isinf(float(p["motion_force_thresh"])) else float(p["motion_force_thresh"]),
            "refresh_steps": sorted(int(x) for x in (p.get("refresh_steps") or set())),
            "trac_source": p.get("trac_source"),
            "trac_source_nodes50": p.get("trac_source_nodes50"),
            "trac_mapped_refresh_steps": p.get("trac_mapped_refresh_steps"),
            "lowres_ssa_enable": bool(p.get("lowres_ssa_enable", False)),
            "lowres_ssa_layer_min": p.get("lowres_ssa_layer_min"),
            "lowres_ssa_layer_max": p.get("lowres_ssa_layer_max"),
            "lowres_ssa_fused_events": 0,
            "lowres_ssa_shape_mismatch": 0,
            "lowres_ssa_missing_anchor": 0,
            "lowres_ssa_anchor_group_events": 0,
            "lowres_ssa_anchor_token_events": 0,
            "lowres_ssa_motion_gate_events": 0,
            "lowres_ssa_persistent_anchor_store": 0,
            "lowres_ssa_persistent_anchor_use": 0,
            "lowres_ssa_persistent_anchor_mismatch": 0,
            "lowres_ssa_motion_mean_values": [],
            "full_calls": 0,
            "reuse_calls": 0,
            "shape_mismatch_full": 0,
            "motion_forced_full": 0,
            "fixed_schedule_full": 0,
            "threshold_full": 0,
            "protected_full": 0,
            "rel_l1_values": [],
            "accum_values": [],
            "motion_values": [],
            "decisions": [],
        }
        self._fp_trac_lowres_ssa_config = {k: v for k, v in p.items() if str(k).startswith("lowres_ssa_")}
        self._fp_trac_lowres_ssa_config.setdefault("lowres_ssa_enable", bool(p.get("lowres_ssa_enable", False)))

    def patched_forward(self,
            hidden_states, timestep, encoder_hidden_states, encoder_attention_mask, pooled_projections, guidance,
            latent_indices=None,
            clean_latents=None, clean_latent_indices=None,
            clean_latents_2x=None, clean_latent_2x_indices=None,
            clean_latents_4x=None, clean_latent_4x_indices=None,
            image_embeddings=None,
            attention_kwargs=None, return_dict=True):

        if attention_kwargs is None:
            attention_kwargs = {}

        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p, p_t = self.config["patch_size"], self.config["patch_size_t"]
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p
        post_patch_width = width // p
        original_context_length = post_patch_num_frames * post_patch_height * post_patch_width

        hidden_states, rope_freqs = self.process_input_hidden_states(
            hidden_states, latent_indices, clean_latents, clean_latent_indices,
            clean_latents_2x, clean_latent_2x_indices, clean_latents_4x, clean_latent_4x_indices,
        )

        temb = self.gradient_checkpointing_method(self.time_text_embed, timestep, guidance, pooled_projections)
        encoder_hidden_states = self.gradient_checkpointing_method(self.context_embedder, encoder_hidden_states, timestep, encoder_attention_mask)

        if self.image_projection is not None:
            assert image_embeddings is not None, "You must use image embeddings!"
            extra_encoder_hidden_states = self.gradient_checkpointing_method(self.image_projection, image_embeddings)
            extra_attention_mask = torch.ones((batch_size, extra_encoder_hidden_states.shape[1]), dtype=encoder_attention_mask.dtype, device=encoder_attention_mask.device)
            encoder_hidden_states = torch.cat([extra_encoder_hidden_states, encoder_hidden_states], dim=1)
            encoder_attention_mask = torch.cat([extra_attention_mask, encoder_attention_mask], dim=1)

        if batch_size == 1:
            text_len = encoder_attention_mask.sum().item()
            encoder_hidden_states = encoder_hidden_states[:, :text_len]
            attention_mask = None, None, None, None
        else:
            img_seq_len = hidden_states.shape[1]
            txt_seq_len = encoder_hidden_states.shape[1]
            cu_seqlens_q = get_cu_seqlens(encoder_attention_mask, img_seq_len)
            cu_seqlens_kv = cu_seqlens_q
            max_seqlen_q = img_seq_len + txt_seq_len
            max_seqlen_kv = max_seqlen_q
            attention_mask = cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv

        cache_method = getattr(self, "_fp_cache_method", None)
        if cache_method != "trac":
            # v5 keeps v4 bugfix: attention processors remain installed after TRAC.
            # Clear stale SSC contexts for vanilla/TeaCache/FlowCache/MotionCache
            # and for the exact negative branch used by ATGS/GCRS.
            for _blk in list(getattr(self, "transformer_blocks", [])) + list(getattr(self, "single_transformer_blocks", [])):
                if hasattr(_blk, "attn") and hasattr(_blk.attn, "_fp_trac_ssc_ctx"):
                    _blk.attn._fp_trac_ssc_ctx = {"enable": False}
        if cache_method in CACHE_METHODS:
            stats = getattr(self, "_fp_cache_stats", None)
            if stats is None:
                raise RuntimeError("FramePack cache port used before initialization")
            step_idx = int(getattr(self, "_fp_cache_cnt", 0)) % int(getattr(self, "_fp_cache_num_steps", 1))
            num_steps = int(getattr(self, "_fp_cache_num_steps", 1))
            modulated_inp = self.transformer_blocks[0].norm1(hidden_states, emb=temb)[0]
            active_modulated_inp = modulated_inp[:, -original_context_length:, :]
            prev = getattr(self, "_fp_cache_previous_modulated_input", None)
            prev_active = getattr(self, "_fp_cache_previous_active_modulated_input", None)
            prev_res = getattr(self, "_fp_cache_previous_residual", None)

            should_calc = False
            reason = ""
            curr_rel_l1: Optional[float] = None
            motion_rel_l1: Optional[float] = None

            if prev is None or prev_res is None:
                should_calc, reason = True, "first_or_empty"
            elif tuple(prev.shape) != tuple(modulated_inp.shape) or tuple(prev_res.shape) != tuple(hidden_states.shape):
                should_calc, reason = True, "shape_mismatch"
                stats["shape_mismatch_full"] += 1
            elif step_idx < int(getattr(self, "_fp_cache_ret_steps", 0)) or step_idx >= num_steps - int(getattr(self, "_fp_cache_cutoff_tail", 1)):
                should_calc, reason = True, "protected_step"
                stats["protected_full"] += 1
            elif cache_method == "trac" and step_idx in getattr(self, "_fp_cache_refresh_steps", set()):
                should_calc, reason = True, "fixed_schedule"
                stats["fixed_schedule_full"] += 1
            else:
                denom = prev.abs().mean().clamp_min(1e-6)
                curr_rel_l1 = float(((modulated_inp - prev).abs().mean() / denom).detach().float().cpu().item())
                stats["rel_l1_values"].append(curr_rel_l1)
                if prev_active is not None and tuple(prev_active.shape) == tuple(active_modulated_inp.shape):
                    denom_a = prev_active.abs().mean().clamp_min(1e-6)
                    motion_rel_l1 = float(((active_modulated_inp - prev_active).abs().mean() / denom_a).detach().float().cpu().item())
                    stats["motion_values"].append(motion_rel_l1)
                else:
                    motion_rel_l1 = curr_rel_l1
                if motion_rel_l1 is not None and motion_rel_l1 >= float(getattr(self, "_fp_cache_motion_force_thresh", math.inf)):
                    should_calc, reason = True, "motion_forced"
                    stats["motion_forced_full"] += 1
                    self._fp_cache_accumulated_rel_l1_distance = 0.0
                else:
                    incr = float(getattr(self, "_fp_cache_rescale_func")(curr_rel_l1))
                    # Negative polynomial values are possible far outside calibration; clamp defensively.
                    if not math.isfinite(incr):
                        incr = float("inf")
                    incr = max(0.0, incr)
                    self._fp_cache_accumulated_rel_l1_distance = float(getattr(self, "_fp_cache_accumulated_rel_l1_distance", 0.0)) + incr
                    stats["accum_values"].append(float(self._fp_cache_accumulated_rel_l1_distance))
                    if self._fp_cache_accumulated_rel_l1_distance >= float(getattr(self, "_fp_cache_rel_l1_thresh", 0.1)):
                        should_calc, reason = True, "threshold"
                        stats["threshold_full"] += 1
                        self._fp_cache_accumulated_rel_l1_distance = 0.0
                    else:
                        should_calc, reason = False, "reuse"

            self._fp_cache_previous_modulated_input = modulated_inp.detach()
            self._fp_cache_previous_active_modulated_input = active_modulated_inp.detach()
            self._fp_cache_cnt = step_idx + 1

            if should_calc:
                ori_hidden_states = hidden_states.clone()

                def _ctx_for_layer(layer_id: int) -> Dict[str, Any]:
                    return {
                        "enable": cache_method == "trac" and str(getattr(self, "_fp_cache_current_branch", "cond")) == "cond" and bool(getattr(self, "_fp_trac_lowres_ssa_config", {}).get("lowres_ssa_enable", False)),
                        "layer_id": int(layer_id),
                        "step_idx": int(step_idx),
                        "branch": str(getattr(self, "_fp_cache_current_branch", "cond")),
                        "section_index": int(getattr(self, "_fp_trac_section_index", 0)),
                        "active_start": int(hidden_states.shape[1] - original_context_length),
                        "active_len": int(original_context_length),
                        "frames": int(post_patch_num_frames),
                        "height": int(post_patch_height),
                        "width": int(post_patch_width),
                        "stats": stats,
                        "config": getattr(self, "_fp_trac_lowres_ssa_config", {}),
                    }

                for block_id, block in enumerate(self.transformer_blocks):
                    if hasattr(block, "attn"):
                        block.attn._fp_trac_ssc_ctx = _ctx_for_layer(block_id)
                    hidden_states, encoder_hidden_states = self.gradient_checkpointing_method(
                        block, hidden_states, encoder_hidden_states, temb, attention_mask, rope_freqs
                    )
                base_layer = len(self.transformer_blocks)
                for block_id, block in enumerate(self.single_transformer_blocks):
                    if hasattr(block, "attn"):
                        block.attn._fp_trac_ssc_ctx = _ctx_for_layer(base_layer + block_id)
                    hidden_states, encoder_hidden_states = self.gradient_checkpointing_method(
                        block, hidden_states, encoder_hidden_states, temb, attention_mask, rope_freqs
                    )
                self._fp_cache_previous_residual = (hidden_states - ori_hidden_states).detach()
                stats["full_calls"] += 1
            else:
                hidden_states = hidden_states + prev_res.to(hidden_states)
                stats["reuse_calls"] += 1

            if len(stats["decisions"]) < 128:
                stats["decisions"].append({
                    "step_idx": step_idx,
                    "calc": bool(should_calc),
                    "reason": reason,
                    "rel_l1": curr_rel_l1,
                    "motion_rel_l1": motion_rel_l1,
                    "accum": float(getattr(self, "_fp_cache_accumulated_rel_l1_distance", 0.0)),
                })
        elif self.enable_teacache:
            # Original FramePack TeaCache path, copied so a previously patched model
            # still behaves identically for vanilla/TeaCache methods if needed.
            modulated_inp = self.transformer_blocks[0].norm1(hidden_states, emb=temb)[0]
            if self.cnt == 0 or self.cnt == self.num_steps - 1:
                should_calc = True
                self.accumulated_rel_l1_distance = 0
            else:
                curr_rel_l1 = ((modulated_inp - self.previous_modulated_input).abs().mean() / self.previous_modulated_input.abs().mean()).cpu().item()
                self.accumulated_rel_l1_distance += self.teacache_rescale_func(curr_rel_l1)
                should_calc = self.accumulated_rel_l1_distance >= self.rel_l1_thresh
                if should_calc:
                    self.accumulated_rel_l1_distance = 0
            self.previous_modulated_input = modulated_inp
            self.cnt += 1
            if self.cnt == self.num_steps:
                self.cnt = 0
            if not should_calc:
                hidden_states = hidden_states + self.previous_residual
            else:
                ori_hidden_states = hidden_states.clone()
                for block in self.transformer_blocks:
                    hidden_states, encoder_hidden_states = self.gradient_checkpointing_method(
                        block, hidden_states, encoder_hidden_states, temb, attention_mask, rope_freqs
                    )
                for block in self.single_transformer_blocks:
                    hidden_states, encoder_hidden_states = self.gradient_checkpointing_method(
                        block, hidden_states, encoder_hidden_states, temb, attention_mask, rope_freqs
                    )
                self.previous_residual = hidden_states - ori_hidden_states
        else:
            for block in self.transformer_blocks:
                hidden_states, encoder_hidden_states = self.gradient_checkpointing_method(
                    block, hidden_states, encoder_hidden_states, temb, attention_mask, rope_freqs
                )
            for block in self.single_transformer_blocks:
                hidden_states, encoder_hidden_states = self.gradient_checkpointing_method(
                    block, hidden_states, encoder_hidden_states, temb, attention_mask, rope_freqs
                )

        hidden_states = self.gradient_checkpointing_method(self.norm_out, hidden_states, temb)
        hidden_states = hidden_states[:, -original_context_length:, :]

        if self.high_quality_fp32_output_for_inference:
            hidden_states = hidden_states.to(dtype=torch.float32)
            if self.proj_out.weight.dtype != torch.float32:
                self.proj_out.to(dtype=torch.float32)

        hidden_states = self.gradient_checkpointing_method(self.proj_out, hidden_states)
        hidden_states = einops.rearrange(
            hidden_states,
            "b (t h w) (c pt ph pw) -> b c (t pt) (h ph) (w pw)",
            t=post_patch_num_frames, h=post_patch_height, w=post_patch_width,
            pt=p_t, ph=p, pw=p,
        )

        if return_dict:
            return Transformer2DModelOutput(sample=hidden_states)
        return hidden_states,

    transformer.initialize_framepack_cache_port = types.MethodType(initialize_framepack_cache_port, transformer)
    transformer.forward = types.MethodType(patched_forward, transformer)
    transformer._framepack_cache_port_installed = True


def _compact_stats(stats: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in stats.items():
        if k in {"rel_l1_values", "accum_values", "motion_values", "lowres_ssa_motion_mean_values"}:
            vals = [float(x) for x in v]
            if vals:
                out[k + "_n"] = len(vals)
                out[k + "_mean"] = float(np.mean(vals))
                out[k + "_min"] = float(np.min(vals))
                out[k + "_max"] = float(np.max(vals))
            else:
                out[k + "_n"] = 0
        elif k == "decisions":
            out[k] = v[:64]
        else:
            out[k] = v
    return out


def _accumulate_stats(total: Dict[str, Any], part: Optional[Dict[str, Any]]) -> None:
    if not part:
        return
    for k in [
        "full_calls", "reuse_calls", "shape_mismatch_full", "motion_forced_full", "fixed_schedule_full", "threshold_full", "protected_full",
        "lowres_ssa_fused_events", "lowres_ssa_shape_mismatch", "lowres_ssa_missing_anchor", "lowres_ssa_anchor_group_events",
        "lowres_ssa_anchor_token_events", "lowres_ssa_motion_gate_events", "lowres_ssa_persistent_anchor_store", "lowres_ssa_persistent_anchor_use", "lowres_ssa_persistent_anchor_mismatch",
    ]:
        total[k] = int(total.get(k, 0)) + int(part.get(k, 0))
    total.setdefault("section_stats", []).append(_compact_stats(part))



def _fp_flux_time_shift(t, mu=1.15, sigma=1.0):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def _fp_calculate_flux_mu(context_length, x1=256, y1=0.5, x2=4096, y2=1.15, exp_max=7.0):
    k = (y2 - y1) / (x2 - x1)
    b = y1 - k * x1
    mu = k * context_length + b
    mu = min(mu, math.log(exp_max))
    return mu


def _fp_get_flux_sigmas_for_x(x: torch.Tensor, num_steps: int, device) -> torch.Tensor:
    # Mirrors diffusers_helper.pipelines.k_diffusion_hunyuan.sample_hunyuan when shift=None.
    _, _, T, H, W = x.shape
    seq_length = T * H * W // 4
    mu = _fp_calculate_flux_mu(seq_length, exp_max=7.0)
    sigmas = torch.linspace(1, 0, steps=int(num_steps) + 1, device=device)
    return _fp_flux_time_shift(sigmas, mu=mu)


def _fp_build_edge_order_from_full_steps(num_steps: int, full_steps: List[int]) -> List[int]:
    # Match final_novedio build_edge_order_from_nodes exactly: model-call nodes are
    # 0..num_steps-1 and num_steps is a graph-only terminal.  Never force the last
    # model step into the path, otherwise an intended edge such as 17->25 becomes
    # 17->24 and the calibrated JVP span is changed at runtime.
    nodes = sorted({int(x) for x in full_steps if 0 <= int(x) < int(num_steps)})
    if 0 not in nodes:
        nodes.insert(0, 0)
    terminal_nodes = nodes + [int(num_steps)]
    edge_order = [1] * int(num_steps)
    for i in range(len(terminal_nodes) - 1):
        src_i = int(terminal_nodes[i])
        dst_i = int(terminal_nodes[i + 1])
        span = max(1, dst_i - src_i)
        for pos in range(max(0, src_i), min(int(num_steps), dst_i)):
            edge_order[pos] = span
    return edge_order


def _fp_shape_key_from_tensor(x: torch.Tensor) -> str:
    return "x".join(str(int(v)) for v in tuple(x.shape))


def _fp_tensor_feature_stats(x: torch.Tensor, dim: int = 128) -> Dict[str, Any]:
    """Compact deterministic CFG-delta feature record for FramePack ATGS/GCRS DP.

    Mirrors final_novedio tensor_feature_stats: store scalar magnitude stats plus
    a fixed linspace sample of the normalized flattened delta.  The records are
    used only for offline schedule search; they do not change generation output.
    """
    y = x.detach().float().reshape(-1)
    n = int(y.numel())
    if n <= 0:
        feat: List[float] = []
    else:
        d = max(1, min(int(dim), n))
        if d >= n:
            sample = y
        else:
            idx = torch.linspace(0, n - 1, steps=d, device=y.device).round().long()
            sample = y.index_select(0, idx)
        rms = torch.sqrt(torch.mean(sample * sample) + 1e-12)
        feat = [float(v) for v in (sample / rms).detach().cpu().tolist()]
    return {
        "mean": float(y.mean().detach().cpu()) if n else 0.0,
        "std": float(y.std(unbiased=False).detach().cpu()) if n else 0.0,
        "l2": float(torch.linalg.vector_norm(y).detach().cpu()) if n else 0.0,
        "abs_mean": float(y.abs().mean().detach().cpu()) if n else 0.0,
        "feature_dim": int(len(feat)),
        "feature": feat,
        "shape_key": _fp_shape_key_from_tensor(x),
    }



def _fp_lowpass_nd_delta_finalnovedio_exact(x: torch.Tensor, sigma: float = 0.125) -> torch.Tensor:
    """Exact FramePack port of final_novedio lowpass_nd_delta."""
    if x is None:
        return x
    xf = x.float()
    if xf.ndim <= 1:
        return xf
    if xf.ndim >= 5:
        dims = (1, 3, 4)
    elif xf.ndim == 4:
        dims = (1, 2)
    else:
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
    return torch.fft.ifftn(spec * filt, dim=dims).real


def _fp_predict_delta_freq_anchor_strong_finalnovedio_exact(
    last_delta: torch.Tensor,
    prev_delta: Optional[torch.Tensor],
    *,
    anchor_delta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact final_novedio freq_anchor_strong constants: lambda=.55, sigma=.125, cap=.12."""
    if last_delta is None:
        return last_delta
    ref_delta = anchor_delta if anchor_delta is not None else prev_delta
    if ref_delta is None:
        return last_delta
    last = last_delta
    prev = ref_delta.to(device=last.device, dtype=last.dtype)
    diff = prev - last
    upd = _fp_lowpass_nd_delta_finalnovedio_exact(diff, sigma=0.125).to(device=last.device, dtype=last.dtype)
    base_norm = torch.linalg.vector_norm(last.float().reshape(-1)).clamp_min(1e-8)
    upd = upd * 0.55
    upd_norm = torch.linalg.vector_norm(upd.float().reshape(-1))
    max_norm = 0.12 * base_norm
    if bool(upd_norm > max_norm):
        upd = upd * (max_norm / upd_norm.clamp_min(1e-8)).to(dtype=upd.dtype, device=upd.device)
    return last + upd


def _fp_update_gcrs_refresh_state_finalnovedio_exact(state: Dict[str, Any], new_delta: torch.Tensor, stats: Optional[Dict[str, Any]] = None) -> torch.Tensor:
    """Mirror final_novedio per-segment last/prev/EMA-anchor update for one FramePack CFG-delta tensor."""
    delta = new_delta.detach()
    old_last = state.get('delta_cache')
    state['prev_delta_cache'] = old_last.detach() if isinstance(old_last, torch.Tensor) else None
    old_anchor = state.get('anchor_delta_cache')
    if (not isinstance(old_anchor, torch.Tensor)) or tuple(old_anchor.shape) != tuple(delta.shape):
        state['anchor_delta_cache'] = delta.detach()
    else:
        anc = old_anchor.to(device=delta.device, dtype=delta.dtype)
        state['anchor_delta_cache'] = (0.90 * anc + 0.10 * delta).detach()
    state['delta_cache'] = delta
    if stats is not None:
        stats['atgs_gcrs_anchor_refresh_updates'] = int(stats.get('atgs_gcrs_anchor_refresh_updates', 0)) + 1
    return delta


def _fp_predict_gcrs_reuse_finalnovedio_exact(state: Dict[str, Any], stats: Optional[Dict[str, Any]] = None) -> torch.Tensor:
    """Predict a reused CFG delta with final_novedio freq_anchor_strong instead of raw last-delta reuse."""
    last_delta = state.get('delta_cache')
    if not isinstance(last_delta, torch.Tensor):
        raise RuntimeError('GCRS reuse requested without a valid last CFG delta')
    predicted = _fp_predict_delta_freq_anchor_strong_finalnovedio_exact(
        last_delta=last_delta,
        prev_delta=state.get('prev_delta_cache'),
        anchor_delta=state.get('anchor_delta_cache'),
    )
    if stats is not None:
        stats['atgs_gcrs_freq_anchor_reuse_corrections'] = int(stats.get('atgs_gcrs_freq_anchor_reuse_corrections', 0)) + 1
        base = torch.linalg.vector_norm(last_delta.float().reshape(-1)).clamp_min(1e-8)
        corr = torch.linalg.vector_norm((predicted.float() - last_delta.float()).reshape(-1)) / base
        vals = stats.setdefault('atgs_gcrs_correction_ratio_values', [])
        if len(vals) < 512:
            vals.append(float(corr.detach().cpu()))
    return predicted

def _fp_compute_current_jvp_from_log(log: List[Dict[str, Any]], steps: int = 2, dtype=torch.float32) -> Optional[torch.Tensor]:
    # Same algebra as final_novedio official_style_meancache.compute_current_jvp,
    # but expressed over a flat FramePack k_model call sequence.
    complete = [r for r in log if r.get('x_post') is not None and r.get('sigma_post') is not None]
    L = len(complete)
    if L == 0:
        return None
    actual_steps = min(int(max(1, steps)), L)
    i1 = L - 1
    i0 = L - actual_steps
    r0 = complete[i0]
    r1 = complete[i1]
    x_start = r0['x_pre'].to(dtype)
    x_end = r1['x_post'].to(dtype).to(x_start.device)
    s_start = torch.as_tensor(r0['sigma_pre'], dtype=dtype, device=x_start.device)
    s_end = torch.as_tensor(r1['sigma_post'], dtype=dtype, device=x_start.device)
    raw_denom = s_end - s_start
    if abs(float(raw_denom.detach().cpu())) < 1e-12:
        return None
    denom = raw_denom
    while denom.dim() < x_start.ndim:
        denom = denom.unsqueeze(-1)
    avg_u = (x_end - x_start) / denom
    inst_u = r0['v'].to(dtype).to(x_start.device)
    jvp = (inst_u - avg_u) / denom
    return jvp



def _fp_collect_rcs_observer_rows_from_log(log: List[Dict[str, Any]], true_v: torch.Tensor, *, sigma_pre: float, sigma_post: float, current_node: int, section_index: int, max_jump: int) -> List[Dict[str, Any]]:
    complete = [r for r in log if r.get('x_post') is not None and r.get('sigma_post') is not None]
    if not complete or int(max_jump) <= 0:
        return []
    official_log = {
        'v': [r['v'] for r in complete],
        'latents_pre': [r['x_pre'] for r in complete],
        'latents': [r['x_post'] for r in complete],
        'sigmas_pre': [torch.tensor([float(r['sigma_pre'])], dtype=torch.float32) for r in complete],
        'sigmas': [torch.tensor([float(r['sigma_post'])], dtype=torch.float32) for r in complete],
        'timesteps': [torch.tensor([int(r.get('step_idx', i))], dtype=torch.float32) for i, r in enumerate(complete)],
    }
    rows=[]
    for jump in range(1, min(int(max_jump), len(complete), int(current_node)) + 1):
        row=make_rcs_observer_row(official_log, true_v.detach().float().cpu(), jump, float(sigma_pre), float(sigma_post), prompt_index=-1, section_index=int(section_index), current_node=int(current_node))
        row['group_role']='seg1_new' if int(section_index)==0 else 'later_new'
        row['row_idx']=int(current_node)
        rows.append(row)
    return rows


def _fp_predict_velocity_solveraware(
    log: List[Dict[str, Any]],
    *,
    sigma_current: float,
    mode: str = "state_jvp",
    alpha: float = 1.0,
    clip_rho: float = 0.0,
    edge_steps: int = 1,
) -> Optional[torch.Tensor]:
    """Predict the current flow output for FramePack's predictor-corrector UniPC.

    ``state_jvp`` preserves the direct final_novedio port.  ``hold`` and
    ``velocity_secant`` operate on model-output history, because FramePack's
    model is evaluated at an internal UniPC predictor state rather than the
    corrected state used by SkyReels' external scheduler loop.
    """
    if not log:
        return None
    mode = str(mode).lower()
    if mode == "state_jvp":
        jvp = _fp_compute_current_jvp_from_log(log, steps=int(edge_steps))
        if jvp is None:
            return None
        last = log[-1]["v"].float()
        # Preserve the legacy caller contract; state_jvp is finalized by caller
        # with its next-sigma denominator.
        return jvp.to(last)
    full = [r for r in log if str(r.get("reason", "")) != "rcs_jvp_skip"]
    if not full:
        return None
    last = full[-1]
    v1 = last["v"].float()
    if mode == "hold" or len(full) < 2:
        return v1
    if mode != "velocity_secant":
        raise ValueError(f"unknown trac_jvp_mode={mode}")
    prev = full[-2]
    v0 = prev["v"].float().to(v1)
    s0 = float(prev["sigma_pre"]); s1 = float(last["sigma_pre"]); sc = float(sigma_current)
    ds = s1 - s0
    if abs(ds) < 1e-12:
        return v1
    correction = (v1 - v0) * (float(alpha) * (sc - s1) / ds)
    rho = float(clip_rho)
    if rho > 0.0:
        base = torch.linalg.vector_norm(v1.reshape(-1)).clamp_min(1e-8)
        cn = torch.linalg.vector_norm(correction.reshape(-1)).clamp_min(1e-12)
        correction = correction * torch.clamp((rho * base) / cn, max=1.0)
    return v1 + correction


_FP_BRANCH_CACHE_ATTRS = (
    "_fp_cache_cnt", "_fp_cache_accumulated_rel_l1_distance",
    "_fp_cache_previous_modulated_input", "_fp_cache_previous_active_modulated_input",
    "_fp_cache_previous_residual",
)

def _fp_load_branch_cache_state(transformer, branch: str) -> None:
    bank = getattr(transformer, "_fp_cache_branch_states", None)
    if bank is None:
        bank = {}; transformer._fp_cache_branch_states = bank
    state = bank.setdefault(str(branch), {
        "_fp_cache_cnt": 0,
        "_fp_cache_accumulated_rel_l1_distance": 0.0,
        "_fp_cache_previous_modulated_input": None,
        "_fp_cache_previous_active_modulated_input": None,
        "_fp_cache_previous_residual": None,
    })
    for k in _FP_BRANCH_CACHE_ATTRS:
        setattr(transformer, k, state[k])

def _fp_save_branch_cache_state(transformer, branch: str) -> None:
    bank = getattr(transformer, "_fp_cache_branch_states", None)
    if bank is None:
        bank = {}; transformer._fp_cache_branch_states = bank
    bank[str(branch)] = {k: getattr(transformer, k, None) for k in _FP_BRANCH_CACHE_ATTRS}

def _fp_inner_atgs_refresh_decision(enable_atgs: bool, state: Dict[str, Any], event_idx: int, refresh_events: Set[int]) -> bool:
    return (not bool(enable_atgs)) or (state.get('delta_cache') is None) or (int(event_idx) in set(int(x) for x in refresh_events))


def _fp_trac_inner_branch_rcs_wrapper(
    transformer, *, rcs_refresh_steps: List[int], stats: Dict[str, Any], num_steps: int, global_state: Optional[Dict[str, Any]] = None, enable_atgs: bool = False, atgs_refresh_events: Optional[Set[int]] = None, t_scale: float = 1000.0
):
    """Keep all UniPC model calls, but skip expensive transformer blocks on RCS reuse steps.

    Cond and uncond maintain independent residual-cache states.  This preserves the
    predictor-corrector solver contract that outer model-output skipping violated.
    """
    from diffusers_helper.k_diffusion.wrapper import append_dims, rescale_noise_cfg
    rcs_set=set(int(x) for x in rcs_refresh_steps); atgs_refresh_events=set(int(x) for x in (atgs_refresh_events or set())); call_idx=0
    state = global_state if global_state is not None else {}
    state.setdefault('event_idx', 0)
    stats.update({'outer_rcs_full_calls':0,'outer_rcs_jvp_skip_calls':0,'atgs_cond_calls':0,'atgs_uncond_refresh_calls':0,'atgs_uncond_reuse_calls':0,'atgs_rcs_full_nodes':0,'atgs_rcs_reuse_steps':0,'outer_atgs_events':0,'cfg_event_records':stats.get('cfg_event_records',[]),'outer_rcs_backend':'inner_branch_residual'})
    transformer._fp_cache_branch_states = {}
    def branch_call(branch, hidden_states, timestep, kwargs):
        old_branch=getattr(transformer,'_fp_cache_current_branch',None)
        transformer._fp_cache_current_branch=str(branch)
        _fp_load_branch_cache_state(transformer,branch)
        transformer._fp_cache_cnt = int(call_idx) % int(num_steps)
        try:
            return transformer(hidden_states=hidden_states,timestep=timestep,return_dict=False,**kwargs)[0].float()
        finally:
            _fp_save_branch_cache_state(transformer,branch); transformer._fp_cache_current_branch=old_branch
    def k_model(x,sigma,**extra_args):
        nonlocal call_idx
        dtype=extra_args['dtype']; cfg_scale=float(extra_args['cfg_scale']); cfg_rescale=extra_args['cfg_rescale']; concat_latent=extra_args['concat_latent']; original_dtype=x.dtype
        step_idx=int(call_idx)%int(num_steps); selected=(step_idx in rcs_set) or call_idx==0
        x_model=x.to(dtype); timestep=(sigma.float()*t_scale).to(dtype); hidden=x_model if concat_latent is None else torch.cat([x_model,concat_latent.to(x_model)],dim=1)
        pos=branch_call('cond',hidden,timestep,extra_args['positive']); stats['atgs_cond_calls']+=1
        if cfg_scale==1.0:
            pred_cfg=pos
        else:
            if selected:
                ev=int(state.get('event_idx',0)); refresh=_fp_inner_atgs_refresh_decision(enable_atgs,state,ev,atgs_refresh_events); stats['outer_atgs_events']+=1
                if refresh:
                    neg=branch_call('uncond',hidden,timestep,extra_args['negative']); stats['atgs_uncond_refresh_calls']+=1
                    delta=(pos-neg).detach(); delta=_fp_update_gcrs_refresh_state_finalnovedio_exact(state,delta,stats)
                    reason='inner_rcs_atgs_refresh' if enable_atgs else 'inner_rcs_collect_full'
                    rec={'event_idx':ev,'section_idx':int(state.get('section_index',-1)),'step_idx':step_idx,'section_local_call_idx':int(call_idx),'refreshed_uncond':True,'reason':reason}
                    rec.update(_fp_tensor_feature_stats(delta)); stats.setdefault('cfg_event_records',[]).append(rec)
                else:
                    delta=_fp_predict_gcrs_reuse_finalnovedio_exact(state,stats).to(pos); stats['atgs_uncond_reuse_calls']+=1
                state['event_idx']=ev+1
            else:
                # RCS reuse is outside the ATGS graph. Keep UniPC valid and use the
                # independent uncond residual cache at this solver step.
                neg=branch_call('uncond',hidden,timestep,extra_args['negative']); delta=(pos-neg).detach()
            pred_cfg=pos+(cfg_scale-1.0)*delta
        pred=rescale_noise_cfg(pred_cfg,pos,guidance_rescale=cfg_rescale)
        if selected:
            stats['outer_rcs_full_calls']+=1; stats['atgs_rcs_full_nodes']+=1
        else:
            stats['outer_rcs_jvp_skip_calls']+=1; stats['atgs_rcs_reuse_steps']+=1
        call_idx+=1
        return (x.float()-pred.float()*append_dims(sigma.float(),x.ndim)).to(original_dtype)
    return k_model

def _fp_trac_outer_rcs_atgs_wrapper(
    transformer,
    *,
    rcs_refresh_steps: List[int],
    atgs_refresh_events: Set[int],
    stats: Dict[str, Any],
    num_steps: int,
    global_state: Optional[Dict[str, Any]] = None,
    enable_atgs: bool = False,
    observer_max_jump: int = 0,
    jvp_mode: str = "state_jvp",
    jvp_alpha: float = 1.0,
    jvp_clip_rho: float = 0.0,
    t_scale: float = 1000.0,
):
    """final_novedio-style FramePack TRAC wrapper.

    RCS is outside the transformer: non-refresh steps do not call cond/uncond
    transformer at all; they use a MeanCache/JVP velocity estimate and still
    return an x0 prediction to UniPC.  ATGS/GCRS is nested inside RCS and is
    evaluated only when RCS chooses a full cond event.
    """
    from diffusers_helper.k_diffusion.wrapper import append_dims, rescale_noise_cfg

    rcs_steps = sorted({min(int(num_steps) - 1, max(0, int(x))) for x in (rcs_refresh_steps or [])})
    if not rcs_steps:
        rcs_steps = _map_final_nodes50_to_framepack_steps(_FP_FINAL_NOVEDIO_BOUNDARY_NODES_50, int(num_steps))
    if 0 not in rcs_steps:
        rcs_steps.insert(0, 0)
    rcs_set = set(int(x) for x in rcs_steps)
    edge_order = _fp_build_edge_order_from_full_steps(int(num_steps), rcs_steps)
    atgs_refresh_events = set(int(x) for x in (atgs_refresh_events or set()))

    state: Dict[str, Any] = global_state if global_state is not None else {}
    state.setdefault('event_idx', 0)
    # delta_cache is intentionally allowed to be reset by caller at section boundaries,
    # matching final_novedio's segment-local last_delta caches with global event ids.
    state.setdefault('delta_cache', None)
    state.setdefault('prev_delta_cache', None)
    state.setdefault('anchor_delta_cache', None)
    log: List[Dict[str, Any]] = []
    prev_record: Optional[Dict[str, Any]] = None
    call_idx = 0

    stats.update({
        'outer_rcs_refresh_steps': [int(x) for x in rcs_steps],
        'outer_rcs_num_steps': int(num_steps),
        'outer_rcs_full_calls': int(stats.get('outer_rcs_full_calls', 0)),
        'outer_rcs_jvp_skip_calls': int(stats.get('outer_rcs_jvp_skip_calls', 0)),
        'outer_rcs_forced_full_first': int(stats.get('outer_rcs_forced_full_first', 0)),
        'outer_rcs_shape_mismatch_full': int(stats.get('outer_rcs_shape_mismatch_full', 0)),
        'outer_rcs_schedule_full': int(stats.get('outer_rcs_schedule_full', 0)),
        'outer_rcs_no_jvp_full': int(stats.get('outer_rcs_no_jvp_full', 0)),
        'outer_rcs_decisions': stats.get('outer_rcs_decisions', []),
        'outer_atgs_events': int(stats.get('outer_atgs_events', 0)),
        'cfg_event_records': stats.get('cfg_event_records', []),
        'outer_rcs_jvp_mode': str(jvp_mode),
        'outer_rcs_jvp_alpha': float(jvp_alpha),
        'outer_rcs_jvp_clip_rho': float(jvp_clip_rho),
    })

    def _record_decision(row: Dict[str, Any]) -> None:
        if len(stats.get('outer_rcs_decisions', [])) < 160:
            stats.setdefault('outer_rcs_decisions', []).append(row)

    def k_model(x, sigma, **extra_args):
        nonlocal call_idx, prev_record, log
        dtype = extra_args['dtype']
        cfg_scale = float(extra_args['cfg_scale'])
        cfg_rescale = extra_args['cfg_rescale']
        concat_latent = extra_args['concat_latent']
        original_dtype = x.dtype
        sigma = sigma.float()
        step_idx = int(call_idx) % int(num_steps)
        if 'sigmas' not in state or int(state.get('sigmas_num_steps', -1)) != int(num_steps):
            state['sigmas'] = _fp_get_flux_sigmas_for_x(x, int(num_steps), x.device).detach().float().cpu()
            state['sigmas_num_steps'] = int(num_steps)
        sigmas_cpu: torch.Tensor = state['sigmas']
        sigma_scalar = float(sigma.detach().flatten()[0].cpu())
        if prev_record is not None and prev_record.get('x_post') is None:
            prev_record['x_post'] = x.detach().float().cpu()
            prev_record['sigma_post'] = sigma_scalar

        x_model = x.to(dtype)
        timestep = (sigma * t_scale).to(dtype)
        hidden_states = x_model if concat_latent is None else torch.cat([x_model, concat_latent.to(x_model)], dim=1)

        should_full = False
        reason = ''
        if int(observer_max_jump) > 0:
            should_full, reason = True, 'observer_dense_full'
        elif len(log) == 0:
            should_full, reason = True, 'first_or_empty'
            stats['outer_rcs_forced_full_first'] = int(stats.get('outer_rcs_forced_full_first', 0)) + 1
        elif step_idx in rcs_set:
            should_full, reason = True, 'rcs_schedule_full'
            stats['outer_rcs_schedule_full'] = int(stats.get('outer_rcs_schedule_full', 0)) + 1
        elif tuple(log[-1]['x_pre'].shape) != tuple(x.shape):
            should_full, reason = True, 'shape_mismatch_full'
            stats['outer_rcs_shape_mismatch_full'] = int(stats.get('outer_rcs_shape_mismatch_full', 0)) + 1
        else:
            should_full, reason = False, 'rcs_jvp_skip'

        if should_full:
            old_branch = getattr(transformer, '_fp_cache_current_branch', None)
            old_method = getattr(transformer, '_fp_cache_method', None)
            transformer._fp_cache_current_branch = 'cond'
            # Keep method='trac' for cond full calls so the patched attention path can
            # apply SSC, but initialize_framepack_cache_port sets inner refresh_steps
            # to all steps; therefore this call is full, not residual-reused.
            pred_positive = transformer(hidden_states=hidden_states, timestep=timestep, return_dict=False, **extra_args['positive'])[0].float()
            stats['atgs_cond_calls'] = int(stats.get('atgs_cond_calls', 0)) + 1
            stats['outer_rcs_full_calls'] = int(stats.get('outer_rcs_full_calls', 0)) + 1
            stats['atgs_rcs_full_nodes'] = int(stats.get('atgs_rcs_full_nodes', 0)) + 1
            if cfg_scale == 1.0:
                pred_cfg = pred_positive
                stats['atgs_inactive_cfg1_events'] = int(stats.get('atgs_inactive_cfg1_events', 0)) + 1
            else:
                ev = int(state.get('event_idx', 0))
                refresh = (not bool(enable_atgs)) or (state.get('delta_cache') is None) or (ev in atgs_refresh_events)
                stats['outer_atgs_events'] = int(stats.get('outer_atgs_events', 0)) + 1
                if refresh:
                    transformer._fp_cache_current_branch = 'uncond'
                    saved_method = getattr(transformer, '_fp_cache_method', None)
                    transformer._fp_cache_method = None
                    pred_negative = transformer(hidden_states=hidden_states, timestep=timestep, return_dict=False, **extra_args['negative'])[0].float()
                    transformer._fp_cache_method = saved_method
                    delta = (pred_positive - pred_negative).detach()
                    delta = _fp_update_gcrs_refresh_state_finalnovedio_exact(state, delta, stats)
                    pred_cfg = pred_positive + (cfg_scale - 1.0) * delta
                    stats['atgs_uncond_refresh_calls'] = int(stats.get('atgs_uncond_refresh_calls', 0)) + 1
                    atgs_reason = 'refresh' if bool(enable_atgs) else 'cfg_full_no_atgs'
                else:
                    delta = _fp_predict_gcrs_reuse_finalnovedio_exact(state, stats).to(device=pred_positive.device, dtype=pred_positive.dtype)
                    pred_cfg = pred_positive + (cfg_scale - 1.0) * delta
                    stats['atgs_uncond_reuse_calls'] = int(stats.get('atgs_uncond_reuse_calls', 0)) + 1
                    atgs_reason = 'reuse'
                state['event_idx'] = ev + 1
                stats['atgs_global_event_idx'] = int(state.get('event_idx', 0))
                if len(stats.get('cfg_event_records', [])) < 20000:
                    _rec = {
                        'event_idx': ev,
                        'section_idx': int(state.get('section_index', -1)),
                        'step_idx': step_idx,
                        'section_local_call_idx': int(call_idx),
                        'refreshed_uncond': bool(refresh),
                        'reason': atgs_reason,
                    }
                    if refresh:
                        _rec.update(_fp_tensor_feature_stats(delta))
                    stats.setdefault('cfg_event_records', []).append(_rec)
            pred = rescale_noise_cfg(pred_cfg, pred_positive, guidance_rescale=cfg_rescale)
            transformer._fp_cache_current_branch = old_branch
            transformer._fp_cache_method = old_method
            v_pred = pred.detach().float()
        else:
            gap = int(edge_order[max(0, step_idx - 1)]) if edge_order else 1
            jvp_cur = _fp_predict_velocity_solveraware(
                log, sigma_current=sigma_scalar, mode=jvp_mode, alpha=jvp_alpha,
                clip_rho=jvp_clip_rho, edge_steps=gap,
            )
            if jvp_cur is None:
                # Safety fallback: if the JVP history is not mature, do a true full call.
                stats['outer_rcs_no_jvp_full'] = int(stats.get('outer_rcs_no_jvp_full', 0)) + 1
                old_branch = getattr(transformer, '_fp_cache_current_branch', None)
                transformer._fp_cache_current_branch = 'cond'
                pred_positive = transformer(hidden_states=hidden_states, timestep=timestep, return_dict=False, **extra_args['positive'])[0].float()
                stats['atgs_cond_calls'] = int(stats.get('atgs_cond_calls', 0)) + 1
                stats['outer_rcs_full_calls'] = int(stats.get('outer_rcs_full_calls', 0)) + 1
                stats['atgs_rcs_full_nodes'] = int(stats.get('atgs_rcs_full_nodes', 0)) + 1
                if cfg_scale == 1.0:
                    pred_cfg = pred_positive
                    stats['atgs_inactive_cfg1_events'] = int(stats.get('atgs_inactive_cfg1_events', 0)) + 1
                else:
                    ev = int(state.get('event_idx', 0))
                    transformer._fp_cache_current_branch = 'uncond'
                    saved_method = getattr(transformer, '_fp_cache_method', None)
                    transformer._fp_cache_method = None
                    pred_negative = transformer(hidden_states=hidden_states, timestep=timestep, return_dict=False, **extra_args['negative'])[0].float()
                    transformer._fp_cache_method = saved_method
                    delta = (pred_positive - pred_negative).detach()
                    delta = _fp_update_gcrs_refresh_state_finalnovedio_exact(state, delta, stats)
                    pred_cfg = pred_positive + (cfg_scale - 1.0) * delta
                    stats['atgs_uncond_refresh_calls'] = int(stats.get('atgs_uncond_refresh_calls', 0)) + 1
                    state['event_idx'] = ev + 1
                pred = rescale_noise_cfg(pred_cfg, pred_positive, guidance_rescale=cfg_rescale)
                transformer._fp_cache_current_branch = old_branch
                v_pred = pred.detach().float()
                reason = 'no_jvp_fallback_full'
            else:
                target_device = x.device
                target_dtype = x.dtype
                jvp_pred = jvp_cur.to(device=target_device, dtype=target_dtype)
                if str(jvp_mode).lower() == 'state_jvp':
                    prev_v = log[-1]['v'].to(device=target_device, dtype=target_dtype)
                    next_sigma = float(sigmas_cpu[min(step_idx + 1, int(num_steps))].item()) if step_idx + 1 <= int(num_steps) else sigma_scalar
                    denom_b = torch.as_tensor(next_sigma - sigma_scalar, device=target_device, dtype=target_dtype)
                    while denom_b.dim() < prev_v.ndim:
                        denom_b = denom_b.unsqueeze(-1)
                    v_pred = prev_v - jvp_pred * denom_b
                else:
                    v_pred = jvp_pred
                stats['outer_rcs_jvp_skip_calls'] = int(stats.get('outer_rcs_jvp_skip_calls', 0)) + 1
                stats['atgs_rcs_reuse_steps'] = int(stats.get('atgs_rcs_reuse_steps', 0)) + 1

        if int(observer_max_jump) > 0:
            next_sigma_obs = float(sigmas_cpu[min(step_idx + 1, int(num_steps))].item())
            obs_rows = _fp_collect_rcs_observer_rows_from_log(log, v_pred, sigma_pre=sigma_scalar, sigma_post=next_sigma_obs, current_node=step_idx, section_index=int(state.get('section_index', -1)), max_jump=int(observer_max_jump))
            if obs_rows:
                stats.setdefault('rcs_observer_rows', []).extend(obs_rows)
        x0 = x.float() - v_pred.float().to(x.device) * append_dims(sigma, x.ndim)
        rec = {'x_pre': x.detach().float().cpu(), 'sigma_pre': sigma_scalar, 'v': v_pred.detach().float().cpu(), 'step_idx': int(step_idx), 'reason': reason, 'x_post': None, 'sigma_post': None}
        log.append(rec)
        prev_record = rec
        _record_decision({'call_idx': int(call_idx), 'step_idx': int(step_idx), 'full': bool(should_full or reason.endswith('fallback_full')), 'reason': reason})
        call_idx += 1
        return x0.to(dtype=original_dtype)

    return k_model

def _fp_trac_atgs_wrapper(transformer, refresh_events: Set[int], stats: Dict[str, Any], t_scale: float = 1000.0, global_state: Optional[Dict[str, Any]] = None):
    """FramePack TRAC-graph ATGS wrapper.

    v5 advanced ATGS/GCRS on every sampler step, independently of whether RCS
    actually performed a full cond computation.  final_novedio first builds the
    GCRS graph from RCS-selected full nodes.  This wrapper therefore only
    advances event_idx when the cond branch increased the RCS full-call counter.
    RCS-reused cond steps reuse the current CFG delta and are not ATGS nodes.
    """
    from diffusers_helper.k_diffusion.wrapper import append_dims, rescale_noise_cfg

    refresh_events = set(int(x) for x in refresh_events)
    # v9: final_novedio semantics: ATGS/GCRS graph is global over all RCS-selected full nodes,
    # not reset per FramePack section.  The caller passes one state object for the whole video.
    state: Dict[str, Any] = global_state if global_state is not None else {}
    state.setdefault("event_idx", 0)
    state.setdefault("delta_cache", None)

    def k_model(x, sigma, **extra_args):
        dtype = extra_args["dtype"]
        cfg_scale = float(extra_args["cfg_scale"])
        cfg_rescale = extra_args["cfg_rescale"]
        concat_latent = extra_args["concat_latent"]
        original_dtype = x.dtype
        sigma = sigma.float()
        x = x.to(dtype)
        timestep = (sigma * t_scale).to(dtype)
        hidden_states = x if concat_latent is None else torch.cat([x, concat_latent.to(x)], dim=1)

        stats["atgs_cond_calls"] = int(stats.get("atgs_cond_calls", 0)) + 1
        old_branch = getattr(transformer, "_fp_cache_current_branch", None)
        old_method = getattr(transformer, "_fp_cache_method", None)
        cache_stats = getattr(transformer, "_fp_cache_stats", None)
        full_before = int((cache_stats or {}).get("full_calls", 0))
        reuse_before = int((cache_stats or {}).get("reuse_calls", 0))
        transformer._fp_cache_current_branch = "cond"
        transformer._fp_cache_method = old_method
        pred_positive = transformer(hidden_states=hidden_states, timestep=timestep, return_dict=False, **extra_args["positive"])[0].float()
        cache_stats = getattr(transformer, "_fp_cache_stats", None)
        full_after = int((cache_stats or {}).get("full_calls", 0))
        reuse_after = int((cache_stats or {}).get("reuse_calls", 0))
        rcs_cond_full = full_after > full_before
        rcs_cond_reuse = reuse_after > reuse_before and not rcs_cond_full
        if rcs_cond_full:
            stats["atgs_rcs_full_nodes"] = int(stats.get("atgs_rcs_full_nodes", 0)) + 1
        elif rcs_cond_reuse:
            stats["atgs_rcs_reuse_steps"] = int(stats.get("atgs_rcs_reuse_steps", 0)) + 1
        else:
            stats["atgs_rcs_unknown_steps"] = int(stats.get("atgs_rcs_unknown_steps", 0)) + 1

        if cfg_scale == 1.0:
            pred_cfg = pred_positive
            stats["atgs_inactive_cfg1_events"] = int(stats.get("atgs_inactive_cfg1_events", 0)) + 1
        else:
            ev = int(state["event_idx"])
            refresh = (state.get("delta_cache") is None) or (rcs_cond_full and ev in refresh_events)
            if refresh:
                transformer._fp_cache_current_branch = "uncond"
                saved_method = getattr(transformer, "_fp_cache_method", None)
                transformer._fp_cache_method = None
                pred_negative = transformer(hidden_states=hidden_states, timestep=timestep, return_dict=False, **extra_args["negative"])[0].float()
                transformer._fp_cache_method = saved_method
                delta = (pred_positive - pred_negative).detach()
                state["delta_cache"] = delta
                pred_cfg = pred_negative + cfg_scale * (pred_positive - pred_negative)
                stats["atgs_uncond_refresh_calls"] = int(stats.get("atgs_uncond_refresh_calls", 0)) + 1
            else:
                delta = state["delta_cache"].to(device=pred_positive.device, dtype=pred_positive.dtype)
                pred_cfg = pred_positive + (cfg_scale - 1.0) * delta
                stats["atgs_uncond_reuse_calls"] = int(stats.get("atgs_uncond_reuse_calls", 0)) + 1
            if rcs_cond_full:
                state["event_idx"] = ev + 1
            stats["atgs_global_event_idx"] = int(state.get("event_idx", 0))
        transformer._fp_cache_current_branch = old_branch
        transformer._fp_cache_method = old_method

        pred = rescale_noise_cfg(pred_cfg, pred_positive, guidance_rescale=cfg_rescale)
        x0 = x.float() - pred.float() * append_dims(sigma, x.ndim)
        return x0.to(dtype=original_dtype)

    return k_model

def _accumulate_atgs_stats(total: Dict[str, Any], part: Optional[Dict[str, Any]]) -> None:
    if not part:
        return
    for k in [
        "atgs_cond_calls", "atgs_uncond_refresh_calls", "atgs_uncond_reuse_calls", "atgs_inactive_cfg1_events",
        "atgs_rcs_full_nodes", "atgs_rcs_reuse_steps", "atgs_rcs_unknown_steps", "outer_rcs_full_calls",
        "outer_rcs_jvp_skip_calls", "outer_rcs_forced_full_first", "outer_rcs_shape_mismatch_full",
        "outer_rcs_schedule_full", "outer_rcs_no_jvp_full", "outer_atgs_events",
        "atgs_gcrs_anchor_refresh_updates", "atgs_gcrs_freq_anchor_reuse_corrections",
    ]:
        total[k] = int(total.get(k, 0)) + int(part.get(k, 0))
    for k in ["outer_rcs_decisions", "cfg_event_records", "atgs_gcrs_correction_ratio_values", "rcs_observer_rows"]:
        if part.get(k):
            total.setdefault(k, [])
            cap = 4000 if k == "rcs_observer_rows" else 240
            room = max(0, cap - len(total[k]))
            total[k].extend(list(part[k])[:room])
    if part.get("outer_rcs_refresh_steps") is not None:
        total["outer_rcs_refresh_steps_last_section"] = part.get("outer_rcs_refresh_steps")


def _fp_reset_persistent_ssc_state(transformer) -> None:
    for module in transformer.modules():
        if hasattr(module, "_fp_trac_persistent_anchor_bank"):
            module._fp_trac_persistent_anchor_bank = {}
        if hasattr(module, "_fp_trac_motion_prev_last_bank"):
            module._fp_trac_motion_prev_last_bank = {}


def generate_one(models, *, image_path: Path, prompt: str, method: str, seed: int, total_second_length: float, latent_window_size: int, steps: int, cfg: float, gs: float, rs: float, gpu_memory_preservation: float, mp4_crf: int, out_path: Path, trac_enable_atgs: bool = False, trac_atgs_refresh_events: Optional[Set[int]] = None, trac_rcs_first_steps: Optional[List[int]] = None, trac_rcs_later_steps: Optional[List[int]] = None, trac_first_sections: int = 1, trac_rcs_observer_max_jump: int = 0, trac_jvp_mode: str = "state_jvp", trac_jvp_alpha: float = 1.0, trac_jvp_clip_rho: float = 0.0, trac_rcs_backend: str = "outer_jvp") -> tuple[float, Dict[str, Any]]:
    from diffusers_helper.hunyuan import encode_prompt_conds, vae_decode, vae_encode
    from diffusers_helper.utils import save_bcthw_as_mp4, crop_or_pad_yield_mask, soft_append_bcthw, resize_and_center_crop
    from diffusers_helper.memory import gpu, move_model_to_device_with_memory_preservation, offload_model_from_device_for_memory_preservation, unload_complete_models, load_model_as_complete, fake_diffusers_current_device
    from diffusers_helper.clip_vision import hf_clip_vision_encode
    from diffusers_helper.bucket_tools import find_nearest_bucket
    from diffusers_helper.pipelines.k_diffusion_hunyuan import sample_hunyuan

    _fp_seed_all(seed)

    if method in CACHE_METHODS:
        install_framepack_cache_port(models["transformer"])
        _fp_reset_persistent_ssc_state(models["transformer"])

    text_encoder = models["text_encoder"]
    text_encoder_2 = models["text_encoder_2"]
    tokenizer = models["tokenizer"]
    tokenizer_2 = models["tokenizer_2"]
    vae = models["vae"]
    feature_extractor = models["feature_extractor"]
    image_encoder = models["image_encoder"]
    transformer = models["transformer"]
    high_vram = models["high_vram"]

    total_stats: Dict[str, Any] = {"method": method, "seed_reset_applied": True, "seed_value": int(seed), "sections": 0, "full_calls": 0, "reuse_calls": 0, "shape_mismatch_full": 0, "motion_forced_full": 0, "fixed_schedule_full": 0, "threshold_full": 0, "protected_full": 0, "lowres_ssa_fused_events": 0, "lowres_ssa_shape_mismatch": 0, "lowres_ssa_missing_anchor": 0, "lowres_ssa_anchor_group_events": 0, "lowres_ssa_anchor_token_events": 0, "lowres_ssa_motion_gate_events": 0, "atgs_cond_calls": 0, "atgs_uncond_refresh_calls": 0, "atgs_uncond_reuse_calls": 0, "atgs_inactive_cfg1_events": 0, "outer_rcs_full_calls": 0, "outer_rcs_jvp_skip_calls": 0, "outer_atgs_events": 0, "section_stats": [], "outer_rcs_decisions": [], "cfg_event_records": []}
    t0 = time.time()
    if not high_vram:
        unload_complete_models(text_encoder, text_encoder_2, image_encoder, vae, transformer)
    if not high_vram:
        fake_diffusers_current_device(text_encoder, gpu)
        load_model_as_complete(text_encoder_2, target_device=gpu)
    llama_vec, clip_l_pooler = encode_prompt_conds(prompt, text_encoder, text_encoder_2, tokenizer, tokenizer_2)
    llama_vec_n, clip_l_pooler_n = torch.zeros_like(llama_vec), torch.zeros_like(clip_l_pooler)
    llama_vec, llama_attention_mask = crop_or_pad_yield_mask(llama_vec, length=512)
    llama_vec_n, llama_attention_mask_n = crop_or_pad_yield_mask(llama_vec_n, length=512)

    input_image = np.array(Image.open(image_path).convert("RGB"))
    H, W, C = input_image.shape
    height, width = find_nearest_bucket(H, W, resolution=640)
    input_image_np = resize_and_center_crop(input_image, target_width=width, target_height=height)
    input_image_pt = torch.from_numpy(input_image_np).float() / 127.5 - 1
    input_image_pt = input_image_pt.permute(2, 0, 1)[None, :, None]
    if not high_vram:
        load_model_as_complete(vae, target_device=gpu)
    # VAE latent_dist.sample() uses the global device RNG rather than ``rnd``.
    # Reseed immediately here so dense and accelerated runs share the same image latent.
    _fp_seed_all(seed)
    start_latent = vae_encode(input_image_pt, vae)
    if not high_vram:
        load_model_as_complete(image_encoder, target_device=gpu)
    image_encoder_output = hf_clip_vision_encode(input_image_np, feature_extractor, image_encoder)
    image_encoder_last_hidden_state = image_encoder_output.last_hidden_state.to(transformer.dtype)
    llama_vec = llama_vec.to(transformer.dtype)
    llama_vec_n = llama_vec_n.to(transformer.dtype)
    clip_l_pooler = clip_l_pooler.to(transformer.dtype)
    clip_l_pooler_n = clip_l_pooler_n.to(transformer.dtype)

    rnd = torch.Generator("cpu").manual_seed(seed)
    total_latent_sections = max(round((total_second_length * 30) / (latent_window_size * 4)), 1)
    history_latents = torch.zeros(size=(1, 16, 16 + 2 + 1, height // 8, width // 8), dtype=torch.float32).cpu()
    history_latents = torch.cat([history_latents, start_latent.to(history_latents)], dim=2)
    history_pixels = None
    total_generated_latent_frames = 1

    # v9: persistent ATGS state across FramePack sections, so refresh_events are interpreted
    # on the concatenated RCS-full-node graph for the whole video.
    atgs_global_state: Dict[str, Any] = {"event_idx": 0, "delta_cache": None}

    for section_index in range(int(total_latent_sections)):
        transformer._fp_trac_section_index = int(section_index)
        # v10: first-section-aware RCS is now an OUTER k_model decision.
        # RCS skipped nodes use MeanCache/JVP and never enter ATGS/GCRS.
        section_rcs_steps: List[int] = []
        if method == "trac" and ((trac_rcs_first_steps or []) or (trac_rcs_later_steps or [])):
            if int(section_index) < int(trac_first_sections) and (trac_rcs_first_steps or []):
                section_rcs_steps = list(trac_rcs_first_steps or [])
            elif (trac_rcs_later_steps or []):
                section_rcs_steps = list(trac_rcs_later_steps or [])
            elif (trac_rcs_first_steps or []):
                section_rcs_steps = list(trac_rcs_first_steps or [])
            transformer._fp_trac_override_refresh_steps = list(section_rcs_steps)
        if method == "trac":
            # final_novedio caches CFG deltas per segment while event ids remain global.
            atgs_global_state["delta_cache"] = None
            atgs_global_state["prev_delta_cache"] = None
            atgs_global_state["anchor_delta_cache"] = None
            atgs_global_state["section_index"] = int(section_index)
        if not high_vram:
            unload_complete_models()
            move_model_to_device_with_memory_preservation(transformer, target_device=gpu, preserved_memory_gb=gpu_memory_preservation)
        if method == "vanilla":
            transformer.initialize_teacache(enable_teacache=False)
            if hasattr(transformer, "_fp_cache_method"):
                transformer._fp_cache_method = None
        elif method == "teacache_slow":
            transformer.initialize_teacache(enable_teacache=True, num_steps=steps, rel_l1_thresh=0.10)
            if hasattr(transformer, "_fp_cache_method"):
                transformer._fp_cache_method = None
        elif method == "teacache_fast":
            transformer.initialize_teacache(enable_teacache=True, num_steps=steps, rel_l1_thresh=0.15)
            if hasattr(transformer, "_fp_cache_method"):
                transformer._fp_cache_method = None
        elif method in CACHE_METHODS:
            transformer.initialize_framepack_cache_port(method=method, num_steps=steps)
            if method == "trac" and hasattr(transformer, "_fp_cache_stats"):
                if not section_rcs_steps:
                    section_rcs_steps = list(transformer._fp_cache_stats.get("trac_mapped_refresh_steps") or transformer._fp_cache_stats.get("refresh_steps") or [])
                # Inner transformer cache must not implement RCS.  v10 RCS lives in k_model;
                # cond full calls are forced full here only to enable the SSC attention patch.
                if str(trac_rcs_backend) == "outer_jvp":
                    transformer._fp_cache_refresh_steps = set(range(int(steps)))
                    transformer._fp_cache_stats["inner_cache_mode"] = "full_only_for_outer_rcs_ssc"
                else:
                    transformer._fp_cache_refresh_steps = set(int(x) for x in section_rcs_steps)
                    transformer._fp_cache_stats["inner_cache_mode"] = "branch_aware_fixed_schedule_residual_reuse"
                transformer._fp_cache_ret_steps = 0
                transformer._fp_cache_cutoff_tail = 0
                transformer._fp_cache_stats["outer_rcs_refresh_steps"] = sorted(int(x) for x in section_rcs_steps)
                transformer._fp_cache_stats["cfg_scale"] = float(cfg)
                transformer._fp_cache_stats["gcrs_status"] = "inactive_official_framepack_cfg1_negative_branch_skipped" if float(cfg) == 1.0 else ("active_only_on_outer_rcs_full_events" if bool(trac_enable_atgs) else "cfg_gt1_full_uncond_no_atgs")
        else:
            raise ValueError(f"unknown method={method}")

        indices = torch.arange(0, sum([1, 16, 2, 1, latent_window_size])).unsqueeze(0)
        clean_latent_indices_start, clean_latent_4x_indices, clean_latent_2x_indices, clean_latent_1x_indices, latent_indices = indices.split([1, 16, 2, 1, latent_window_size], dim=1)
        clean_latent_indices = torch.cat([clean_latent_indices_start, clean_latent_1x_indices], dim=1)
        clean_latents_4x, clean_latents_2x, clean_latents_1x = history_latents[:, :, -sum([16, 2, 1]):, :, :].split([16, 2, 1], dim=2)
        clean_latents = torch.cat([start_latent.to(history_latents), clean_latents_1x], dim=2)
        atgs_stats: Dict[str, Any] = {}
        kh_mod = None
        orig_fm_wrapper = None
        if method == "trac":
            import diffusers_helper.pipelines.k_diffusion_hunyuan as kh_mod
            orig_fm_wrapper = kh_mod.fm_wrapper
            refresh_events = set(int(x) for x in (trac_atgs_refresh_events or set()))
            if str(trac_rcs_backend) == "inner_branch_residual":
                kh_mod.fm_wrapper = lambda tr: _fp_trac_inner_branch_rcs_wrapper(
                    tr, rcs_refresh_steps=list(section_rcs_steps), stats=atgs_stats, num_steps=int(steps), global_state=atgs_global_state, enable_atgs=bool(trac_enable_atgs), atgs_refresh_events=refresh_events
                )
            else:
                kh_mod.fm_wrapper = lambda tr: _fp_trac_outer_rcs_atgs_wrapper(
                    tr,
                    rcs_refresh_steps=list(section_rcs_steps),
                    atgs_refresh_events=refresh_events,
                    stats=atgs_stats,
                    num_steps=int(steps),
                    global_state=atgs_global_state,
                    enable_atgs=bool(trac_enable_atgs),
                    observer_max_jump=int(trac_rcs_observer_max_jump),
                    jvp_mode=str(trac_jvp_mode),
                    jvp_alpha=float(trac_jvp_alpha),
                    jvp_clip_rho=float(trac_jvp_clip_rho),
                )
        try:
            generated_latents = sample_hunyuan(
                transformer=transformer,
            sampler="unipc",
            width=width,
            height=height,
            frames=latent_window_size * 4 - 3,
            real_guidance_scale=cfg,
            distilled_guidance_scale=gs,
            guidance_rescale=rs,
            num_inference_steps=steps,
            generator=rnd,
            prompt_embeds=llama_vec,
            prompt_embeds_mask=llama_attention_mask,
            prompt_poolers=clip_l_pooler,
            negative_prompt_embeds=llama_vec_n,
            negative_prompt_embeds_mask=llama_attention_mask_n,
            negative_prompt_poolers=clip_l_pooler_n,
            device=gpu,
            dtype=torch.bfloat16,
            image_embeddings=image_encoder_last_hidden_state,
            latent_indices=latent_indices,
            clean_latents=clean_latents,
            clean_latent_indices=clean_latent_indices,
            clean_latents_2x=clean_latents_2x,
            clean_latent_2x_indices=clean_latent_2x_indices,
            clean_latents_4x=clean_latents_4x,
                clean_latent_4x_indices=clean_latent_4x_indices,
            )
        finally:
            if kh_mod is not None and orig_fm_wrapper is not None:
                kh_mod.fm_wrapper = orig_fm_wrapper
        if method in CACHE_METHODS:
            _accumulate_stats(total_stats, getattr(transformer, "_fp_cache_stats", None))
            _accumulate_atgs_stats(total_stats, atgs_stats)
        total_stats["sections"] += 1
        total_generated_latent_frames += int(generated_latents.shape[2])
        history_latents = torch.cat([history_latents, generated_latents.to(history_latents)], dim=2)
        if not high_vram:
            offload_model_from_device_for_memory_preservation(transformer, target_device=gpu, preserved_memory_gb=8)
            load_model_as_complete(vae, target_device=gpu)
        real_history_latents = history_latents[:, :, -total_generated_latent_frames:, :, :]
        if history_pixels is None:
            history_pixels = vae_decode(real_history_latents, vae).cpu()
        else:
            section_latent_frames = latent_window_size * 2
            overlapped_frames = latent_window_size * 4 - 3
            current_pixels = vae_decode(real_history_latents[:, :, -section_latent_frames:], vae).cpu()
            history_pixels = soft_append_bcthw(history_pixels, current_pixels, overlapped_frames)
        if not high_vram:
            unload_complete_models()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_bcthw_as_mp4(history_pixels, out_path, fps=30, crf=mp4_crf)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    return elapsed, total_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=ALL_METHODS, required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--weight_root", required=True)
    ap.add_argument("--jobs", required=True, help="CSV/JSONL with prompt,image_path[,name]")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=31337)
    ap.add_argument("--total_second_length", type=float, default=5.0)
    ap.add_argument("--latent_window_size", type=int, default=9)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--gs", type=float, default=10.0)
    ap.add_argument("--rs", type=float, default=0.0)
    ap.add_argument("--gpu_memory_preservation", type=float, default=6.0)
    ap.add_argument("--mp4_crf", type=int, default=16)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0, help="0 means all after start")
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--trac_rcs_schedule", default="", help="FramePack-local calibrated RCS refresh steps, either CSV or JSON with steps/nodes/refresh_steps.")
    ap.add_argument("--trac_rcs_first_schedule", default="", help="Optional first-section/FG RCS refresh steps. If set with --trac_rcs_later_schedule, section_index < --trac_first_sections uses this schedule.")
    ap.add_argument("--trac_rcs_later_schedule", default="", help="Optional later-section RCS refresh steps for FramePack TRAC FG-special calibration/final runs.")
    ap.add_argument("--trac_first_sections", type=int, default=1, help="Number of initial FramePack sections treated as FG for --trac_rcs_first_schedule.")
    ap.add_argument("--trac_enable_atgs", action="store_true", help="Enable FramePack-local calibrated ATGS/GCRS delta reuse when --cfg > 1.")
    ap.add_argument("--trac_atgs_schedule", default="", help="FramePack-local calibrated ATGS refresh events, either CSV or JSON with refresh_events/refresh_nodes/events/nodes.")
    ap.add_argument("--trac_disable_ssc", action="store_true", help="Disable LowResSSA/SSC for RCS/ATGS calibration-only runs.")
    ap.add_argument("--trac_collect_rcs_observer", action="store_true", help="Collect one-time dense RCS observer rows; requires method=trac,cfg=1,SSC off,ATGS off.")
    ap.add_argument("--trac_rcs_observer_max_jump", type=int, default=8)
    ap.add_argument("--trac_jvp_mode", choices=["state_jvp", "hold", "velocity_secant"], default="state_jvp")
    ap.add_argument("--trac_jvp_alpha", type=float, default=1.0)
    ap.add_argument("--trac_jvp_clip_rho", type=float, default=0.0)
    ap.add_argument("--trac_rcs_backend", choices=["outer_jvp", "inner_branch_residual"], default="outer_jvp")
    ap.add_argument("--fixed_seed", action="store_true", help="Force every row to use --seed and ignore per-row manifest seeds.")
    args = ap.parse_args()
    if bool(args.trac_collect_rcs_observer):
        _fp_validate_rcs_observer_contract(method=args.method, cfg=float(args.cfg), enable_atgs=bool(args.trac_enable_atgs), disable_ssc=bool(args.trac_disable_ssc), max_jump=int(args.trac_rcs_observer_max_jump))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run_config.json", vars(args))
    rows: List[Dict[str, Any]] = []
    jobs_all = read_jobs(Path(args.jobs))
    jobs = jobs_all[args.start : (args.end if args.end > 0 else None)]
    write_json(out / "subset_info.json", {"source_jobs": args.jobs, "source_count": len(jobs_all), "start": args.start, "end": args.end, "count": len(jobs)})
    models = load_models(Path(args.repo), Path(args.weight_root))
    trac_rcs_steps = read_schedule_steps(args.trac_rcs_schedule) if args.trac_rcs_schedule else []
    trac_rcs_first_steps = read_schedule_steps(args.trac_rcs_first_schedule) if args.trac_rcs_first_schedule else []
    trac_rcs_later_steps = read_schedule_steps(args.trac_rcs_later_schedule) if args.trac_rcs_later_schedule else []
    trac_atgs_events = read_schedule_steps(args.trac_atgs_schedule, key_candidates=("refresh_events", "events", "refresh_nodes", "nodes", "steps")) if args.trac_atgs_schedule else []
    trac_rcs_steps = _fp_normalize_rcs_schedule_nodes(trac_rcs_steps, int(args.steps)) if trac_rcs_steps else []
    trac_rcs_first_steps = _fp_normalize_rcs_schedule_nodes(trac_rcs_first_steps, int(args.steps)) if trac_rcs_first_steps else []
    trac_rcs_later_steps = _fp_normalize_rcs_schedule_nodes(trac_rcs_later_steps, int(args.steps)) if trac_rcs_later_steps else []
    if bool(args.trac_collect_rcs_observer):
        trac_rcs_first_steps = list(range(int(args.steps)))
        trac_rcs_later_steps = list(range(int(args.steps)))
    if trac_rcs_steps:
        models["transformer"]._fp_trac_override_refresh_steps = trac_rcs_steps
    if trac_rcs_first_steps or trac_rcs_later_steps:
        # The actual per-section override is assigned inside generate_one before
        # initialize_framepack_cache_port(), but keep a safe default for smoke/debug.
        models["transformer"]._fp_trac_override_refresh_steps = trac_rcs_first_steps or trac_rcs_later_steps
    if trac_atgs_events:
        models["transformer"]._fp_trac_atgs_refresh_events = set(trac_atgs_events)
    models["transformer"]._fp_trac_disable_ssc = bool(args.trac_disable_ssc)
    write_json(out / "trac_calibrated_schedule_config.json", {
        "trac_rcs_schedule_arg": args.trac_rcs_schedule,
        "trac_rcs_steps": trac_rcs_steps,
        "trac_rcs_first_schedule_arg": args.trac_rcs_first_schedule,
        "trac_rcs_first_steps": trac_rcs_first_steps,
        "trac_rcs_later_schedule_arg": args.trac_rcs_later_schedule,
        "trac_rcs_later_steps": trac_rcs_later_steps,
        "trac_first_sections": int(args.trac_first_sections),
        "trac_enable_atgs": bool(args.trac_enable_atgs),
        "trac_atgs_schedule_arg": args.trac_atgs_schedule,
        "trac_atgs_refresh_events": trac_atgs_events,
        "trac_disable_ssc": bool(args.trac_disable_ssc),
        "cfg": float(args.cfg),
        "atgs_note": "v13 final_novedio semantics: outer RCS first; RCS skip uses MeanCache/JVP; ATGS acts only on RCS-full events; reused CFG delta uses exact freq_anchor_strong previous/EMA-anchor low-frequency correction.",
    })
    for local_i, j in enumerate(jobs):
        i = int(j.get("index", args.start + local_i))
        name = j.get("name") or f"{i:04d}"
        seed = int(args.seed) if bool(args.fixed_seed) else int(j.get("seed", args.seed + i))
        out_path = out / "videos" / f"{name}.mp4"
        try:
            if args.skip_existing and out_path.exists() and out_path.stat().st_size > 0:
                rows.append({"source_index": i, "local_index": local_i, "name": name, "seed": seed, "status": "skipped_existing", "elapsed_sec": 0.0})
            else:
                elapsed, stats = generate_one(
                    models,
                    image_path=Path(j["image_path"]),
                    prompt=j["prompt"],
                    method=args.method,
                    seed=seed,
                    total_second_length=args.total_second_length,
                    latent_window_size=args.latent_window_size,
                    steps=args.steps,
                    cfg=args.cfg,
                    gs=args.gs,
                    rs=args.rs,
                    gpu_memory_preservation=args.gpu_memory_preservation,
                    mp4_crf=args.mp4_crf,
                    out_path=out_path,
                    trac_enable_atgs=bool(args.trac_enable_atgs),
                    trac_atgs_refresh_events=set(trac_atgs_events),
                    trac_rcs_first_steps=trac_rcs_first_steps,
                    trac_rcs_later_steps=trac_rcs_later_steps,
                    trac_first_sections=int(args.trac_first_sections),
                    trac_rcs_observer_max_jump=int(args.trac_rcs_observer_max_jump) if bool(args.trac_collect_rcs_observer) else 0,
                    trac_jvp_mode=str(args.trac_jvp_mode),
                    trac_jvp_alpha=float(args.trac_jvp_alpha),
                    trac_jvp_clip_rho=float(args.trac_jvp_clip_rho),
                    trac_rcs_backend=str(args.trac_rcs_backend),
                )
                row = {"source_index": i, "local_index": local_i, "name": name, "seed": seed, "status": "done", "elapsed_sec": elapsed}
                if bool(args.trac_collect_rcs_observer):
                    for obs in stats.get("rcs_observer_rows", []):
                        obs["prompt_index"] = int(i)
                        obs["prompt"] = str(j.get("prompt", ""))
                if args.method in CACHE_METHODS:
                    row.update({
                        "cache_full_calls": int(stats.get("full_calls", 0)),
                        "cache_reuse_calls": int(stats.get("reuse_calls", 0)),
                        "cache_motion_forced_full": int(stats.get("motion_forced_full", 0)),
                        "cache_fixed_schedule_full": int(stats.get("fixed_schedule_full", 0)),
                        "cache_threshold_full": int(stats.get("threshold_full", 0)),
                        "cache_protected_full": int(stats.get("protected_full", 0)),
                        "lowres_ssa_fused_events": int(stats.get("lowres_ssa_fused_events", 0)),
                        "lowres_ssa_shape_mismatch": int(stats.get("lowres_ssa_shape_mismatch", 0)),
                        "lowres_ssa_motion_gate_events": int(stats.get("lowres_ssa_motion_gate_events", 0)),
                        "atgs_cond_calls": int(stats.get("atgs_cond_calls", 0)),
                        "atgs_uncond_refresh_calls": int(stats.get("atgs_uncond_refresh_calls", 0)),
                        "atgs_uncond_reuse_calls": int(stats.get("atgs_uncond_reuse_calls", 0)),
                        "atgs_inactive_cfg1_events": int(stats.get("atgs_inactive_cfg1_events", 0)),
                        "atgs_rcs_full_nodes": int(stats.get("atgs_rcs_full_nodes", 0)),
                        "atgs_rcs_reuse_steps": int(stats.get("atgs_rcs_reuse_steps", 0)),
                        "atgs_rcs_unknown_steps": int(stats.get("atgs_rcs_unknown_steps", 0)),
                        "outer_rcs_full_calls": int(stats.get("outer_rcs_full_calls", 0)),
                        "outer_rcs_jvp_skip_calls": int(stats.get("outer_rcs_jvp_skip_calls", 0)),
                        "outer_atgs_events": int(stats.get("outer_atgs_events", 0)),
                        "atgs_gcrs_anchor_refresh_updates": int(stats.get("atgs_gcrs_anchor_refresh_updates", 0)),
                        "atgs_gcrs_freq_anchor_reuse_corrections": int(stats.get("atgs_gcrs_freq_anchor_reuse_corrections", 0)),
                        "atgs_gcrs_correction_ratio_mean": (sum(stats.get("atgs_gcrs_correction_ratio_values", [])) / len(stats.get("atgs_gcrs_correction_ratio_values", []))) if stats.get("atgs_gcrs_correction_ratio_values") else None,
                        "rcs_observer_row_count": int(len(stats.get("rcs_observer_rows", []))),
                    })
                    write_json(out / "cache_stats" / f"{i:05d}_{name[:80]}.json", stats)
                rows.append(row)
            write_json(out / "status.json", {"status": "running", "done": len(rows), "total": len(jobs), "rows": rows, "updated_at": time.strftime("%F %T")})
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            (out / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
            rows.append({"source_index": i, "local_index": local_i, "name": name, "seed": seed, "status": f"failed:{e}", "elapsed_sec": ""})
            write_json(out / "status.json", {"status": "failed", "rows": rows, "error": str(e), "updated_at": time.strftime("%F %T")})
            raise
    write_json(out / "status.json", {"status": "done", "done": len(rows), "total": len(jobs), "rows": rows, "updated_at": time.strftime("%F %T")})


if __name__ == "__main__":
    main()
