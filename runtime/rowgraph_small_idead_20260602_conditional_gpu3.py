#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import io
import itertools
import json
import time
import importlib.metadata as _importlib_metadata
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import imageio.v2 as imageio
import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity

_real_metadata_version = _importlib_metadata.version

def _patched_metadata_version(name: str):
    if name in {"huggingface-hub", "huggingface_hub"}:
        return "0.26.0"
    return _real_metadata_version(name)
_importlib_metadata.version = _patched_metadata_version  # type: ignore[assignment]

from backend import REPO_ROOT
THIS_DIR = Path(__file__).resolve().parent
for p in [REPO_ROOT, THIS_DIR, THIS_DIR / 'ideaE_transition_penalty_validation_20260508']:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from calibrate_skyreels import NEGATIVE_PROMPT, read_prompts, get_resolution, set_seed
from official_longvideo_copy_exact import init_copy_exact_pipe, make_runtime_args
from meancache_core import compute_triplet_edge_stats_from_trace, aggregate_edge_stats, solve_schedule_dp, parse_int_list
from ideaE_transition_penalty_validation_20260508.transition_penalty_validation import top_m_dp_paths
from strict_longvideo_copyexact_idead_calib_20260526 import (
    save_video, load_video_rgb, compute_metrics_from_arrays,
    dense_longvideo_video, _prepare_text, _reset_segment_state, _reset_per_iter_state,
)
from official_style_impl.official_style_meancache import compute_current_jvp, build_edge_order_from_nodes
from skyreels_v2_infer.scheduler.fm_solvers_unipc import FlowUniPCMultistepScheduler


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)


def write_npz(path: Path, data: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def timestep_sigma_maps(sample_scheduler) -> Tuple[Dict[int, float], Dict[int, float]]:
    timesteps = sample_scheduler.timesteps.detach().cpu().tolist()
    sigmas = sample_scheduler.sigmas.detach().cpu().tolist()
    pre_map = {}
    post_map = {}
    for i, t in enumerate(timesteps):
        ti = int(t)
        pre_map[ti] = float(sigmas[i])
        post_map[ti] = float(sigmas[i + 1])
    pre_map[0] = float(sigmas[-1])
    post_map[0] = float(sigmas[-1])
    return pre_map, post_map


def log_event(phase: str, **fields: Any) -> None:
    parts = [f"[{phase}]"]
    for key, value in fields.items():
        parts.append(f"{key}={value}")
    print(" ".join(parts), flush=True)


def progress_iter(iterable, *, desc: str):
    from tqdm import tqdm
    return tqdm(iterable, desc=desc, leave=False, disable=not sys.stdout.isatty())


def last_active_local_index(update_mask_i: torch.Tensor, vs: int, ve: int, *, row_idx: int, seg_idx: int) -> int:
    active_local = torch.nonzero(update_mask_i[vs:ve], as_tuple=False).flatten()
    if active_local.numel() == 0:
        raise RuntimeError(f'row {row_idx} has no active update positions in seg{seg_idx + 1}')
    return int(active_local[-1].item())


def row_rep_timestep(timestep: torch.Tensor, update_mask_i: torch.Tensor, vs: int, ve: int, *, row_idx: int, seg_idx: int) -> int:
    local_idx = last_active_local_index(update_mask_i, vs, ve, row_idx=row_idx, seg_idx=seg_idx)
    return int(timestep[0, local_idx].item())


def encode_prefix_video(pipe, output_video: torch.Tensor, *, overlap_history: int, prompt_device: torch.device, causal_block_size: int):
    prefix_video = output_video[:, -overlap_history:].to(prompt_device)
    prefix_video = [pipe.vae.encode(prefix_video.unsqueeze(0))[0]]
    if prefix_video[0].shape[1] % causal_block_size != 0:
        truncate_len = prefix_video[0].shape[1] % causal_block_size
        prefix_video[0] = prefix_video[0][:, : prefix_video[0].shape[1] - truncate_len]
    return prefix_video, prefix_video[0].shape[1]


def mean_rank_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_id: Dict[int, List[Dict[str, Any]]] = {}
    for r in rows:
        by_id.setdefault(int(r['combo_id']), []).append(r)
    out = []
    for cid, vals in by_id.items():
        out.append({
            'combo_id': cid,
            'seg1_path_id': int(vals[0]['seg1_path_id']),
            'seg2_path_id': int(vals[0]['seg2_path_id']),
            'seg1_nodes': vals[0]['seg1_nodes'],
            'seg2_nodes': vals[0]['seg2_nodes'],
            'mean_lpips': float(np.mean([float(v['lpips_mean']) for v in vals])),
            'mean_psnr': float(np.mean([float(v['psnr_mean']) for v in vals])),
            'mean_ssim': float(np.mean([float(v['ssim_mean']) for v in vals])),
            'mean_elapsed_sec': float(np.mean([float(v['elapsed_sec']) for v in vals])),
        })
    out.sort(key=lambda r: (r['mean_lpips'], -r['mean_psnr'], -r['mean_ssim'], r['combo_id']))
    return out


def prepare_segment_iteration(
    pipe,
    *,
    output_video: Optional[torch.Tensor],
    prompt_device: torch.device,
    overlap_history: int,
    base_latent: int,
    overlap_latent: int,
    latent_length: int,
    seg_idx: int,
    causal_block_size: int,
    latent_height: int,
    latent_width: int,
    generator: torch.Generator,
) -> Tuple[List[torch.Tensor], int, int]:
    prefix_video = None
    prefix_latent_len = 0
    if output_video is not None:
        prefix_video, prefix_latent_len = encode_prefix_video(
            pipe,
            output_video,
            overlap_history=overlap_history,
            prompt_device=prompt_device,
            causal_block_size=causal_block_size,
        )
        finished_frame_num = seg_idx * (base_latent - overlap_latent) + overlap_latent
        left_frame_num = latent_length - finished_frame_num
        base_num_frames_iter = min(left_frame_num + overlap_latent, base_latent)
        pipe.transformer.overlap = True
    else:
        pipe.transformer.overlap = False
        base_num_frames_iter = base_latent

    latents = [
        pipe.prepare_latents(
            [16, base_num_frames_iter, latent_height, latent_width],
            dtype=pipe.transformer.dtype,
            device=prompt_device,
            generator=generator,
        )
    ]
    if prefix_video is not None:
        latents[0][:, :prefix_latent_len] = prefix_video[0].to(pipe.transformer.dtype)
    return latents, prefix_latent_len, base_num_frames_iter


def build_segment_runtime(
    *,
    pipe,
    base_num_frames_iter: int,
    init_timesteps: torch.Tensor,
    ar_step: int,
    prefix_latent_len: int,
    causal_block_size: int,
    num_inference_steps: int,
    prompt_device: torch.device,
    shift: float,
) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]], List[Any], Dict[int, float], Dict[int, float]]:
    step_matrix, _, step_update_mask, valid_interval = pipe.generate_timestep_matrix(
        base_num_frames_iter,
        init_timesteps,
        base_num_frames_iter,
        ar_step,
        prefix_latent_len,
        causal_block_size,
    )
    sample_schedulers = []
    for _ in range(base_num_frames_iter):
        ss = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
        ss.set_timesteps(num_inference_steps, device=prompt_device, shift=shift)
        sample_schedulers.append(ss)
    pre_map, post_map = timestep_sigma_maps(sample_schedulers[0])
    return step_matrix, step_update_mask, valid_interval, sample_schedulers, pre_map, post_map


def append_decoded_output_video(
    pipe,
    *,
    latents: List[torch.Tensor],
    output_video: Optional[torch.Tensor],
    overlap_history: int,
) -> torch.Tensor:
    x0 = latents[0].unsqueeze(0)
    videos = [pipe.vae.decode(x0)[0]]
    if output_video is None:
        updated = videos[0].clamp(-1, 1).cpu()
    else:
        updated = torch.cat([output_video, videos[0][:, overlap_history:].clamp(-1, 1).cpu()], 1)
    del x0, videos
    return updated


def run_dense_video_logged(
    *,
    pipe,
    prompt: str,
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
    log_phase: str,
    log_fields: Dict[str, Any],
) -> Tuple[np.ndarray, float]:
    log_event(f"{log_phase}_START", **log_fields)
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        video, elapsed = dense_longvideo_video(
            pipe,
            prompt=prompt,
            height=height,
            width=width,
            num_frames=num_frames,
            base_num_frames=base_num_frames,
            overlap_history=overlap_history,
            addnoise_condition=addnoise_condition,
            ar_step=ar_step,
            causal_block_size=causal_block_size,
            num_inference_steps=num_inference_steps,
            shift=shift,
            guidance_scale=guidance_scale,
            fps=fps,
            seed=seed,
            label=log_phase.lower(),
            verbose=False,
        )
    log_event(f"{log_phase}_DONE", elapsed_sec=f"{elapsed:.3f}", **log_fields)
    return video, elapsed


def collect_rowgraph_edge_stats_one_prompt(
    pipe,
    *,
    prompt: str,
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
    k_candidates: Sequence[int],
    max_jump: int,
    start_output_video: Optional[torch.Tensor] = None,
    start_seg_idx: int = 0,
    max_segments: Optional[int] = None,
    log_prefix: str = "EDGE",
    log_fields: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, np.ndarray]]:
    set_seed(seed)
    latent_height = height // 8
    latent_width = width // 8
    latent_length = (num_frames - 1) // 4 + 1
    base_latent = (base_num_frames - 1) // 4 + 1
    overlap_latent = (overlap_history - 1) // 4 + 1
    args_obj = make_runtime_args(use_kvrange=False, use_compress=False, kvrange=0, budget_block=0, nooptimize=False)
    prompt_embeds, negative_prompt_embeds, fps_embeds = _prepare_text(pipe, prompt, NEGATIVE_PROMPT, guidance_scale, fps)
    pipe.scheduler.set_timesteps(num_inference_steps, device=prompt_embeds.device, shift=shift)
    init_timesteps = pipe.scheduler.timesteps
    _reset_segment_state(pipe, base_num_frames_latent=base_latent, overlap_history_frames=overlap_latent, causal_block_size=causal_block_size, num_inference_steps=num_inference_steps, args=args_obj)
    n_iter = 1 + (latent_length - base_latent - 1) // (base_latent - overlap_latent) + 1
    output_video = start_output_video
    gen = torch.Generator(device='cuda').manual_seed(seed)
    seg_stats_all: List[Dict[str, np.ndarray]] = []
    end_seg_idx = n_iter if max_segments is None else min(n_iter, start_seg_idx + max_segments)
    fields = dict(log_fields or {})
    fields.setdefault("prompt", prompt[:32])

    with torch.cuda.amp.autocast(dtype=pipe.transformer.dtype), torch.no_grad():
        for seg_idx in range(start_seg_idx, end_seg_idx):
            _reset_per_iter_state(pipe, args=args_obj)
            latents, prefix_latent_len, base_num_frames_iter = prepare_segment_iteration(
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
            step_matrix, step_update_mask, valid_interval, sample_schedulers, pre_map, post_map = build_segment_runtime(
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

            z_trace: List[torch.Tensor] = []
            v_trace: List[torch.Tensor] = []
            sig_pre_trace: List[float] = []
            pipe.transformer.to(pipe.device)
            log_event(f"{log_prefix}_SEG_START", seg=seg_idx + 1, rows=step_matrix.shape[0], conditioned=output_video is not None, **fields)
            for row_idx, timestep_i in enumerate(progress_iter(step_matrix, desc=f'{log_prefix.lower()}-seg{seg_idx+1}')):
                update_mask_i = step_update_mask[row_idx]
                vs, ve = valid_interval[row_idx]
                timestep = timestep_i[None, vs:ve].clone()
                latent_model_input = [latents[0][:, vs:ve, :, :].clone()]
                if addnoise_condition > 0 and vs < prefix_latent_len:
                    noise_factor = 0.001 * addnoise_condition
                    latent_model_input[0][:, vs:prefix_latent_len] = latent_model_input[0][:, vs:prefix_latent_len] * (1.0 - noise_factor) + torch.randn_like(latent_model_input[0][:, vs:prefix_latent_len]) * noise_factor
                    timestep[:, vs:prefix_latent_len] = addnoise_condition
                rep_t = row_rep_timestep(timestep, update_mask_i, vs, ve, row_idx=row_idx, seg_idx=seg_idx)
                z_trace.append(latents[0].detach().clone().to('cpu', dtype=torch.bfloat16))
                sig_pre_trace.append(pre_map[rep_t])
                if not pipe.do_classifier_free_guidance:
                    v_pred = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep, context=prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i)[0]
                else:
                    v_cond = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep, context=prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i)[0]
                    v_uncond = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep, context=negative_prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i)[0]
                    v_pred = v_uncond + guidance_scale * (v_cond - v_uncond)
                v_trace.append(v_pred.detach().clone().to('cpu', dtype=torch.bfloat16))
                for idx in range(vs, ve):
                    if update_mask_i[idx].item():
                        latents[0][:, idx] = sample_schedulers[idx].step(v_pred[:, idx-vs], timestep_i[idx], latents[0][:, idx], return_dict=False, generator=gen)[0]
            last_vs, last_ve = valid_interval[-1]
            last_timestep = step_matrix[-1][None, last_vs:last_ve].clone()
            last_rep_t = row_rep_timestep(last_timestep, step_update_mask[-1], last_vs, last_ve, row_idx=step_matrix.shape[0] - 1, seg_idx=seg_idx)
            sigmas_state = sig_pre_trace + [post_map[last_rep_t]]
            z_trace.append(latents[0].detach().clone().to('cpu', dtype=torch.bfloat16))
            seg_stats = compute_triplet_edge_stats_from_trace(z_trace, v_trace, sigmas_state, k_candidates=k_candidates, max_jump=max_jump, device='cuda')
            seg_stats_all.append(seg_stats)
            output_video = append_decoded_output_video(
                pipe,
                latents=latents,
                output_video=output_video,
                overlap_history=overlap_history,
            )
            log_event(
                f"{log_prefix}_SEG_DONE",
                seg=seg_idx + 1,
                edge_count=int(seg_stats["edge_keys"].shape[0]),
                src_max=(int(seg_stats["edge_keys"][:, 1].max()) if seg_stats["edge_keys"].size else -1),
                dst_max=(int(seg_stats["edge_keys"][:, 2].max()) if seg_stats["edge_keys"].size else -1),
                **fields,
            )
            del latents, sample_schedulers, z_trace, v_trace
            gc.collect(); torch.cuda.empty_cache()
    return seg_stats_all


def row_should_calc_segment(row_idx: int, nodes: Sequence[int]) -> bool:
    return row_idx in set(int(n) for n in nodes[:-1])


def run_rowgraph_longvideo_segments(
    pipe,
    *,
    prompt: str,
    seg_nodes: Sequence[Sequence[int]],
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
    stop_after_seg: Optional[int] = None,
    start_output_video: Optional[torch.Tensor] = None,
    start_seg_idx: int = 0,
    return_internal_output: bool = False,
    log_prefix: str = "ROWPATH",
    log_fields: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, float]:
    set_seed(seed)
    latent_height = height // 8
    latent_width = width // 8
    latent_length = (num_frames - 1) // 4 + 1
    base_latent = (base_num_frames - 1) // 4 + 1
    overlap_latent = (overlap_history - 1) // 4 + 1
    args_obj = make_runtime_args(use_kvrange=False, use_compress=False, kvrange=0, budget_block=0, nooptimize=False)
    prompt_embeds, negative_prompt_embeds, fps_embeds = _prepare_text(pipe, prompt, NEGATIVE_PROMPT, guidance_scale, fps)
    pipe.scheduler.set_timesteps(num_inference_steps, device=prompt_embeds.device, shift=shift)
    init_timesteps = pipe.scheduler.timesteps
    _reset_segment_state(pipe, base_num_frames_latent=base_latent, overlap_history_frames=overlap_latent, causal_block_size=causal_block_size, num_inference_steps=num_inference_steps, args=args_obj)
    output_video = start_output_video
    n_iter = 1 + (latent_length - base_latent - 1) // (base_latent - overlap_latent) + 1
    gen = torch.Generator(device='cuda').manual_seed(seed)
    t0 = time.time()
    fields = dict(log_fields or {})
    fields.setdefault("prompt", prompt[:32])
    log_event(f"{log_prefix}_START", **fields)
    with torch.cuda.amp.autocast(dtype=pipe.transformer.dtype), torch.no_grad():
        end_seg_idx = n_iter if stop_after_seg is None else min(n_iter, stop_after_seg)
        for seg_idx in range(start_seg_idx, end_seg_idx):
            if seg_idx >= len(seg_nodes):
                raise RuntimeError(f'seg_nodes length {len(seg_nodes)} is insufficient for seg_idx={seg_idx}')
            if stop_after_seg is not None and seg_idx >= stop_after_seg:
                break
            nodes = list(seg_nodes[seg_idx])
            _reset_per_iter_state(pipe, args=args_obj)
            latents, prefix_latent_len, base_num_frames_iter = prepare_segment_iteration(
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
            step_matrix, step_update_mask, valid_interval, sample_schedulers, pre_map, post_map = build_segment_runtime(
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
            pipe.transformer.to(pipe.device)
            log_dict = {'v': [], 'latents_pre': [], 'latents': [], 'sigmas_pre': [], 'sigmas': [], 'timesteps': []}
            row_count = step_matrix.shape[0]
            edge_order = build_edge_order_from_nodes(row_count, nodes)
            log_event(f"{log_prefix}_SEG_START", seg=seg_idx + 1, rows=row_count, **fields)
            for row_idx, timestep_i in enumerate(progress_iter(step_matrix, desc=f'{log_prefix.lower()}-seg{seg_idx+1}')):
                update_mask_i = step_update_mask[row_idx]
                vs, ve = valid_interval[row_idx]
                timestep = timestep_i[None, vs:ve].clone()
                latent_model_input = [latents[0][:, vs:ve, :, :].clone()]
                if addnoise_condition > 0 and vs < prefix_latent_len:
                    noise_factor = 0.001 * addnoise_condition
                    latent_model_input[0][:, vs:prefix_latent_len] = latent_model_input[0][:, vs:prefix_latent_len] * (1.0 - noise_factor) + torch.randn_like(latent_model_input[0][:, vs:prefix_latent_len]) * noise_factor
                    timestep[:, vs:prefix_latent_len] = addnoise_condition
                rep_t = row_rep_timestep(timestep, update_mask_i, vs, ve, row_idx=row_idx, seg_idx=seg_idx)
                rep_sigma_pre = pre_map[rep_t]
                rep_sigma_post = post_map[rep_t]
                should_calc = row_should_calc_segment(row_idx, nodes)
                if should_calc:
                    if not pipe.do_classifier_free_guidance:
                        noise_pred = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep, context=prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i)[0]
                    else:
                        noise_pred_cond = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep, context=prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i)[0]
                        noise_pred_uncond = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep, context=negative_prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i)[0]
                        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
                else:
                    if len(log_dict['v']) == 0:
                        raise RuntimeError(f'row {row_idx} skipped before any calculated step')
                    gap = edge_order[max(0, row_idx - 1)] if row_idx > 0 else 1
                    jvp_cur_step = compute_current_jvp(log_dict, log_dict['v'], steps=gap).squeeze(0)
                    target_device = latents[0].device
                    target_dtype = latents[0].dtype
                    jvp_pred = jvp_cur_step.to(device=target_device, dtype=target_dtype)
                    s_start = torch.tensor(rep_sigma_pre, device=target_device, dtype=target_dtype)
                    s_end = torch.tensor(rep_sigma_post, device=target_device, dtype=target_dtype)
                    denom_b = s_end - s_start
                    while denom_b.dim() < log_dict['latents_pre'][-1].dim():
                        denom_b = denom_b.unsqueeze(-1)
                    denom_b = denom_b.to(device=target_device, dtype=target_dtype)
                    prev_v = log_dict['v'][-1].to(device=target_device, dtype=target_dtype)
                    noise_pred = prev_v - jvp_pred * denom_b
                log_dict['latents_pre'].append(latents[0].detach().to(torch.float32).cpu())
                log_dict['timesteps'].append(torch.tensor(rep_t, dtype=torch.float32))
                log_dict['sigmas_pre'].append(torch.tensor(rep_sigma_pre, dtype=torch.float32))
                log_dict['sigmas'].append(torch.tensor(rep_sigma_post, dtype=torch.float32))
                log_dict['v'].append(noise_pred.detach().to(torch.float32).cpu())
                for idx in range(vs, ve):
                    if update_mask_i[idx].item():
                        latents[0][:, idx] = sample_schedulers[idx].step(noise_pred[:, idx-vs], timestep_i[idx], latents[0][:, idx], return_dict=False, generator=gen)[0]
                log_dict['latents'].append(latents[0].detach().to(torch.float32).cpu())
            output_video = append_decoded_output_video(
                pipe,
                latents=latents,
                output_video=output_video,
                overlap_history=overlap_history,
            )
            log_event(f"{log_prefix}_SEG_DONE", seg=seg_idx + 1, should_calc_count=len(nodes) - 1, elapsed_rows=row_count, **fields)
            del latents, sample_schedulers, log_dict
            gc.collect(); torch.cuda.empty_cache()
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    log_event(f"{log_prefix}_DONE", elapsed_sec=f"{elapsed:.3f}", **fields)
    if return_internal_output:
        return output_video, elapsed
    output_video_np = [(output_video / 2 + 0.5).clamp(0, 1)]
    output_video_np = [video.permute(1,2,3,0) * 255 for video in output_video_np]
    output_video_np = [video.cpu().numpy().astype(np.uint8) for video in output_video_np]
    return output_video_np[0], elapsed


def rowgraph_longvideo_video_copy_exact(
    pipe,
    *,
    prompt: str,
    seg_nodes: Sequence[Sequence[int]],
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
    log_prefix: str = "ROWPATH",
    log_fields: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, float]:
    return run_rowgraph_longvideo_segments(
        pipe,
        prompt=prompt,
        seg_nodes=seg_nodes,
        height=height,
        width=width,
        num_frames=num_frames,
        base_num_frames=base_num_frames,
        overlap_history=overlap_history,
        addnoise_condition=addnoise_condition,
        ar_step=ar_step,
        causal_block_size=causal_block_size,
        num_inference_steps=num_inference_steps,
        shift=shift,
        guidance_scale=guidance_scale,
        fps=fps,
        seed=seed,
        log_prefix=log_prefix,
        log_fields=log_fields,
    )


def load_seg_stats(edge_dir: Path, seg_idx: int) -> List[Dict[str, Any]]:
    files = sorted(edge_dir.glob(f'prompt_*_seg{seg_idx}_edges.npz'))
    out=[]
    for f in files:
        d=np.load(f, allow_pickle=True)
        out.append({k:d[k] for k in d.files})
    return out


def load_conditioned_seg2_stats(edge_dir: Path, seg1_path_id: int) -> List[Dict[str, Any]]:
    cond_dir = edge_dir / f'seg1_path_{seg1_path_id:03d}'
    files = sorted(cond_dir.glob('prompt_*_seg2_edges.npz'))
    out = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        out.append({k: d[k] for k in d.files})
    return out


def collect_seg1_edge_stats(
    *,
    edge_dir: Path,
    prompts: Sequence[str],
    calib_ids: Sequence[int],
    model_id: str,
    offload: bool,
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
    k_candidates: Sequence[int],
    max_jump: int,
) -> None:
    for pid in calib_ids:
        p1 = edge_dir / f'prompt_{pid:04d}_seg1_edges.npz'
        if p1.exists():
            continue
        pipe = init_copy_exact_pipe(model_id, offload=offload)
        seg_stats = collect_rowgraph_edge_stats_one_prompt(
            pipe,
            prompt=prompts[pid],
            height=height,
            width=width,
            num_frames=num_frames,
            base_num_frames=base_num_frames,
            overlap_history=overlap_history,
            addnoise_condition=addnoise_condition,
            ar_step=ar_step,
            causal_block_size=causal_block_size,
            num_inference_steps=num_inference_steps,
            shift=shift,
            guidance_scale=guidance_scale,
            fps=fps,
            seed=seed,
            k_candidates=k_candidates,
            max_jump=max_jump,
            max_segments=1,
            log_prefix="EDGE_SEG1",
            log_fields={"prompt_id": f"{pid:04d}"},
        )
        write_npz(p1, seg_stats[0])
        del pipe, seg_stats
        gc.collect(); torch.cuda.empty_cache()


def collect_conditioned_seg2_stats_for_path(
    *,
    edge_dir: Path,
    seg1_path_id: int,
    seg1_nodes: Sequence[int],
    prompts: Sequence[str],
    calib_ids: Sequence[int],
    model_id: str,
    offload: bool,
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
    k_candidates: Sequence[int],
    max_jump: int,
) -> Path:
    cond_dir = edge_dir / f'seg1_path_{seg1_path_id:03d}'
    cond_dir.mkdir(parents=True, exist_ok=True)
    for pid in calib_ids:
        p2 = cond_dir / f'prompt_{pid:04d}_seg2_edges.npz'
        if p2.exists():
            continue
        pipe = init_copy_exact_pipe(model_id, offload=offload)
        prefix_output, _ = run_rowgraph_longvideo_segments(
            pipe,
            prompt=prompts[pid],
            seg_nodes=[list(seg1_nodes)],
            height=height,
            width=width,
            num_frames=num_frames,
            base_num_frames=base_num_frames,
            overlap_history=overlap_history,
            addnoise_condition=addnoise_condition,
            ar_step=ar_step,
            causal_block_size=causal_block_size,
            num_inference_steps=num_inference_steps,
            shift=shift,
            guidance_scale=guidance_scale,
            fps=fps,
            seed=seed,
            stop_after_seg=1,
            return_internal_output=True,
            log_prefix="PREFIX_SEG1",
            log_fields={"prompt_id": f"{pid:04d}", "seg1_path_id": seg1_path_id},
        )
        seg2_stats = collect_rowgraph_edge_stats_one_prompt(
            pipe,
            prompt=prompts[pid],
            height=height,
            width=width,
            num_frames=num_frames,
            base_num_frames=base_num_frames,
            overlap_history=overlap_history,
            addnoise_condition=addnoise_condition,
            ar_step=ar_step,
            causal_block_size=causal_block_size,
            num_inference_steps=num_inference_steps,
            shift=shift,
            guidance_scale=guidance_scale,
            fps=fps,
            seed=seed,
            k_candidates=k_candidates,
            max_jump=max_jump,
            start_output_video=prefix_output,
            start_seg_idx=1,
            max_segments=1,
            log_prefix="EDGE_SEG2_COND",
            log_fields={"prompt_id": f"{pid:04d}", "seg1_path_id": seg1_path_id},
        )
        write_npz(p2, seg2_stats[0])
        del pipe, prefix_output, seg2_stats
        gc.collect(); torch.cuda.empty_cache()
    return cond_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_id', default='models/SkyReels-V2-DF-1.3B-540P')
    ap.add_argument('--prompt_file', default=str(Path(__file__).resolve().parents[1] / 'data' / 'calibration_prompts.txt'))
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--calib_ids', default='0,1')
    ap.add_argument('--holdout_ids', default='3,4')
    ap.add_argument('--resolution', choices=['540P','720P'], default='540P')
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
    ap.add_argument('--k_candidates', default='1,2,4,5')
    ap.add_argument('--max_jump', type=int, default=8)
    ap.add_argument('--seg1_budget', type=int, default=28)
    ap.add_argument('--seg2_budget', type=int, default=26)
    ap.add_argument('--top_m_seg', type=int, default=2)
    ap.add_argument('--skip_holdout', action='store_true')
    args = ap.parse_args()

    outdir=Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    edge_dir=outdir/'edge_stats_rowgraph'; edge_dir.mkdir(parents=True, exist_ok=True)
    write_json(outdir/'run_meta.json', vars(args))
    prompts=read_prompts(args.prompt_file)
    calib_ids=[int(x) for x in args.calib_ids.split(',') if x.strip()]
    holdout_ids=[int(x) for x in args.holdout_ids.split(',') if x.strip()]
    height,width=get_resolution(args.resolution)
    k_candidates=parse_int_list(args.k_candidates)

    log_event("RUN_START", outdir=outdir, calib_ids=",".join(map(str, calib_ids)), holdout_ids=",".join(map(str, holdout_ids)), skip_holdout=args.skip_holdout)

    collect_seg1_edge_stats(
        edge_dir=edge_dir,
        prompts=prompts,
        calib_ids=calib_ids,
        model_id=args.model_id,
        offload=args.offload,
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
        k_candidates=k_candidates,
        max_jump=args.max_jump,
    )

    seg1_stats = load_seg_stats(edge_dir, 1)
    graph1 = aggregate_edge_stats(seg1_stats, robust_stat='p90', lambda_sigma=0.5)
    cand1 = top_m_dp_paths(graph1, num_steps=70, budget=args.seg1_budget, warmup=3, M=args.top_m_seg, transition_T=None, lam=0.0)
    for i,c in enumerate(cand1):
        c['path_id'] = i
    write_json(outdir/'seg1_candidate_paths.json', {'candidate_paths': cand1})
    if not cand1:
        raise RuntimeError('No seg1 candidate paths found.')

    conditioned_seg2_records = []
    combos = []
    cid = 0
    for c1 in cand1:
        seg1_path_id = int(c1['path_id'])
        cond_dir = collect_conditioned_seg2_stats_for_path(
            edge_dir=edge_dir,
            seg1_path_id=seg1_path_id,
            seg1_nodes=c1['nodes'],
            prompts=prompts,
            calib_ids=calib_ids,
            model_id=args.model_id,
            offload=args.offload,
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
            k_candidates=k_candidates,
            max_jump=args.max_jump,
        )
        seg2_stats = load_conditioned_seg2_stats(edge_dir, seg1_path_id)
        graph2 = aggregate_edge_stats(seg2_stats, robust_stat='p90', lambda_sigma=0.5)
        cand2 = top_m_dp_paths(graph2, num_steps=65, budget=args.seg2_budget, warmup=3, M=args.top_m_seg, transition_T=None, lam=0.0)
        for i,c2 in enumerate(cand2):
            c2['path_id'] = i
        conditioned_seg2_records.append({
            'seg1_path_id': seg1_path_id,
            'seg1_nodes': c1['nodes'],
            'seg2_edge_dir': str(cond_dir),
            'candidate_paths': cand2,
        })
        log_event("SEG2_CONDITIONED_CANDIDATES", seg1_path_id=seg1_path_id, count=len(cand2))
        for c2 in cand2:
            combos.append({
                'combo_id': cid,
                'seg1_path_id': seg1_path_id,
                'seg2_path_id': c2['path_id'],
                'seg1_nodes': c1['nodes'],
                'seg2_nodes': c2['nodes'],
            })
            cid += 1

    write_json(outdir/'seg2_candidate_paths.json', {'conditioned_candidates': conditioned_seg2_records})
    if not combos:
        raise RuntimeError('No conditioned seg1/seg2 combos found.')
    write_json(outdir/'combo_paths.json', {'combos': combos})

    device=torch.device('cuda')
    lpips_fn=lpips.LPIPS(net='alex').to(device).eval()
    calib_rows=[]
    for pid in calib_ids:
        prompt=prompts[pid]
        pdir=outdir/f'calib_prompt_{pid:04d}'
        pipe_dense=init_copy_exact_pipe(args.model_id, offload=args.offload)
        dense_video,dense_t=run_dense_video_logged(
            pipe=pipe_dense,
            prompt=prompt,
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
            log_phase="CALIB_DENSE",
            log_fields={"prompt_id": f"{pid:04d}"},
        )
        dense_path=pdir/'dense.mp4'; save_video(dense_path,dense_video,args.fps); dense_rgb=load_video_rgb(dense_path)
        del pipe_dense, dense_video
        gc.collect(); torch.cuda.empty_cache()
        for combo in combos:
            pipe=init_copy_exact_pipe(args.model_id, offload=args.offload)
            video,elapsed=rowgraph_longvideo_video_copy_exact(
                pipe,
                prompt=prompt,
                seg_nodes=[combo['seg1_nodes'], combo['seg2_nodes']],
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
                log_prefix="CALIB_ROWPATH",
                log_fields={"prompt_id": f"{pid:04d}", "combo_id": combo['combo_id'], "seg1_path_id": combo['seg1_path_id'], "seg2_path_id": combo['seg2_path_id']},
            )
            vpath=pdir/f'combo_{combo["combo_id"]}.mp4'; save_video(vpath, video, args.fps); rgb=load_video_rgb(vpath)
            metrics=compute_metrics_from_arrays(dense_rgb, rgb, lpips_fn, device)
            row={'prompt_index': pid, 'combo_id': combo['combo_id'], 'seg1_path_id': combo['seg1_path_id'], 'seg2_path_id': combo['seg2_path_id'], 'seg1_nodes': json.dumps(combo['seg1_nodes']), 'seg2_nodes': json.dumps(combo['seg2_nodes']), 'elapsed_sec': float(elapsed), **metrics}
            calib_rows.append(row)
            write_csv(calib_rows, outdir/'calibration_rows.csv')
            log_event("CALIB_METRICS", prompt_id=f"{pid:04d}", combo_id=combo['combo_id'], lpips=f"{metrics['lpips_mean']:.6f}", psnr=f"{metrics['psnr_mean']:.6f}", ssim=f"{metrics['ssim_mean']:.6f}", elapsed_sec=f"{elapsed:.3f}")
            del pipe, video, rgb
            gc.collect(); torch.cuda.empty_cache()
        del dense_rgb
        gc.collect(); torch.cuda.empty_cache()
    rank=mean_rank_rows(calib_rows)
    write_csv(rank, outdir/'calibration_summary.csv')
    best=rank[0]
    best_combo = next(c for c in combos if c['combo_id']==best['combo_id'])
    write_json(outdir/'rowgraph_idead_path.json', {'best_combo': best_combo, 'ranking': rank})
    log_event("CALIB_BEST", combo_id=best_combo['combo_id'], seg1_path_id=best_combo['seg1_path_id'], seg2_path_id=best_combo['seg2_path_id'])

    hold_rows=[]
    if not args.skip_holdout:
        for pid in holdout_ids:
            prompt=prompts[pid]
            pdir=outdir/f'holdout_prompt_{pid:04d}'
            pipe_dense=init_copy_exact_pipe(args.model_id, offload=args.offload)
            dense_video,dense_t=run_dense_video_logged(
                pipe=pipe_dense,
                prompt=prompt,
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
                log_phase="HOLDOUT_DENSE",
                log_fields={"prompt_id": f"{pid:04d}"},
            )
            dense_path=pdir/'dense.mp4'; save_video(dense_path,dense_video,args.fps); dense_rgb=load_video_rgb(dense_path)
            del pipe_dense, dense_video
            gc.collect(); torch.cuda.empty_cache()
            pipe=init_copy_exact_pipe(args.model_id, offload=args.offload)
            video,elapsed=rowgraph_longvideo_video_copy_exact(
                pipe,
                prompt=prompt,
                seg_nodes=[best_combo['seg1_nodes'], best_combo['seg2_nodes']],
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
                log_prefix="HOLDOUT_ROWPATH",
                log_fields={"prompt_id": f"{pid:04d}", "best_combo_id": best_combo['combo_id']},
            )
            vpath=pdir/'rowgraph_idead.mp4'; save_video(vpath, video, args.fps); rgb=load_video_rgb(vpath)
            metrics=compute_metrics_from_arrays(dense_rgb, rgb, lpips_fn, device)
            row={'prompt_index': pid, 'mode':'rowgraph_idead', 'elapsed_sec': float(elapsed), **metrics}
            hold_rows.append(row)
            write_csv(hold_rows, outdir/'holdout_rows.csv')
            log_event("HOLDOUT_METRICS", prompt_id=f"{pid:04d}", lpips=f"{metrics['lpips_mean']:.6f}", psnr=f"{metrics['psnr_mean']:.6f}", ssim=f"{metrics['ssim_mean']:.6f}", elapsed_sec=f"{elapsed:.3f}")
            del pipe, video, rgb, dense_rgb
            gc.collect(); torch.cuda.empty_cache()
    write_json(outdir/'summary.json', {'best_combo': best_combo, 'ranking': rank, 'holdout_rows': hold_rows, 'skip_holdout': args.skip_holdout})
    print(json.dumps({'best_combo': best_combo, 'holdout_rows': hold_rows, 'skip_holdout': args.skip_holdout}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
