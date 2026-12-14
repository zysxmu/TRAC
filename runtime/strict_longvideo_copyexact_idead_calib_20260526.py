#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import json
import time
import importlib.metadata as _importlib_metadata
import sys
from collections import defaultdict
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

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
for p in [ROOT_DIR, THIS_DIR, THIS_DIR / 'ideaE_transition_penalty_validation_20260508', THIS_DIR / 'official_style_impl']:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from calibrate_skyreels import NEGATIVE_PROMPT, get_resolution, read_prompts, set_seed
from meancache_core import (
    compute_triplet_edge_stats_from_trace,
    load_edge_stats_dir,
    aggregate_edge_stats,
    solve_schedule_dp,
    parse_int_list,
)
from ideaE_transition_penalty_validation_20260508.transition_penalty_validation import top_m_dp_paths
from official_style_impl.official_style_meancache import compute_current_jvp, build_edge_order_from_nodes
from official_longvideo_copy_exact import init_copy_exact_pipe, make_runtime_args
from skyreels_v2_infer.scheduler.fm_solvers_unipc import FlowUniPCMultistepScheduler


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def save_video(path: Path, video: np.ndarray, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(path), video, fps=fps, quality=8, output_params=['-loglevel', 'error'])


def load_video_rgb(path: Path) -> np.ndarray:
    reader = imageio.get_reader(str(path))
    frames = [np.asarray(frame, dtype=np.uint8) for frame in reader]
    reader.close()
    if not frames:
        raise RuntimeError(f'Failed to load frames from {path}')
    return np.stack(frames, axis=0)


def align_videos(ref: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    t = min(ref.shape[0], test.shape[0])
    if ref.shape[1:] != test.shape[1:]:
        raise ValueError(f'shape mismatch {ref.shape} vs {test.shape}')
    return ref[:t], test[:t]


def compute_metrics_from_arrays(ref_rgb: np.ndarray, test_rgb: np.ndarray, lpips_fn: torch.nn.Module, device: torch.device) -> Dict[str, float]:
    ref_rgb, test_rgb = align_videos(ref_rgb, test_rgb)
    psnr_vals, ssim_vals, lpips_vals = [], [], []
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
    return {'psnr_mean': float(np.mean(psnr_vals)), 'ssim_mean': float(np.mean(ssim_vals)), 'lpips_mean': float(np.mean(lpips_vals))}


def mean_rank_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_path: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_path[int(r['path_id'])].append(r)
    out = []
    for pid, vals in by_path.items():
        out.append({
            'path_id': int(pid),
            'nodes': vals[0]['nodes'],
            'mean_psnr': float(np.mean([v['psnr_mean'] for v in vals])),
            'mean_ssim': float(np.mean([v['ssim_mean'] for v in vals])),
            'mean_lpips': float(np.mean([v['lpips_mean'] for v in vals])),
            'mean_elapsed_sec': float(np.mean([v['elapsed_sec'] for v in vals])),
        })
    out.sort(key=lambda r: (r['mean_lpips'], -r['mean_psnr'], -r['mean_ssim'], r['path_id']))
    return out


def dense_longvideo_video(pipe, *, prompt: str, height: int, width: int, num_frames: int, base_num_frames: int, overlap_history: int, addnoise_condition: int, ar_step: int, causal_block_size: int, num_inference_steps: int, shift: float, guidance_scale: float, fps: int, seed: int, label: str = "dense", verbose: bool = True) -> Tuple[np.ndarray, float]:
    set_seed(seed)
    args_obj = make_runtime_args(use_kvrange=False, use_compress=False, kvrange=0, budget_block=0, nooptimize=False)
    kwargs = dict(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        image=None,
        end_image=None,
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        shift=shift,
        guidance_scale=guidance_scale,
        generator=torch.Generator(device='cuda').manual_seed(seed),
        overlap_history=overlap_history,
        addnoise_condition=addnoise_condition,
        base_num_frames=base_num_frames,
        ar_step=ar_step,
        causal_block_size=causal_block_size,
        fps=fps,
        args=args_obj,
    )
    torch.cuda.empty_cache(); gc.collect(); torch.cuda.synchronize()
    t0 = time.time()
    if verbose:
        print(f"[{label}] START prompt={prompt[:40]!r}")
    with torch.cuda.amp.autocast(dtype=pipe.transformer.dtype), torch.no_grad():
        video = pipe(**kwargs)[0]
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    if verbose:
        print(f"[{label}] END prompt={prompt[:40]!r} total_elapsed_sec={elapsed:.3f}")
    return video, elapsed


def _prepare_text(pipe, prompt: str, negative_prompt: str, guidance_scale: float, fps: int):
    pipe._guidance_scale = guidance_scale
    pipe.text_encoder.to(pipe.device)
    prompt_embeds = pipe.text_encoder.encode(prompt).to(pipe.transformer.dtype)
    negative_prompt_embeds = pipe.text_encoder.encode(negative_prompt).to(pipe.transformer.dtype) if pipe.do_classifier_free_guidance else None
    if pipe.offload:
        pipe.text_encoder.cpu(); torch.cuda.empty_cache()
    fps_embeds = [0 if i == 16 else 1 for i in [fps] * prompt_embeds.shape[0]]
    return prompt_embeds, negative_prompt_embeds, fps_embeds


def _reset_segment_state(pipe, *, base_num_frames_latent: int, overlap_history_frames: int, causal_block_size: int, num_inference_steps: int, args) -> None:
    pipe.transformer.overlap_frames = overlap_history_frames
    pipe.transformer.group_size = causal_block_size
    pipe.transformer.num_groups = base_num_frames_latent // causal_block_size
    if hasattr(pipe.transformer, 'kv_cluster'):
        pipe.transformer.kv_cluster.kvrange = args.kvrange
        pipe.transformer.kv_cluster.budget_block = args.budget_block
    pipe.transformer.inference_steps = num_inference_steps


def _reset_per_iter_state(pipe, *, args) -> None:
    pipe.transformer.clear_teacache()
    if hasattr(pipe.transformer, 'kv_cluster'):
        pipe.transformer.kv_cluster.clean_chunk_idx_even = []
        pipe.transformer.kv_cluster.clean_chunk_idx_odd = []
    pipe.transformer.optimize = not getattr(args, 'nooptimize', False)
    pipe.transformer.accumulated_rel_l1_distance_even = [0.0] * pipe.transformer.num_groups
    pipe.transformer.accumulated_rel_l1_distance_odd = [0.0] * pipe.transformer.num_groups
    pipe.transformer.previous_e0_even = [None] * pipe.transformer.num_groups
    pipe.transformer.previous_e0_odd = [None] * pipe.transformer.num_groups
    pipe.transformer.previous_residual_even = [None] * pipe.transformer.num_groups
    pipe.transformer.previous_residual_odd = [None] * pipe.transformer.num_groups
    pipe.transformer.cnt_even = [0] * pipe.transformer.num_groups
    pipe.transformer.cnt_odd = [0] * pipe.transformer.num_groups
    pipe.transformer.cnt = 0
    pipe.transformer.skip_even = [[] for _ in range(pipe.transformer.num_groups)]
    pipe.transformer.skip_odd = [[] for _ in range(pipe.transformer.num_groups)]


def _concat_stats(stats_list: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    keys = stats_list[0].keys()
    for k in keys:
        out[k] = np.concatenate([st[k] for st in stats_list], axis=0)
    return out


def collect_longvideo_edge_stats_one_prompt(pipe, *, prompt: str, height: int, width: int, num_frames: int, base_num_frames: int, overlap_history: int, addnoise_condition: int, ar_step: int, causal_block_size: int, num_inference_steps: int, shift: float, guidance_scale: float, fps: int, seed: int, k_candidates: Sequence[int], max_jump: int, offload: bool) -> Dict[str, np.ndarray]:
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
    if hasattr(pipe.transformer, 'kv_cluster') and hasattr(pipe.transformer.kv_cluster, 'budget'):
        pipe.transformer.kv_cluster.budget = int(args_obj.budget_block * causal_block_size * latent_height * latent_width / 4.0)
    n_iter = 1 + (latent_length - base_latent - 1) // (base_latent - overlap_latent) + 1
    output_video = None
    gen = torch.Generator(device='cuda').manual_seed(seed)
    segment_stats: List[Dict[str, np.ndarray]] = []

    with torch.cuda.amp.autocast(dtype=pipe.transformer.dtype), torch.no_grad():
        for seg_idx in range(n_iter):
            seg_t0 = time.time()
            _reset_per_iter_state(pipe, args=args_obj)
            prefix_video = None
            prefix_latent_len = 0
            if output_video is not None:
                prefix_video = output_video[:, -overlap_history:].to(prompt_embeds.device)
                prefix_video = [pipe.vae.encode(prefix_video.unsqueeze(0))[0]]
                if prefix_video[0].shape[1] % causal_block_size != 0:
                    truncate_len = prefix_video[0].shape[1] % causal_block_size
                    prefix_video[0] = prefix_video[0][:, : prefix_video[0].shape[1] - truncate_len]
                prefix_latent_len = prefix_video[0].shape[1]
                finished_frame_num = seg_idx * (base_latent - overlap_latent) + overlap_latent
                left_frame_num = latent_length - finished_frame_num
                base_num_frames_iter = min(left_frame_num + overlap_latent, base_latent)
                if ar_step > 0 and pipe.transformer.enable_teacache:
                    num_steps = num_inference_steps + ((base_num_frames_iter - overlap_latent) // causal_block_size - 1) * ar_step
                    pipe.transformer.num_steps = num_steps
                    pipe.transformer.overlap = True
            else:
                pipe.transformer.overlap = False
                base_num_frames_iter = base_latent

            latents = [pipe.prepare_latents([16, base_num_frames_iter, latent_height, latent_width], dtype=pipe.transformer.dtype, device=prompt_embeds.device, generator=gen)]
            if prefix_video is not None:
                latents[0][:, :prefix_latent_len] = prefix_video[0].to(pipe.transformer.dtype)
            step_matrix, _, step_update_mask, valid_interval = pipe.generate_timestep_matrix(base_num_frames_iter, init_timesteps, base_num_frames_iter, ar_step, prefix_latent_len, causal_block_size)
            sample_schedulers = []
            for _ in range(base_num_frames_iter):
                ss = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
                ss.set_timesteps(num_inference_steps, device=prompt_embeds.device, shift=shift)
                sample_schedulers.append(ss)
            sigmas = sample_schedulers[0].sigmas.detach().cpu().float().numpy().astype(np.float32)
            z_trace: List[torch.Tensor] = []
            v_trace: List[torch.Tensor] = []
            pipe.transformer.to(pipe.device)
            from tqdm import tqdm
            for row_idx, timestep_i in enumerate(tqdm(step_matrix, desc=f"{label}-seg{seg_idx+1}", leave=True)):
                update_mask_i = step_update_mask[row_idx]
                vs, ve = valid_interval[row_idx]
                timestep = timestep_i[None, vs:ve].clone()
                latent_model_input = [latents[0][:, vs:ve, :, :].clone()]
                if addnoise_condition > 0 and vs < prefix_latent_len:
                    noise_factor = 0.001 * addnoise_condition
                    latent_model_input[0][:, vs:prefix_latent_len] = latent_model_input[0][:, vs:prefix_latent_len] * (1.0 - noise_factor) + torch.randn_like(latent_model_input[0][:, vs:prefix_latent_len]) * noise_factor
                    timestep[:, vs:prefix_latent_len] = addnoise_condition
                collect_this_row = row_idx < num_inference_steps
                z_before = latents[0].detach().clone() if collect_this_row else None
                if not pipe.do_classifier_free_guidance:
                    v_pred = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep, context=prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i)[0]
                else:
                    v_cond = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep, context=prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i)[0]
                    v_uncond = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep, context=negative_prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i)[0]
                    v_pred = v_uncond + guidance_scale * (v_cond - v_uncond)
                v_full = v_pred.detach().clone() if collect_this_row else None
                for idx in range(vs, ve):
                    if update_mask_i[idx].item():
                        latents[0][:, idx] = sample_schedulers[idx].step(v_pred[:, idx - vs], timestep_i[idx], latents[0][:, idx], return_dict=False, generator=gen)[0]
                if collect_this_row:
                    z_trace.append(z_before.to('cpu', dtype=torch.bfloat16))
                    v_trace.append(v_full.to('cpu', dtype=torch.bfloat16))
                del z_before, v_full, v_pred, latent_model_input
                if pipe.do_classifier_free_guidance:
                    del v_cond, v_uncond
            z_trace.append(latents[0].detach().clone().to('cpu', dtype=torch.bfloat16))
            seg_stats = compute_triplet_edge_stats_from_trace(z_trace, v_trace, sigmas, k_candidates=k_candidates, max_jump=max_jump, device='cuda')
            segment_stats.append(seg_stats)
            x0 = latents[0].unsqueeze(0)
            videos = [pipe.vae.decode(x0)[0]]
            if output_video is None:
                output_video = videos[0].clamp(-1, 1).cpu()
            else:
                output_video = torch.cat([output_video, videos[0][:, overlap_history:].clamp(-1, 1).cpu()], 1)
            del latents, sample_schedulers, z_trace, v_trace, x0, videos
            gc.collect(); torch.cuda.empty_cache()

    if offload:
        pipe.transformer.cpu(); torch.cuda.empty_cache()
    return _concat_stats(segment_stats)


def row_should_calc(row_idx: int, num_inference_steps: int, nodes: Sequence[int]) -> bool:
    if row_idx >= num_inference_steps:
        return True
    return row_idx in set(int(n) for n in nodes[:-1])


def longvideo_path_video_copy_exact(pipe, *, prompt: str, nodes: Sequence[int], height: int, width: int, num_frames: int, base_num_frames: int, overlap_history: int, addnoise_condition: int, ar_step: int, causal_block_size: int, num_inference_steps: int, shift: float, guidance_scale: float, fps: int, seed: int, label: str = "path", verbose: bool = True) -> Tuple[np.ndarray, float]:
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
    edge_order = build_edge_order_from_nodes(num_inference_steps, nodes)
    output_video = None
    n_iter = 1 + (latent_length - base_latent - 1) // (base_latent - overlap_latent) + 1
    gen = torch.Generator(device='cuda').manual_seed(seed)
    torch.cuda.empty_cache(); gc.collect(); torch.cuda.synchronize()
    t0 = time.time()

    with torch.cuda.amp.autocast(dtype=pipe.transformer.dtype), torch.no_grad():
        if verbose:
            print(f"[{label}] START prompt={prompt[:40]!r} nodes={list(nodes)}")
        for seg_idx in range(n_iter):
            seg_t0 = time.time()
            _reset_per_iter_state(pipe, args=args_obj)
            prefix_video = None
            prefix_latent_len = 0
            if output_video is not None:
                prefix_video = output_video[:, -overlap_history:].to(prompt_embeds.device)
                prefix_video = [pipe.vae.encode(prefix_video.unsqueeze(0))[0]]
                if prefix_video[0].shape[1] % causal_block_size != 0:
                    truncate_len = prefix_video[0].shape[1] % causal_block_size
                    prefix_video[0] = prefix_video[0][:, : prefix_video[0].shape[1] - truncate_len]
                prefix_latent_len = prefix_video[0].shape[1]
                finished_frame_num = seg_idx * (base_latent - overlap_latent) + overlap_latent
                left_frame_num = latent_length - finished_frame_num
                base_num_frames_iter = min(left_frame_num + overlap_latent, base_latent)
                if ar_step > 0 and pipe.transformer.enable_teacache:
                    num_steps = num_inference_steps + ((base_num_frames_iter - overlap_latent) // causal_block_size - 1) * ar_step
                    pipe.transformer.num_steps = num_steps
                    pipe.transformer.overlap = True
            else:
                pipe.transformer.overlap = False
                base_num_frames_iter = base_latent

            latents = [pipe.prepare_latents([16, base_num_frames_iter, latent_height, latent_width], dtype=pipe.transformer.dtype, device=prompt_embeds.device, generator=gen)]
            if prefix_video is not None:
                latents[0][:, :prefix_latent_len] = prefix_video[0].to(pipe.transformer.dtype)
            step_matrix, _, step_update_mask, valid_interval = pipe.generate_timestep_matrix(base_num_frames_iter, init_timesteps, base_num_frames_iter, ar_step, prefix_latent_len, causal_block_size)
            sample_schedulers = []
            for _ in range(base_num_frames_iter):
                ss = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
                ss.set_timesteps(num_inference_steps, device=prompt_embeds.device, shift=shift)
                sample_schedulers.append(ss)
            pipe.transformer.to(pipe.device)
            log_dict = {'v': [], 'latents_pre': [], 'latents': [], 'sigmas_pre': [], 'sigmas': [], 'timesteps': []}
            for row_idx, timestep_i in enumerate(step_matrix):
                update_mask_i = step_update_mask[row_idx]
                vs, ve = valid_interval[row_idx]
                timestep = timestep_i[None, vs:ve].clone()
                latent_model_input = [latents[0][:, vs:ve, :, :].clone()]
                if addnoise_condition > 0 and vs < prefix_latent_len:
                    noise_factor = 0.001 * addnoise_condition
                    latent_model_input[0][:, vs:prefix_latent_len] = latent_model_input[0][:, vs:prefix_latent_len] * (1.0 - noise_factor) + torch.randn_like(latent_model_input[0][:, vs:prefix_latent_len]) * noise_factor
                    timestep[:, vs:prefix_latent_len] = addnoise_condition
                should_calc = row_should_calc(row_idx, num_inference_steps, nodes)
                rep_idx = min(row_idx, num_inference_steps - 1)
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
                    gap = edge_order[max(0, rep_idx - 1)] if rep_idx > 0 else 1
                    jvp_cur_step = compute_current_jvp(log_dict, log_dict['v'], steps=gap).squeeze(0)
                    target_device = latents[0].device
                    target_dtype = latents[0].dtype
                    jvp_pred = jvp_cur_step.to(device=target_device, dtype=target_dtype)
                    s_start = sample_schedulers[0].sigmas[min(rep_idx, len(sample_schedulers[0].sigmas) - 2)].to(device=target_device, dtype=target_dtype)
                    s_end = sample_schedulers[0].sigmas[min(rep_idx + 1, len(sample_schedulers[0].sigmas) - 1)].to(device=target_device, dtype=target_dtype)
                    denom_b = s_end - s_start
                    while denom_b.dim() < log_dict['latents_pre'][-1].dim():
                        denom_b = denom_b.unsqueeze(-1)
                    denom_b = denom_b.to(device=target_device, dtype=target_dtype)
                    prev_v = log_dict['v'][-1].to(device=target_device, dtype=target_dtype)
                    noise_pred = prev_v - jvp_pred * denom_b
                log_dict['latents_pre'].append(latents[0].detach().to(torch.float32).cpu())
                log_dict['timesteps'].append(timestep_i[vs].detach().cpu())
                log_dict['sigmas_pre'].append(sample_schedulers[0].sigmas[min(rep_idx, len(sample_schedulers[0].sigmas) - 2)].detach().to(torch.float32).cpu())
                log_dict['sigmas'].append(sample_schedulers[0].sigmas[min(rep_idx + 1, len(sample_schedulers[0].sigmas) - 1)].detach().to(torch.float32).cpu())
                log_dict['v'].append(noise_pred.detach().to(torch.float32).cpu())
                for idx in range(vs, ve):
                    if update_mask_i[idx].item():
                        latents[0][:, idx] = sample_schedulers[idx].step(noise_pred[:, idx - vs], timestep_i[idx], latents[0][:, idx], return_dict=False, generator=gen)[0]
                log_dict['latents'].append(latents[0].detach().to(torch.float32).cpu())
            x0 = latents[0].unsqueeze(0)
            videos = [pipe.vae.decode(x0)[0]]
            if output_video is None:
                output_video = videos[0].clamp(-1, 1).cpu()
            else:
                output_video = torch.cat([output_video, videos[0][:, overlap_history:].clamp(-1, 1).cpu()], 1)
            seg_elapsed = time.time() - seg_t0
            if verbose:
                print(f"[{label}] segment={seg_idx+1}/{n_iter} prompt={prompt[:40]!r} segment_elapsed_sec={seg_elapsed:.3f}")
            del latents, sample_schedulers, log_dict, x0, videos
            gc.collect(); torch.cuda.empty_cache()
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    if verbose:
        print(f"[{label}] END prompt={prompt[:40]!r} total_elapsed_sec={elapsed:.3f}")
    output_video = [(output_video / 2 + 0.5).clamp(0, 1)]
    output_video = [video.permute(1, 2, 3, 0) * 255 for video in output_video]
    output_video = [video.cpu().numpy().astype(np.uint8) for video in output_video]
    return output_video[0], elapsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_id', default='models/SkyReels-V2-DF-1.3B-540P')
    ap.add_argument('--prompt_file', default=str(Path(__file__).resolve().parents[1] / 'data' / 'calibration_prompts.txt'))
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--resolution', choices=['540P', '720P'], default='540P')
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
    ap.add_argument('--calib_ids', default=','.join(str(i) for i in range(50)))
    ap.add_argument('--budget', type=int, default=20)
    ap.add_argument('--warmup_steps', type=int, default=3)
    ap.add_argument('--top_m', type=int, default=4)
    ap.add_argument('--robust_stat', default='p90')
    ap.add_argument('--lambda_sigma', type=float, default=0.5)
    ap.add_argument('--k_candidates', default='1,2,4,5')
    ap.add_argument('--max_jump', type=int, default=8)
    ap.add_argument('--skip_existing', action='store_true')
    ap.add_argument('--edge_only', action='store_true')
    args = ap.parse_args()

    outdir = Path(args.outdir)
    edge_dir = outdir / 'edge_stats_longvideo'
    edge_dir.mkdir(parents=True, exist_ok=True)
    write_json(outdir / 'run_meta.json', vars(args))
    calib_ids = [int(x) for x in args.calib_ids.split(',') if x.strip()]
    prompts = read_prompts(args.prompt_file)
    height, width = get_resolution(args.resolution)
    k_candidates = parse_int_list(args.k_candidates)

    # step1: strict long-video edge stats
    for pid in calib_ids:
        out_npz = edge_dir / f'prompt_{pid:04d}_edges.npz'
        if args.skip_existing and out_npz.exists():
            continue
        prompt = prompts[pid]
        pipe = init_copy_exact_pipe(args.model_id, offload=args.offload)
        stats = collect_longvideo_edge_stats_one_prompt(
            pipe,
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
            k_candidates=k_candidates,
            max_jump=args.max_jump,
            offload=args.offload,
        )
        np.savez_compressed(out_npz, **stats)
        del pipe, stats
        gc.collect(); torch.cuda.empty_cache()

    # step2: aggregate graph + top-M
    _, stats_list = load_edge_stats_dir(edge_dir)
    graph = aggregate_edge_stats(stats_list, robust_stat=args.robust_stat, lambda_sigma=args.lambda_sigma)
    baseline = solve_schedule_dp(graph, num_inference_steps=args.num_inference_steps, budget=args.budget, warmup_steps=args.warmup_steps)
    candidates = top_m_dp_paths(graph, num_steps=args.num_inference_steps, budget=args.budget, warmup=args.warmup_steps, M=args.top_m, transition_T=None, lam=0.0)
    for i, cand in enumerate(candidates):
        cand['path_id'] = int(i)
    write_json(outdir / 'baseline_path.json', baseline)
    write_json(outdir / 'candidate_paths.json', {'candidate_paths': candidates})
    if args.edge_only:
        print(json.dumps({'ok': True, 'stage': 'edge_only', 'num_edge_files': len(stats_list), 'num_candidates': len(candidates)}, ensure_ascii=False, indent=2))
        return

    # step3: rerank on the same 50 calibration prompts using exact-longvideo dense teacher + copy-exact IdeaD runner
    device = torch.device('cuda')
    lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
    rows: List[Dict[str, Any]] = []
    for pid in calib_ids:
        prompt = prompts[pid]
        pdir = outdir / f'calib_prompt_{pid:04d}'
        pipe_dense = init_copy_exact_pipe(args.model_id, offload=args.offload)
        dense_video, dense_t = dense_longvideo_video(pipe_dense, prompt=prompt, height=height, width=width, num_frames=args.num_frames, base_num_frames=args.base_num_frames, overlap_history=args.overlap_history, addnoise_condition=args.addnoise_condition, ar_step=args.ar_step, causal_block_size=args.causal_block_size, num_inference_steps=args.num_inference_steps, shift=args.shift, guidance_scale=args.guidance_scale, fps=args.fps, seed=args.seed)
        dense_path = pdir / 'dense.mp4'
        save_video(dense_path, dense_video, args.fps)
        dense_rgb = load_video_rgb(dense_path)
        write_json(pdir / 'dense_meta.json', {'elapsed_sec': dense_t, 'prompt': prompt})
        del pipe_dense, dense_video
        gc.collect(); torch.cuda.empty_cache()
        for cand in candidates:
            pipe_c = init_copy_exact_pipe(args.model_id, offload=args.offload)
            video_c, elapsed_c = longvideo_path_video_copy_exact(pipe_c, prompt=prompt, nodes=cand['nodes'], height=height, width=width, num_frames=args.num_frames, base_num_frames=args.base_num_frames, overlap_history=args.overlap_history, addnoise_condition=args.addnoise_condition, ar_step=args.ar_step, causal_block_size=args.causal_block_size, num_inference_steps=args.num_inference_steps, shift=args.shift, guidance_scale=args.guidance_scale, fps=args.fps, seed=args.seed)
            c_path = pdir / f"cand_{cand['path_id']}.mp4"
            save_video(c_path, video_c, args.fps)
            cand_rgb = load_video_rgb(c_path)
            metrics = compute_metrics_from_arrays(dense_rgb, cand_rgb, lpips_fn, device)
            rows.append({'prompt_index': pid, 'path_id': int(cand['path_id']), 'nodes': json.dumps(cand['nodes']), 'elapsed_sec': float(elapsed_c), **metrics})
            write_csv(rows, outdir / 'calibration_rows.csv')
            del pipe_c, video_c, cand_rgb
            gc.collect(); torch.cuda.empty_cache()
        del dense_rgb
        gc.collect(); torch.cuda.empty_cache()
    ranking = mean_rank_rows(rows)
    chosen = ranking[0]
    write_json(outdir / 'idead_path.json', {'chosen_path_id': int(chosen['path_id']), 'chosen_nodes': json.loads(chosen['nodes']), 'ranking': ranking, 'baseline_nodes': baseline['nodes']})
    write_csv(ranking, outdir / 'calibration_summary.csv')
    print(json.dumps({'ok': True, 'chosen_path_id': int(chosen['path_id']), 'chosen_nodes': json.loads(chosen['nodes'])}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
