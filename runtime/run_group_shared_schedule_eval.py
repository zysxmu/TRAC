#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import gc
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import lpips

from backend import REPO_ROOT
ME_DIR = Path(__file__).resolve().parent
for p in [REPO_ROOT, ME_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

spec = importlib.util.spec_from_file_location('rg', ME_DIR / 'rowgraph_small_idead_20260602_conditional_gpu3.py')
if spec is None or spec.loader is None:
    raise RuntimeError('failed to load rowgraph module')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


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


def load_shared_nodes(path: Path) -> List[int]:
    obj = json.loads(path.read_text(encoding='utf-8'))
    if 'nodes' in obj:
        return [int(x) for x in obj['nodes']]
    if 'candidate_paths' in obj and obj['candidate_paths']:
        return [int(x) for x in obj['candidate_paths'][0]['nodes']]
    raise RuntimeError(f'cannot parse nodes from {path}')


def build_group_map(base_num_frames_iter: int, causal_block_size: int) -> Dict[int, List[int]]:
    num_groups = base_num_frames_iter // causal_block_size
    return {g: list(range(g * causal_block_size, (g + 1) * causal_block_size)) for g in range(num_groups)}


def role_for_group(group_idx: int, prefix_groups: int, seg_idx: int) -> str:
    if group_idx < prefix_groups:
        return 'prefix'
    if seg_idx == 0:
        return 'seg1_new'
    if group_idx == prefix_groups:
        return 'first_new'
    return 'later_new'


def init_group_logs(num_groups: int, prefix_groups: int) -> Dict[int, Dict[str, List[torch.Tensor]]]:
    return {
        g: {'timesteps': [], 'sigmas_pre': [], 'sigmas': [], 'v': [], 'latents_pre': [], 'latents': []}
        for g in range(prefix_groups, num_groups)
    }


def active_group_infos(group_map, update_mask_i, timestep_i, vs, ve, prefix_groups, seg_idx, group_step_counter):
    infos = []
    for g, group_indices in group_map.items():
        active_global = [i for i in group_indices if vs <= i < ve and bool(update_mask_i[i].item())]
        if not active_global:
            continue
        group_ts = [int(timestep_i[i].item()) for i in active_global]
        rep_t = int(group_ts[-1])
        role = role_for_group(g, prefix_groups, seg_idx)
        infos.append({
            'g': g,
            'role': role,
            'active_global': active_global,
            'group_ts': group_ts,
            'rep_t': rep_t,
            'k': None if role == 'prefix' else int(group_step_counter[g]),
        })
    return infos


def decide_full_groups(infos: List[Dict[str, Any]], keep_set: set[int], scheme: str, prefix_groups: int) -> set[int]:
    gen_infos = [x for x in infos if x['role'] != 'prefix']
    if scheme == 'all_shared':
        return {x['g'] for x in gen_infos if x['k'] in keep_set}
    if scheme == 'first_full_then_shared':
        anchor = prefix_groups
        out = set()
        for x in gen_infos:
            if x['g'] == anchor:
                out.add(x['g'])
            elif x['k'] in keep_set:
                out.add(x['g'])
        return out
    raise ValueError(scheme)


def contiguous_prefix_full(active_infos: List[Dict[str, Any]], full_groups: set[int]) -> Tuple[bool, Optional[int]]:
    gen_active = sorted([x['g'] for x in active_infos if x['role'] != 'prefix'])
    if not gen_active:
        return True, None
    prefix_mode = True
    last_full = None
    seen_false = False
    for g in gen_active:
        is_full = g in full_groups
        if not seen_false and is_full:
            last_full = g
        elif not seen_false and not is_full:
            seen_false = True
        elif seen_false and is_full:
            prefix_mode = False
            break
    return prefix_mode, last_full


def run_group_schedule_video(
    pipe,
    *,
    prompt: str,
    shared_nodes: Sequence[int],
    scheme: str,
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
    log_prefix: str,
) -> Tuple[np.ndarray, float]:
    mod.set_seed(seed)
    latent_height = height // 8
    latent_width = width // 8
    latent_length = (num_frames - 1) // 4 + 1
    base_latent = (base_num_frames - 1) // 4 + 1
    overlap_latent = (overlap_history - 1) // 4 + 1
    keep_set = set(int(x) for x in shared_nodes[:-1])
    edge_order_local = mod.build_edge_order_from_nodes(num_inference_steps, shared_nodes)
    args_obj = mod.make_runtime_args(use_kvrange=False, use_compress=False, kvrange=0, budget_block=0, nooptimize=False)
    prompt_embeds, negative_prompt_embeds, fps_embeds = mod._prepare_text(pipe, prompt, mod.NEGATIVE_PROMPT, guidance_scale, fps)
    pipe.scheduler.set_timesteps(num_inference_steps, device=prompt_embeds.device, shift=shift)
    init_timesteps = pipe.scheduler.timesteps
    mod._reset_segment_state(pipe, base_num_frames_latent=base_latent, overlap_history_frames=overlap_latent, causal_block_size=causal_block_size, num_inference_steps=num_inference_steps, args=args_obj)
    n_iter = 1 + (latent_length - base_latent - 1) // (base_latent - overlap_latent) + 1
    gen = torch.Generator(device='cuda').manual_seed(seed)
    output_video = None
    log('RUN_START', scheme=scheme, prompt=prompt[:48])
    torch.cuda.empty_cache(); gc.collect(); torch.cuda.synchronize()
    t0 = time.time()
    with torch.cuda.amp.autocast(dtype=pipe.transformer.dtype), torch.no_grad():
        for seg_idx in range(n_iter):
            mod._reset_per_iter_state(pipe, args=args_obj)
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
            group_map = build_group_map(base_num_frames_iter, causal_block_size)
            group_step_counter = [0] * num_groups
            group_logs = init_group_logs(num_groups, prefix_groups)
            pipe.transformer.to(pipe.device)
            log('SEG_START', scheme=scheme, seg=seg_idx + 1, rows=step_matrix.shape[0], num_groups=num_groups, prefix_groups=prefix_groups)
            for row_idx, timestep_i in enumerate(step_matrix):
                update_mask_i = step_update_mask[row_idx]
                vs, ve = valid_interval[row_idx]
                infos = active_group_infos(group_map, update_mask_i, timestep_i, vs, ve, prefix_groups, seg_idx, group_step_counter)
                if not infos:
                    continue
                full_groups = decide_full_groups(infos, keep_set, scheme, prefix_groups)
                prefix_ok, last_full_g = contiguous_prefix_full(infos, full_groups)
                full_noise_pred = None
                if not prefix_ok:
                    # Fallback: if mixed pattern is non-prefix, upgrade to all generated active groups full.
                    full_groups = {x['g'] for x in infos if x['role'] != 'prefix'}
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
                            latent_model_input[0][:, :local_limit] = latent_model_input[0][:, :local_limit] * (1.0 - noise_factor) + torch.randn_like(latent_model_input[0][:, :local_limit]) * noise_factor
                            timestep_full[:, :local_limit] = addnoise_condition
                    if not pipe.do_classifier_free_guidance:
                        full_noise_pred = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep_full, context=prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i_full)[0]
                    else:
                        full_cond = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep_full, context=prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i_full)[0]
                        full_uncond = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep_full, context=negative_prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i_full)[0]
                        full_noise_pred = full_uncond + guidance_scale * (full_cond - full_uncond)
                for info in infos:
                    g = info['g']
                    active_global = info['active_global']
                    role = info['role']
                    rep_t = info['rep_t']
                    used_noise = None
                    if role == 'prefix':
                        # Prefix group is only context. If it is active, keep full compute if available.
                        if full_noise_pred is None:
                            continue
                        used_noise = full_noise_pred[:, [idx - vs for idx in active_global]]
                    elif g in full_groups:
                        if full_noise_pred is None:
                            raise RuntimeError('full group without full prediction')
                        used_noise = full_noise_pred[:, [idx - vs for idx in active_global]]
                    else:
                        k = info['k']
                        gl = group_logs[g]
                        if len(gl['v']) == 0:
                            raise RuntimeError(f'group {g} skipped before any full history at row {row_idx}')
                        gap = edge_order_local[max(0, k - 1)] if k > 0 else 1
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
                    if role != 'prefix':
                        gl = group_logs[g]
                        gl['latents_pre'].append(latents[0][:, active_global].detach().to(torch.float32).cpu())
                        gl['timesteps'].append(torch.tensor(rep_t, dtype=torch.float32))
                        gl['sigmas_pre'].append(torch.tensor(pre_map[rep_t], dtype=torch.float32))
                        gl['sigmas'].append(torch.tensor(post_map[rep_t], dtype=torch.float32))
                        gl['v'].append(used_noise.detach().to(torch.float32).cpu())
                    for j, idx in enumerate(active_global):
                        latents[0][:, idx] = sample_schedulers[idx].step(used_noise[:, j], timestep_i[idx], latents[0][:, idx], return_dict=False, generator=gen)[0]
                    if role != 'prefix':
                        gl['latents'].append(latents[0][:, active_global].detach().to(torch.float32).cpu())
                        group_step_counter[g] += 1
            output_video = mod.append_decoded_output_video(pipe, latents=latents, output_video=output_video, overlap_history=overlap_history)
            log('SEG_DONE', scheme=scheme, seg=seg_idx + 1)
            del latents, sample_schedulers, group_logs
            gc.collect(); torch.cuda.empty_cache()
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    log('RUN_DONE', scheme=scheme, elapsed_sec=f'{elapsed:.3f}', prompt=prompt[:48])
    output_video_np = [(output_video / 2 + 0.5).clamp(0, 1)]
    output_video_np = [video.permute(1,2,3,0) * 255 for video in output_video_np]
    output_video_np = [video.cpu().numpy().astype(np.uint8) for video in output_video_np]
    return output_video_np[0], elapsed


def eval_scheme(args: argparse.Namespace, scheme: str, shared_nodes: Sequence[int], out_dir: Path) -> Dict[str, Any]:
    prompts = mod.read_prompts(args.prompt_file)
    prompt_indices = [int(x) for x in args.prompt_indices.split(',') if x.strip()][:args.max_prompts]
    height, width = mod.get_resolution(args.resolution)
    device = torch.device('cuda')
    lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
    pipe = mod.init_copy_exact_pipe(args.model_id, offload=True)
    rows = []
    for prompt_index in prompt_indices:
        prompt = prompts[prompt_index]
        dense_video, dense_elapsed = mod.run_dense_video_logged(
            pipe=pipe, prompt=prompt, height=height, width=width, num_frames=args.num_frames,
            base_num_frames=args.base_num_frames, overlap_history=args.overlap_history, addnoise_condition=args.addnoise_condition,
            ar_step=args.ar_step, causal_block_size=args.causal_block_size, num_inference_steps=args.num_inference_steps,
            shift=args.shift, guidance_scale=args.guidance_scale, fps=args.fps, seed=args.seed,
            log_phase='DENSE', log_fields={'prompt_index': prompt_index, 'scheme': scheme},
        )
        test_video, elapsed = run_group_schedule_video(
            pipe,
            prompt=prompt,
            shared_nodes=shared_nodes,
            scheme=scheme,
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
            log_prefix=scheme.upper(),
        )
        metrics = mod.compute_metrics_from_arrays(dense_video, test_video, lpips_fn, device)
        row = {
            'prompt_index': prompt_index,
            'prompt': prompt,
            'dense_elapsed_sec': dense_elapsed,
            'scheme_elapsed_sec': elapsed,
            **metrics,
        }
        rows.append(row)
        append_csv_row(out_dir / f'{scheme}_rows.csv', list(row.keys()), row)
    summary = {
        'scheme': scheme,
        'shared_nodes': list(shared_nodes),
        'num_prompts': len(rows),
        'mean_dense_elapsed_sec': float(np.mean([r['dense_elapsed_sec'] for r in rows])),
        'mean_scheme_elapsed_sec': float(np.mean([r['scheme_elapsed_sec'] for r in rows])),
        'mean_psnr': float(np.mean([r['psnr_mean'] for r in rows])),
        'mean_ssim': float(np.mean([r['ssim_mean'] for r in rows])),
        'mean_lpips': float(np.mean([r['lpips_mean'] for r in rows])),
        'rows': rows,
        'finished_at': now_str(),
    }
    write_json(out_dir / f'{scheme}_summary.json', summary)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_id', default='models/SkyReels-V2-DF-1.3B-540P')
    ap.add_argument('--prompt_file', default=str(ME_DIR / 'prompts_core154_subset50_seed20260522.txt'))
    ap.add_argument('--shared_schedule_json', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--prompt_indices', default='0,1,2')
    ap.add_argument('--max_prompts', type=int, default=3)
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
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / 'args.json', vars(args))
    shared_nodes = load_shared_nodes(Path(args.shared_schedule_json))
    write_json(out_dir / 'shared_nodes.json', {'nodes': shared_nodes})
    status_path = out_dir / 'status.json'
    write_json(status_path, {'status': 'running', 'started_at': now_str()})
    try:
        s1 = eval_scheme(args, 'all_shared', shared_nodes, out_dir)
        s2 = eval_scheme(args, 'first_full_then_shared', shared_nodes, out_dir)
        final = {'all_shared': s1, 'first_full_then_shared': s2, 'finished_at': now_str()}
        write_json(out_dir / 'final_summary.json', final)
        write_json(status_path, {'status': 'done', 'finished_at': now_str()})
        print(json.dumps(final, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        (out_dir / 'traceback.txt').write_text(tb, encoding='utf-8')
        write_json(status_path, {'status': 'failed', 'finished_at': now_str(), 'error': str(exc)})
        print(tb, file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
