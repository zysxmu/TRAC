#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import gc
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'runtime'))
from backend import REPO_ROOT
ME_DIR = Path(__file__).resolve().parents[1] / 'runtime'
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


def append_csv_row(path: Path, fieldnames: List[str], row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            wr.writeheader()
        wr.writerow(row)
        f.flush()


def tensor_l2_rel(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> float:
    num = torch.norm((a - b).reshape(-1).float()).item()
    den = torch.norm(b.reshape(-1).float()).item()
    return float(num / max(den, eps))


def tensor_l1_mean(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().float().mean().item())


def tensor_cos(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> float:
    af = a.reshape(-1).float()
    bf = b.reshape(-1).float()
    num = float(torch.dot(af, bf).item())
    den = float(torch.norm(af).item() * torch.norm(bf).item())
    return float(num / max(den, eps))


def row_rep_timestep_from_active(timestep_i: torch.Tensor, update_mask_i: torch.Tensor, vs: int, ve: int) -> int:
    active_local = torch.nonzero(update_mask_i[vs:ve], as_tuple=False).flatten()
    if active_local.numel() == 0:
        return int(timestep_i[vs].item())
    rep_local = int(active_local[-1].item())
    return int(timestep_i[vs + rep_local].item())


FIELDS = [
    'prompt_index', 'prompt', 'seg_idx', 'row_idx', 'group_idx', 'group_role', 'group_local_step',
    'group_active_count', 'group_t_min', 'group_t_max', 'group_t_span', 'group_t_values',
    'group_rep_t', 'group_rep_sigma_pre', 'group_rep_sigma_post', 'jump_len',
    'pred_l1', 'pred_l2_rel', 'pred_cos', 'latent_step_l1', 'latent_step_l2_rel',
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('--model_id', default='models/SkyReels-V2-DF-1.3B-540P')
    p.add_argument('--prompt_file', default=str(ME_DIR.parent / 'data' / 'calibration_prompts.txt'))
    p.add_argument('--out_dir', default='outputs/calibration/rcs_observer')
    p.add_argument('--prompt_indices', default='0,1,2')
    p.add_argument('--max_prompts', type=int, default=3)
    p.add_argument('--candidate_jump_lengths', default='1,2,3,4,5,6,7,8')
    p.add_argument('--resolution', default='540P')
    p.add_argument('--num_frames', type=int, default=177)
    p.add_argument('--base_num_frames', type=int, default=97)
    p.add_argument('--overlap_history', type=int, default=17)
    p.add_argument('--addnoise_condition', type=int, default=20)
    p.add_argument('--ar_step', type=int, default=5)
    p.add_argument('--causal_block_size', type=int, default=5)
    p.add_argument('--num_inference_steps', type=int, default=50)
    p.add_argument('--shift', type=float, default=8.0)
    p.add_argument('--guidance_scale', type=float, default=6.0)
    p.add_argument('--fps', type=int, default=24)
    p.add_argument('--seed', type=int, default=1024)
    p.add_argument('--max_group_rows_per_seg', type=int, default=999)
    return p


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


def run_observe(args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    prompts = mod.read_prompts(str(args.prompt_file))
    prompt_indices = [int(x) for x in args.prompt_indices.split(',') if x.strip()]
    prompt_indices = prompt_indices[:args.max_prompts]
    candidate_jumps = [int(x) for x in args.candidate_jump_lengths.split(',') if x.strip()]
    height, width = mod.get_resolution(args.resolution)

    mod.set_seed(args.seed)
    latent_height = height // 8
    latent_width = width // 8
    latent_length = (args.num_frames - 1) // 4 + 1
    base_latent = (args.base_num_frames - 1) // 4 + 1
    overlap_latent = (args.overlap_history - 1) // 4 + 1

    write_json(out_dir / 'run_meta.json', {
        'prompt_indices': prompt_indices,
        'prompts': [prompts[i] for i in prompt_indices],
        'candidate_jumps': candidate_jumps,
        'height': height,
        'width': width,
        'latent_length': latent_length,
        'base_latent': base_latent,
        'overlap_latent': overlap_latent,
        'seed': args.seed,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
    })

    log('INIT_PIPE_START', model_id=args.model_id)
    pipe = mod.init_copy_exact_pipe(args.model_id, offload=True)
    log('INIT_PIPE_DONE', dtype=str(pipe.transformer.dtype), device=str(pipe.device))

    args_obj = mod.make_runtime_args(use_kvrange=False, use_compress=False, kvrange=0, budget_block=0, nooptimize=False)
    pipe.scheduler.set_timesteps(args.num_inference_steps, device=pipe.device, shift=args.shift)
    init_timesteps = pipe.scheduler.timesteps

    rows: List[Dict[str, Any]] = []
    out_csv = out_dir / 'obs_rows.csv'
    status_path = out_dir / 'status.json'
    write_json(status_path, {'status': 'running', 'started_at': now_str(), 'num_prompts': len(prompt_indices)})

    with torch.cuda.amp.autocast(dtype=pipe.transformer.dtype), torch.no_grad():
        for prompt_index in prompt_indices:
            prompt = prompts[prompt_index]
            prompt_embeds, negative_prompt_embeds, fps_embeds = mod._prepare_text(pipe, prompt, mod.NEGATIVE_PROMPT, args.guidance_scale, args.fps)
            mod._reset_segment_state(pipe, base_num_frames_latent=base_latent, overlap_history_frames=overlap_latent, causal_block_size=args.causal_block_size, num_inference_steps=args.num_inference_steps, args=args_obj)
            gen = torch.Generator(device='cuda').manual_seed(args.seed)
            output_video = None
            n_iter = 1 + (latent_length - base_latent - 1) // (base_latent - overlap_latent) + 1
            log('PROMPT_START', prompt_index=prompt_index, prompt=prompt[:48], n_iter=n_iter)

            for seg_idx in range(n_iter):
                mod._reset_per_iter_state(pipe, args=args_obj)
                latents, prefix_latent_len, base_num_frames_iter = mod.prepare_segment_iteration(
                    pipe,
                    output_video=output_video,
                    prompt_device=prompt_embeds.device,
                    overlap_history=args.overlap_history,
                    base_latent=base_latent,
                    overlap_latent=overlap_latent,
                    latent_length=latent_length,
                    seg_idx=seg_idx,
                    causal_block_size=args.causal_block_size,
                    latent_height=latent_height,
                    latent_width=latent_width,
                    generator=gen,
                )
                step_matrix, step_update_mask, valid_interval, sample_schedulers, pre_map, post_map = mod.build_segment_runtime(
                    pipe=pipe,
                    base_num_frames_iter=base_num_frames_iter,
                    init_timesteps=init_timesteps,
                    ar_step=args.ar_step,
                    prefix_latent_len=prefix_latent_len,
                    causal_block_size=args.causal_block_size,
                    num_inference_steps=args.num_inference_steps,
                    prompt_device=prompt_embeds.device,
                    shift=args.shift,
                )
                group_map = build_group_map(base_num_frames_iter, args.causal_block_size)
                prefix_groups = prefix_latent_len // args.causal_block_size
                pipe.transformer.to(pipe.device)
                row_count = step_matrix.shape[0]
                log('SEG_START', prompt_index=prompt_index, seg=seg_idx + 1, rows=row_count, groups=len(group_map), prefix_groups=prefix_groups, base_num_frames_iter=base_num_frames_iter)

                log_dict = {'v': [], 'latents_pre': [], 'latents': [], 'sigmas_pre': [], 'sigmas': [], 'timesteps': []}
                group_step_counter = [0] * len(group_map)

                for row_idx, timestep_i in enumerate(step_matrix):
                    update_mask_i = step_update_mask[row_idx]
                    vs, ve = valid_interval[row_idx]
                    timestep = timestep_i[None, vs:ve].clone()
                    latent_model_input = [latents[0][:, vs:ve, :, :].clone()]
                    if args.addnoise_condition > 0 and vs < prefix_latent_len:
                        noise_factor = 0.001 * args.addnoise_condition
                        latent_model_input[0][:, vs:prefix_latent_len] = latent_model_input[0][:, vs:prefix_latent_len] * (1.0 - noise_factor) + torch.randn_like(latent_model_input[0][:, vs:prefix_latent_len]) * noise_factor
                        timestep[:, vs:prefix_latent_len] = args.addnoise_condition

                    if not pipe.do_classifier_free_guidance:
                        true_noise_pred = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep, context=prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i)[0]
                    else:
                        true_cond = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep, context=prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i)[0]
                        true_uncond = pipe.transformer(torch.stack([latent_model_input[0]]), t=timestep, context=negative_prompt_embeds, fps=fps_embeds, update_mask_i=update_mask_i)[0]
                        true_noise_pred = true_uncond + args.guidance_scale * (true_cond - true_uncond)

                    # Evaluate candidate jump lengths against the dense teacher at this row.
                    for jump_len in candidate_jumps:
                        if len(log_dict['v']) < jump_len:
                            continue
                        jvp_cur_step = mod.compute_current_jvp(log_dict, log_dict['v'], steps=jump_len)
                        if jvp_cur_step is None:
                            continue
                        jvp_cur_step = jvp_cur_step.squeeze(0)
                        target_device = latents[0].device
                        target_dtype = latents[0].dtype
                        jvp_pred = jvp_cur_step.to(device=target_device, dtype=target_dtype)
                        if not torch.isfinite(jvp_pred).all():
                            continue

                        for group_idx, group_indices in group_map.items():
                            active_local = [i - vs for i in group_indices if vs <= i < ve and bool(update_mask_i[i].item())]
                            if not active_local:
                                continue
                            active_global = [vs + i for i in active_local]
                            group_ts = [int(timestep_i[idx].item()) for idx in active_global]
                            if not group_ts:
                                continue
                            rep_t = int(group_ts[-1])
                            s_start = torch.tensor(pre_map[rep_t], device=target_device, dtype=target_dtype)
                            s_end = torch.tensor(post_map[rep_t], device=target_device, dtype=target_dtype)
                            denom_b = s_end - s_start
                            while denom_b.dim() < log_dict['latents_pre'][-1].dim():
                                denom_b = denom_b.unsqueeze(-1)
                            denom_b = denom_b.to(device=target_device, dtype=target_dtype)
                            prev_v = log_dict['v'][-1].to(device=target_device, dtype=target_dtype)
                            approx_noise_pred = prev_v - jvp_pred * denom_b

                            true_slice = true_noise_pred[:, active_local]
                            approx_slice = approx_noise_pred[:, active_local]
                            pred_l1 = tensor_l1_mean(approx_slice, true_slice)
                            pred_l2 = tensor_l2_rel(approx_slice, true_slice)
                            pred_cos = tensor_cos(approx_slice, true_slice)

                            true_next = []
                            approx_next = []
                            for idx in active_global:
                                sch_true = copy.deepcopy(sample_schedulers[idx])
                                sch_apx = copy.deepcopy(sample_schedulers[idx])
                                true_next.append(sch_true.step(true_noise_pred[:, idx - vs], timestep_i[idx], latents[0][:, idx].clone(), return_dict=False, generator=gen)[0])
                                approx_next.append(sch_apx.step(approx_noise_pred[:, idx - vs], timestep_i[idx], latents[0][:, idx].clone(), return_dict=False, generator=gen)[0])
                            true_next_t = torch.stack(true_next, dim=1)
                            approx_next_t = torch.stack(approx_next, dim=1)
                            latent_step_l1 = tensor_l1_mean(approx_next_t, true_next_t)
                            latent_step_l2 = tensor_l2_rel(approx_next_t, true_next_t)

                            row = {
                                'prompt_index': prompt_index,
                                'prompt': prompt,
                                'seg_idx': seg_idx + 1,
                                'row_idx': row_idx,
                                'group_idx': group_idx,
                                'group_role': role_for_group(group_idx, prefix_groups, seg_idx),
                                'group_local_step': group_step_counter[group_idx],
                                'group_active_count': len(active_local),
                                'group_t_min': min(group_ts),
                                'group_t_max': max(group_ts),
                                'group_t_span': max(group_ts) - min(group_ts),
                                'group_t_values': json.dumps(group_ts),
                                'group_rep_t': rep_t,
                                'group_rep_sigma_pre': pre_map[rep_t],
                                'group_rep_sigma_post': post_map[rep_t],
                                'jump_len': jump_len,
                                'pred_l1': pred_l1,
                                'pred_l2_rel': pred_l2,
                                'pred_cos': pred_cos,
                                'latent_step_l1': latent_step_l1,
                                'latent_step_l2_rel': latent_step_l2,
                            }
                            rows.append(row)
                            append_csv_row(out_csv, FIELDS, row)
                            if (row_idx < 2) or (row_idx % 20 == 0 and jump_len in {1, 5}):
                                log('OBS', prompt_index=prompt_index, seg=seg_idx + 1, row=row_idx, group=group_idx, role=row['group_role'], step=row['group_local_step'], jump=jump_len, span=row['group_t_span'], pred_l2_rel=f'{pred_l2:.6f}', latent_step_l2_rel=f'{latent_step_l2:.6f}')

                    # advance dense teacher state
                    log_dict['latents_pre'].append(latents[0].detach().to(torch.float32).cpu())
                    rep_t_row = row_rep_timestep_from_active(timestep_i, update_mask_i, vs, ve)
                    log_dict['timesteps'].append(torch.tensor(rep_t_row, dtype=torch.float32))
                    log_dict['sigmas_pre'].append(torch.tensor(pre_map[rep_t_row], dtype=torch.float32))
                    log_dict['sigmas'].append(torch.tensor(post_map[rep_t_row], dtype=torch.float32))
                    log_dict['v'].append(true_noise_pred.detach().to(torch.float32).cpu())
                    for idx in range(vs, ve):
                        if update_mask_i[idx].item():
                            latents[0][:, idx] = sample_schedulers[idx].step(true_noise_pred[:, idx - vs], timestep_i[idx], latents[0][:, idx], return_dict=False, generator=gen)[0]
                    log_dict['latents'].append(latents[0].detach().to(torch.float32).cpu())

                    # group local step counters advance whenever group is active in this row
                    for group_idx, group_indices in group_map.items():
                        if any((vs <= i < ve and bool(update_mask_i[i].item())) for i in group_indices):
                            group_step_counter[group_idx] += 1

                output_video = mod.append_decoded_output_video(pipe, latents=latents, output_video=output_video, overlap_history=args.overlap_history)
                log('SEG_DONE', prompt_index=prompt_index, seg=seg_idx + 1, total_rows=len(rows))
                del latents, sample_schedulers, log_dict
                gc.collect()
                torch.cuda.empty_cache()

    def _mean(key: str, subset: List[Dict[str, Any]]) -> float | None:
        vals = []
        for r in subset:
            if r[key] is None:
                continue
            x = float(r[key])
            if np.isfinite(x):
                vals.append(x)
        return float(np.mean(vals)) if vals else None

    group_summary = []
    for gid in sorted({int(r['group_idx']) for r in rows}):
        vals = [r for r in rows if int(r['group_idx']) == gid]
        group_summary.append({
            'group_idx': gid,
            'group_role': vals[0]['group_role'],
            'num_rows': len(vals),
            'mean_pred_l2_rel': _mean('pred_l2_rel', vals),
            'mean_latent_step_l2_rel': _mean('latent_step_l2_rel', vals),
            'mean_group_t_span': _mean('group_t_span', vals),
        })

    prompt_summary = []
    for pid in sorted({int(r['prompt_index']) for r in rows}):
        vals = [r for r in rows if int(r['prompt_index']) == pid]
        prompt_summary.append({
            'prompt_index': pid,
            'num_rows': len(vals),
            'mean_pred_l2_rel': _mean('pred_l2_rel', vals),
            'mean_latent_step_l2_rel': _mean('latent_step_l2_rel', vals),
        })

    summary = {
        'num_rows': len(rows),
        'candidate_jumps': candidate_jumps,
        'group_summary': group_summary,
        'prompt_summary': prompt_summary,
        'mean_pred_l2_rel_all': _mean('pred_l2_rel', rows),
        'mean_latent_step_l2_rel_all': _mean('latent_step_l2_rel', rows),
        'mean_group_t_span_all': _mean('group_t_span', rows),
        'top10_rows_by_pred_l2_rel': sorted(
            [
                {
                    'prompt_index': int(r['prompt_index']),
                    'seg_idx': int(r['seg_idx']),
                    'row_idx': int(r['row_idx']),
                    'group_idx': int(r['group_idx']),
                    'group_role': r['group_role'],
                    'group_local_step': int(r['group_local_step']),
                    'jump_len': int(r['jump_len']),
                    'group_t_span': int(r['group_t_span']),
                    'pred_l2_rel': float(r['pred_l2_rel']),
                    'latent_step_l2_rel': float(r['latent_step_l2_rel']),
                }
                for r in rows
            ],
            key=lambda x: x['pred_l2_rel'],
            reverse=True,
        )[:10],
    }
    summary['finished_at'] = now_str()
    write_json(out_dir / 'summary.json', summary)
    write_json(status_path, {'status': 'done', 'finished_at': now_str(), 'num_rows': len(rows)})
    return summary


def main() -> int:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / 'args.json', vars(args))

    try:
        summary = run_observe(args, out_dir)
        log('DONE', num_rows=summary['num_rows'], mean_pred_l2_rel_all=summary['mean_pred_l2_rel_all'], mean_latent_step_l2_rel_all=summary['mean_latent_step_l2_rel_all'])
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        (out_dir / 'traceback.txt').write_text(tb, encoding='utf-8')
        write_json(out_dir / 'status.json', {'status': 'failed', 'failed_at': now_str(), 'error_type': type(exc).__name__, 'error': str(exc)})
        log('FAILED', error_type=type(exc).__name__, error=str(exc))
        print(tb, file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
