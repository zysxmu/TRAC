#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, gc, importlib.util, json, sys, time, traceback
from pathlib import Path
from typing import Any, Dict, List
import torch

RUNNER_PATH = Path(__file__).with_name('run_firstgroup_proxy30_gcrs_v2_taylorfixed.py')
spec = importlib.util.spec_from_file_location('idead_fg_gcrs_runner_flex', RUNNER_PATH)
runner = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(runner)
mod = runner.mod


def configure_lowres_ssa(pipe, args) -> int:
    """Enable low-res original-style local/anchor attention fusion on WanSelfAttention modules."""
    if not bool(getattr(args, 'lowres_ssa_enable', False)):
        return 0
    count = 0
    transformer = getattr(pipe, 'transformer', None)
    if transformer is None:
        return 0
    for module in transformer.modules():
        if hasattr(module, '_maybe_lowres_ssa_fuse'):
            module._lowres_ssa_enable = True
            module._lowres_ssa_pool = int(args.lowres_ssa_pool)
            module._lowres_ssa_lambda = float(args.lowres_ssa_lambda)
            module._lowres_ssa_clip_rho = float(args.lowres_ssa_clip_rho)
            module._lowres_ssa_smooth_kernel = int(args.lowres_ssa_smooth_kernel)
            module._lowres_ssa_filter_mode = str(args.lowres_ssa_filter_mode)
            module._lowres_ssa_fft_sigma_t = float(args.lowres_ssa_fft_sigma_t)
            module._lowres_ssa_fft_sigma_xy = float(args.lowres_ssa_fft_sigma_xy)
            module._lowres_ssa_layer_min = int(args.lowres_ssa_layer_min)
            module._lowres_ssa_layer_max = int(args.lowres_ssa_layer_max)
            module._lowres_ssa_apply_cond = not bool(args.lowres_ssa_disable_cond)
            module._lowres_ssa_apply_uncond = not bool(args.lowres_ssa_disable_uncond)
            module._lowres_ssa_anchor_mode = str(args.lowres_ssa_anchor_mode)
            module._lowres_ssa_anchor_groups = int(args.lowres_ssa_anchor_groups)
            module._lowres_ssa_start_group = int(args.lowres_ssa_start_group)
            module._lowres_ssa_anchor_rope_rebase = bool(args.lowres_ssa_anchor_rope_rebase)
            module._lowres_ssa_anchor_rope_rebase_mode = str(args.lowres_ssa_anchor_rope_rebase_mode)
            module.k_cache_raw_even = None
            module.k_cache_raw_odd = None
            module._lowres_ssa_anchor_rebase_events = 0
            module._lowres_ssa_motion_gate_enable = bool(args.lowres_ssa_motion_gate_enable)
            module._lowres_ssa_motion_gate_mode = str(args.lowres_ssa_motion_gate_mode)
            module._lowres_ssa_gate_floor = float(args.lowres_ssa_gate_floor)
            module._lowres_ssa_motion_weight_floor = float(args.lowres_ssa_motion_weight_floor)
            module._lowres_ssa_step_max = int(args.lowres_ssa_step_max)
            module._lowres_ssa_lambda_dc = float(args.lowres_ssa_lambda_dc)
            module._lowres_ssa_lambda_static = float(args.lowres_ssa_lambda_static)
            module._lowres_ssa_motion_quantile = float(args.lowres_ssa_motion_quantile)
            module._lowres_ssa_motion_gamma = float(args.lowres_ssa_motion_gamma)
            module._lowres_ssa_group_gate_strength = float(args.lowres_ssa_group_gate_strength)
            module._lowres_ssa_abs_motion_tau_low = float(args.lowres_ssa_abs_motion_tau_low)
            module._lowres_ssa_abs_motion_tau_high = float(args.lowres_ssa_abs_motion_tau_high)
            module._lowres_ssa_abs_motion_floor = float(args.lowres_ssa_abs_motion_floor)
            module._lowres_ssa_abs_motion_gamma = float(args.lowres_ssa_abs_motion_gamma)
            module._lowres_ssa_prev_group_last_frame_even = {}
            module._lowres_ssa_prev_group_last_frame_odd = {}
            module._lowres_ssa_fused_events = 0
            module._lowres_ssa_shape_mismatch = 0
            module._lowres_ssa_missing_anchor = 0
            module._lowres_ssa_anchor_group_events = 0
            module._lowres_ssa_anchor_token_events = 0
            module._lowres_ssa_step_skipped_events = 0
            module._lowres_ssa_motion_gate_events = 0
            count += 1
    return count


def collect_lowres_ssa_stats(pipe) -> Dict[str, int]:
    transformer = getattr(pipe, 'transformer', None)
    out = {
        'lowres_ssa_module_count': 0,
        'lowres_ssa_fused_events': 0,
        'lowres_ssa_shape_mismatch': 0,
        'lowres_ssa_missing_anchor': 0,
        'lowres_ssa_anchor_group_events': 0,
        'lowres_ssa_anchor_token_events': 0,
        'lowres_ssa_step_skipped_events': 0,
        'lowres_ssa_motion_gate_events': 0,
        'lowres_ssa_anchor_rebase_events': 0,
    }
    if transformer is None:
        return out
    for module in transformer.modules():
        if hasattr(module, '_maybe_lowres_ssa_fuse'):
            out['lowres_ssa_module_count'] += 1
            out['lowres_ssa_fused_events'] += int(getattr(module, '_lowres_ssa_fused_events', 0))
            out['lowres_ssa_shape_mismatch'] += int(getattr(module, '_lowres_ssa_shape_mismatch', 0))
            out['lowres_ssa_missing_anchor'] += int(getattr(module, '_lowres_ssa_missing_anchor', 0))
            out['lowres_ssa_anchor_group_events'] += int(getattr(module, '_lowres_ssa_anchor_group_events', 0))
            out['lowres_ssa_anchor_token_events'] += int(getattr(module, '_lowres_ssa_anchor_token_events', 0))
            out['lowres_ssa_step_skipped_events'] += int(getattr(module, '_lowres_ssa_step_skipped_events', 0))
            out['lowres_ssa_motion_gate_events'] += int(getattr(module, '_lowres_ssa_motion_gate_events', 0))
            out['lowres_ssa_anchor_rebase_events'] += int(getattr(module, '_lowres_ssa_anchor_rebase_events', 0))
    return out

def now() -> str: return time.strftime('%F %T')
def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
def append_csv(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists=path.exists()
    with path.open('a', newline='', encoding='utf-8') as f:
        wr=csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists: wr.writeheader()
        wr.writerow(row); f.flush()
def read_jobs(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]

def main() -> int:
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs_jsonl', required=True); ap.add_argument('--shard_id', type=int, required=True); ap.add_argument('--num_shards', type=int, required=True)
    ap.add_argument('--out_dir', required=True); ap.add_argument('--model_id', required=True)
    ap.add_argument('--shared_schedule_json', required=True); ap.add_argument('--boundary_schedule_json', required=True); ap.add_argument('--boundary_cfg_json', required=True); ap.add_argument('--gcrs_schedule_json', required=True)
    ap.add_argument('--resolution', default='540P'); ap.add_argument('--num_frames', type=int, default=177); ap.add_argument('--base_num_frames', type=int, default=97); ap.add_argument('--overlap_history', type=int, default=17)
    ap.add_argument('--addnoise_condition', type=int, default=20); ap.add_argument('--ar_step', type=int, default=5); ap.add_argument('--causal_block_size', type=int, default=5); ap.add_argument('--num_inference_steps', type=int, default=50)
    ap.add_argument('--shift', type=float, default=8.0); ap.add_argument('--guidance_scale', type=float, default=6.0); ap.add_argument('--fps', type=int, default=24); ap.add_argument('--seed', type=int, default=1024)
    ap.add_argument('--offload', action='store_true'); ap.add_argument('--skip_existing', action='store_true'); ap.add_argument('--event_log_limit', type=int, default=0); ap.add_argument('--feature_dim', type=int, default=32)
    ap.add_argument('--cfg_mode', choices=['baseline','delta_reuse','collect_full','fixed_graph'], default='fixed_graph')
    ap.add_argument('--gate_mode', default='early_acc'); ap.add_argument('--early_protect_until', type=int, default=3); ap.add_argument('--gap_threshold', type=int, default=999); ap.add_argument('--acc_threshold', type=int, default=10); ap.add_argument('--step_threshold', type=int, default=999)
    ap.add_argument('--taylor_alpha', type=float, default=0.0); ap.add_argument('--taylor_clip_rho', type=float, default=0.0); ap.add_argument('--reused_delta_scale', type=float, default=1.0); ap.add_argument('--reused_delta_scale_schedule', default=''); ap.add_argument('--reuse_delta_mode', choices=['last','adaptive_secant','adaptive_blend','norm_trend','freq_anchor','freq_anchor_strong','freq_anchor_adaptive','freq_anchor_norm','freq_anchor_persist','freq_anchor_soft'], default='last')
    ap.add_argument('--lowres_ssa_enable', action='store_true')
    ap.add_argument('--lowres_ssa_pool', type=int, default=4)
    ap.add_argument('--lowres_ssa_lambda', type=float, default=0.25)
    ap.add_argument('--lowres_ssa_clip_rho', type=float, default=0.25)
    ap.add_argument('--lowres_ssa_smooth_kernel', type=int, default=3)
    ap.add_argument('--lowres_ssa_filter_mode', choices=['smooth','fft','fft3d','spectral','freqforcing'], default='smooth')
    ap.add_argument('--lowres_ssa_fft_sigma_t', type=float, default=0.125)
    ap.add_argument('--lowres_ssa_fft_sigma_xy', type=float, default=0.125)
    ap.add_argument('--lowres_ssa_layer_min', type=int, default=0)
    ap.add_argument('--lowres_ssa_layer_max', type=int, default=-1)
    ap.add_argument('--lowres_ssa_disable_cond', action='store_true')
    ap.add_argument('--lowres_ssa_disable_uncond', action='store_true')
    ap.add_argument('--lowres_ssa_anchor_mode', choices=['early','recent','early_recent','current','full','all','all_past'], default='early')
    ap.add_argument('--lowres_ssa_anchor_groups', type=int, default=2)
    ap.add_argument('--lowres_ssa_start_group', type=int, default=1)
    ap.add_argument('--lowres_ssa_anchor_rope_rebase', action='store_true')
    ap.add_argument('--lowres_ssa_anchor_rope_rebase_mode', choices=['prev','window_front','current','original','none','zero'], default='prev')
    ap.add_argument('--lowres_ssa_motion_gate_enable', action='store_true')
    ap.add_argument('--lowres_ssa_motion_gate_mode', choices=['static', 'local', 'hybrid', 'frame_delta', 'raw_frame_delta', 'motioncache', 'motioncache_frame_delta', 'abs_frame_delta', 'frame_delta_abs', 'abs_motion_attenuate', 'motion_attenuate'], default='static')
    ap.add_argument('--lowres_ssa_gate_floor', type=float, default=0.05)
    ap.add_argument('--lowres_ssa_motion_weight_floor', type=float, default=0.05)
    ap.add_argument('--lowres_ssa_step_max', type=int, default=-1)
    ap.add_argument('--lowres_ssa_lambda_dc', type=float, default=0.08)
    ap.add_argument('--lowres_ssa_lambda_static', type=float, default=0.30)
    ap.add_argument('--lowres_ssa_motion_quantile', type=float, default=0.85)
    ap.add_argument('--lowres_ssa_motion_gamma', type=float, default=1.0)
    ap.add_argument('--lowres_ssa_group_gate_strength', type=float, default=0.5)
    ap.add_argument('--lowres_ssa_abs_motion_tau_low', type=float, default=0.05)
    ap.add_argument('--lowres_ssa_abs_motion_tau_high', type=float, default=0.15)
    ap.add_argument('--lowres_ssa_abs_motion_floor', type=float, default=0.20)
    ap.add_argument('--lowres_ssa_abs_motion_gamma', type=float, default=1.0)
    args=ap.parse_args()
    out_dir=Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    status_path=out_dir/'status.json'; write_json(out_dir/'args.json', vars(args))
    try:
        all_jobs=read_jobs(Path(args.jobs_jsonl)); jobs=[j for idx,j in enumerate(all_jobs) if idx % args.num_shards == args.shard_id]
        shared_nodes=runner.load_shared_nodes(Path(args.shared_schedule_json)); boundary_nodes=runner.load_shared_nodes(Path(args.boundary_schedule_json)); boundary_cfg_nodes=runner.load_shared_nodes(Path(args.boundary_cfg_json))
        gcrs=json.load(open(args.gcrs_schedule_json, encoding='utf-8')); refresh_set=set(int(x) for x in gcrs['refresh_nodes'])
        height,width=mod.get_resolution(args.resolution)
        write_json(status_path, {'status':'loading_model','started_at':now(),'num_jobs':len(jobs),'shard_id':args.shard_id})
        pipe=mod.init_copy_exact_pipe(args.model_id, offload=args.offload)
        lowres_module_count = configure_lowres_ssa(pipe, args)
        write_json(out_dir/'lowres_ssa_config.json', {
            'lowres_ssa_enable': bool(args.lowres_ssa_enable),
            'lowres_ssa_module_count': int(lowres_module_count),
            'lowres_ssa_pool': int(args.lowres_ssa_pool),
            'lowres_ssa_lambda': float(args.lowres_ssa_lambda),
            'lowres_ssa_clip_rho': float(args.lowres_ssa_clip_rho),
            'lowres_ssa_smooth_kernel': int(args.lowres_ssa_smooth_kernel),
            'lowres_ssa_filter_mode': str(args.lowres_ssa_filter_mode),
            'lowres_ssa_fft_sigma_t': float(args.lowres_ssa_fft_sigma_t),
            'lowres_ssa_fft_sigma_xy': float(args.lowres_ssa_fft_sigma_xy),
            'lowres_ssa_layer_min': int(args.lowres_ssa_layer_min),
            'lowres_ssa_layer_max': int(args.lowres_ssa_layer_max),
            'lowres_ssa_apply_cond': not bool(args.lowres_ssa_disable_cond),
            'lowres_ssa_apply_uncond': not bool(args.lowres_ssa_disable_uncond),
            'lowres_ssa_anchor_mode': str(args.lowres_ssa_anchor_mode),
            'lowres_ssa_anchor_groups': int(args.lowres_ssa_anchor_groups),
            'lowres_ssa_start_group': int(args.lowres_ssa_start_group),
            'lowres_ssa_anchor_rope_rebase': bool(args.lowres_ssa_anchor_rope_rebase),
            'lowres_ssa_anchor_rope_rebase_mode': str(args.lowres_ssa_anchor_rope_rebase_mode),
            'lowres_ssa_motion_gate_enable': bool(args.lowres_ssa_motion_gate_enable),
            'lowres_ssa_motion_gate_mode': str(args.lowres_ssa_motion_gate_mode),
            'lowres_ssa_gate_floor': float(args.lowres_ssa_gate_floor),
            'lowres_ssa_motion_weight_floor': float(args.lowres_ssa_motion_weight_floor),
            'lowres_ssa_step_max': int(args.lowres_ssa_step_max),
            'lowres_ssa_lambda_dc': float(args.lowres_ssa_lambda_dc),
            'lowres_ssa_lambda_static': float(args.lowres_ssa_lambda_static),
            'lowres_ssa_motion_quantile': float(args.lowres_ssa_motion_quantile),
            'lowres_ssa_motion_gamma': float(args.lowres_ssa_motion_gamma),
            'lowres_ssa_group_gate_strength': float(args.lowres_ssa_group_gate_strength),
            'lowres_ssa_abs_motion_tau_low': float(args.lowres_ssa_abs_motion_tau_low),
            'lowres_ssa_abs_motion_tau_high': float(args.lowres_ssa_abs_motion_tau_high),
            'lowres_ssa_abs_motion_floor': float(args.lowres_ssa_abs_motion_floor),
            'lowres_ssa_abs_motion_gamma': float(args.lowres_ssa_abs_motion_gamma),
        })
        runner.run_firstgroupdeal_video._fixed_refresh_event_indices=refresh_set
        runner.run_firstgroupdeal_video._event_log_limit=int(args.event_log_limit)
        runner.run_firstgroupdeal_video._feature_dim=int(args.feature_dim)
        done=0; skipped=0
        for local_idx, job in enumerate(jobs):
            out_path=Path(job['out_path']); meta_path=out_dir/'job_meta'/f"job_{int(job['job_index']):05d}_{job['dim']}_{int(job['prompt_index_in_dim']):04d}.json"
            row_base={'global_job_index':int(job['job_index']),'local_index':local_idx,'dim':job['dim'],'prompt_index_in_dim':int(job['prompt_index_in_dim']),'output_path':str(out_path),'short_prompt':job['naming_prompt'],'seed':int(args.seed)}
            if args.skip_existing and out_path.exists() and out_path.stat().st_size>0:
                skipped+=1; done+=1
                append_csv(out_dir/'timing_rows.csv',{**row_base,'status':'skipped_existing','elapsed_sec':0.0,'cond_calls':None,'uncond_calls':None,'uncond_reuse_calls':None,'lowres_ssa_module_count':None,'lowres_ssa_fused_events':None,'lowres_ssa_shape_mismatch':None,'lowres_ssa_missing_anchor':None,'lowres_ssa_anchor_group_events':None,'lowres_ssa_anchor_token_events':None,'finished_at':now()})
                write_json(status_path, {'status':'running','shard_id':args.shard_id,'done':done,'skipped':skipped,'num_jobs':len(jobs),'last':'skipped','updated_at':now()}); continue
            write_json(status_path, {'status':'running','shard_id':args.shard_id,'done':done,'skipped':skipped,'num_jobs':len(jobs),'current_job':row_base,'updated_at':now()})
            video, elapsed, stats=runner.run_firstgroupdeal_video(
                pipe, prompt=job['prompt'], shared_nodes=shared_nodes, boundary_nodes=boundary_nodes, boundary_cfg_nodes=boundary_cfg_nodes, mode='boundary_schedule',
                height=height, width=width, num_frames=args.num_frames, base_num_frames=args.base_num_frames, overlap_history=args.overlap_history, addnoise_condition=args.addnoise_condition,
                ar_step=args.ar_step, causal_block_size=args.causal_block_size, num_inference_steps=args.num_inference_steps, shift=args.shift, guidance_scale=args.guidance_scale, fps=args.fps, seed=args.seed,
                cfg_mode=args.cfg_mode, gate_mode=args.gate_mode, early_protect_until=args.early_protect_until, gap_threshold=args.gap_threshold, acc_threshold=args.acc_threshold, step_threshold=args.step_threshold,
                taylor_alpha=args.taylor_alpha, taylor_clip_rho=args.taylor_clip_rho, reused_delta_scale=args.reused_delta_scale, reused_delta_scale_schedule=args.reused_delta_scale_schedule, reuse_delta_mode=args.reuse_delta_mode)
            runner.save_video(out_path, video, args.fps)
            stats.update(collect_lowres_ssa_stats(pipe))
            stats_light=dict(stats); stats_light['events']=stats_light.get('events',[])[:8]; stats_light['cfg_event_records']=[]
            row={**row_base,'status':'done','elapsed_sec':float(elapsed),'cond_calls':int(stats.get('cond_calls',-1)),'uncond_calls':int(stats.get('uncond_calls',-1)),'uncond_reuse_calls':int(stats.get('uncond_reuse_calls',-1)),'lowres_ssa_module_count':int(stats.get('lowres_ssa_module_count',-1)),'lowres_ssa_fused_events':int(stats.get('lowres_ssa_fused_events',-1)),'lowres_ssa_shape_mismatch':int(stats.get('lowres_ssa_shape_mismatch',-1)),'lowres_ssa_missing_anchor':int(stats.get('lowres_ssa_missing_anchor',-1)),'lowres_ssa_anchor_group_events':int(stats.get('lowres_ssa_anchor_group_events',-1)),'lowres_ssa_anchor_token_events':int(stats.get('lowres_ssa_anchor_token_events',-1)),'anchor_full_events':int(stats.get('anchor_full_events',-1)),'anchor_jvp_events':int(stats.get('anchor_jvp_events',-1)),'later_full_events':int(stats.get('later_full_events',-1)),'later_jvp_events':int(stats.get('later_jvp_events',-1)),'finished_at':now()}
            append_csv(out_dir/'timing_rows.csv', row); write_json(meta_path, {'job':job,'row':row,'stats':stats_light})
            done+=1; write_json(status_path, {'status':'running','shard_id':args.shard_id,'done':done,'skipped':skipped,'num_jobs':len(jobs),'last_job':row_base,'updated_at':now()})
            del video; gc.collect(); torch.cuda.empty_cache()
        write_json(status_path, {'status':'done','finished_at':now(),'num_jobs':len(jobs),'done':done,'skipped':skipped,'shard_id':args.shard_id}); return 0
    except Exception as e:
        tb=traceback.format_exc(); (out_dir/'traceback.txt').write_text(tb, encoding='utf-8'); write_json(status_path, {'status':'failed','error':str(e),'finished_at':now()}); print(tb, file=sys.stderr); return 1
if __name__=='__main__': raise SystemExit(main())
