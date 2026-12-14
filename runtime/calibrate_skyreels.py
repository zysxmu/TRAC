#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

# Make sibling imports work when this script is executed as `python meancache_exp/...`.
THIS_DIR = Path(__file__).resolve().parent
from backend import REPO_ROOT
ROOT_DIR = REPO_ROOT
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from skyreels_v2_infer import DiffusionForcingPipeline
from skyreels_v2_infer.scheduler.fm_solvers_unipc import FlowUniPCMultistepScheduler

from meancache_core import compute_triplet_edge_stats_from_trace, parse_int_list


NEGATIVE_PROMPT = (
    "\u8272\u8c03\u8273\u4e3d\uff0c\u8fc7\u66dd\uff0c\u9759\u6001\uff0c\u7ec6\u8282\u6a21\u7cca\u4e0d\u6e05\uff0c\u5b57\u5e55\uff0c\u98ce\u683c\uff0c\u4f5c\u54c1\uff0c\u753b\u4f5c\uff0c\u753b\u9762\uff0c\u9759\u6b62\uff0c\u6574\u4f53\u53d1\u7070\uff0c"
    "\u6700\u5dee\u8d28\u91cf\uff0c\u4f4e\u8d28\u91cf\uff0cJPEG\u538b\u7f29\u6b8b\u7559\uff0c\u4e11\u964b\u7684\uff0c\u6b8b\u7f3a\u7684\uff0c\u591a\u4f59\u7684\u624b\u6307\uff0c\u753b\u5f97\u4e0d\u597d\u7684\u624b\u90e8\uff0c"
    "\u753b\u5f97\u4e0d\u597d\u7684\u8138\u90e8\uff0c\u7578\u5f62\u7684\uff0c\u6bc1\u5bb9\u7684\uff0c\u5f62\u6001\u7578\u5f62\u7684\u80a2\u4f53\uff0c\u624b\u6307\u878d\u5408\uff0c\u9759\u6b62\u4e0d\u52a8\u7684\u753b\u9762\uff0c"
    "\u6742\u4e71\u7684\u80cc\u666f\uff0c\u4e09\u6761\u817f\uff0c\u80cc\u666f\u4eba\u5f88\u591a\uff0c\u5012\u7740\u8d70"
)


def read_prompts(path: str | Path) -> List[str]:
    p = Path(path)
    return [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_resolution(resolution: str) -> Tuple[int, int]:
    if resolution == "540P":
        return 544, 960
    if resolution == "720P":
        return 720, 1280
    raise ValueError(f"Unsupported resolution: {resolution}")


def tensor_mean_abs(x: torch.Tensor) -> float:
    return float(x.float().abs().mean().detach().cpu())


def tensor_rms(x: torch.Tensor) -> float:
    xf = x.float()
    return float(torch.sqrt(torch.mean(xf * xf)).detach().cpu())


def tensor_cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float((torch.dot(af, bf) / (torch.norm(af) * torch.norm(bf) + eps)).detach().cpu())


def sanity_step_record(
    step: int,
    z_before: torch.Tensor,
    v_pred: torch.Tensor,
    z_after_unipc: torch.Tensor,
    sigma_i: float,
    sigma_next: float,
) -> Dict[str, Any]:
    delta = float(sigma_next - sigma_i)
    # z, v here are full latent tensors [C,F,H,W].
    zf = z_before.float()
    vf = v_pred.float()
    aft = z_after_unipc.float()
    plus = zf + delta * vf
    minus = zf - delta * vf
    err_plus = tensor_mean_abs(aft - plus)
    err_minus = tensor_mean_abs(aft - minus)
    unipc_step = aft - zf
    euler_step = delta * vf
    return {
        "step": int(step),
        "sigma_i": float(sigma_i),
        "sigma_next": float(sigma_next),
        "delta": float(delta),
        "err_plus_l1": float(err_plus),
        "err_minus_l1": float(err_minus),
        "plus_better": bool(err_plus < err_minus),
        "err_plus_over_minus": float(err_plus / (err_minus + 1e-12)),
        "unipc_step_l1": tensor_mean_abs(unipc_step),
        "euler_step_l1": tensor_mean_abs(euler_step),
        "unipc_step_rms": tensor_rms(unipc_step),
        "euler_step_rms": tensor_rms(euler_step),
        "step_cosine_unipc_vs_euler": tensor_cosine(unipc_step, euler_step),
        "v_pred_l1": tensor_mean_abs(vf),
        "z_l1": tensor_mean_abs(zf),
    }


def summarize_sanity(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {"num_steps": 0, "recommendation": "no_records"}
    def mean_key(k: str) -> float:
        return float(np.mean([float(r[k]) for r in records]))
    plus_better_rate = float(np.mean([1.0 if r["plus_better"] else 0.0 for r in records]))
    mean_cos = mean_key("step_cosine_unipc_vs_euler")
    summary = {
        "num_steps": len(records),
        "plus_better_rate": plus_better_rate,
        "mean_err_plus_l1": mean_key("err_plus_l1"),
        "mean_err_minus_l1": mean_key("err_minus_l1"),
        "mean_err_plus_over_minus": mean_key("err_plus_over_minus"),
        "mean_unipc_step_l1": mean_key("unipc_step_l1"),
        "mean_euler_step_l1": mean_key("euler_step_l1"),
        "mean_step_cosine_unipc_vs_euler": mean_cos,
        "mean_v_pred_l1": mean_key("v_pred_l1"),
        "mean_z_l1": mean_key("z_l1"),
    }
    if plus_better_rate >= 0.8 and mean_cos > 0.0:
        rec = "raw_velocity_sigma_plus_ok"
    elif plus_better_rate <= 0.2:
        rec = "maybe_sign_flipped_or_time_wrong"
    else:
        rec = "ambiguous_check_sigma_time_and_solver_gap"
    summary["recommendation"] = rec
    return summary


def make_sample_schedulers(latent_length: int, num_inference_steps: int, device: torch.device, shift: float) -> List[FlowUniPCMultistepScheduler]:
    schedulers: List[FlowUniPCMultistepScheduler] = []
    for _ in range(latent_length):
        s = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
        s.set_timesteps(num_inference_steps, device=device, shift=shift)
        schedulers.append(s)
    return schedulers


def run_dense_trace_one_prompt(
    pipe: DiffusionForcingPipeline,
    prompt: str,
    negative_prompt: str,
    *,
    height: int,
    width: int,
    num_frames: int,
    num_inference_steps: int,
    shift: float,
    guidance_scale: float,
    generator: torch.Generator,
    base_num_frames: int,
    ar_step: int,
    causal_block_size: int,
    fps: int,
    offload: bool,
    collect_cpu_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run original SkyReels/UniPC dense denoising and collect z/v trace.

    This is a t2v-only calibration path. For v1 we intentionally focus on short,
    synchronized denoising (`ar_step=0`, `num_frames <= base_num_frames`).
    """
    if ar_step != 0:
        raise ValueError("calibrate_skyreels.py v1 expects --ar_step 0 for synchronized short-video calibration")
    if num_frames > base_num_frames:
        raise ValueError("calibrate_skyreels.py v1 expects num_frames <= base_num_frames")

    latent_height = height // 8
    latent_width = width // 8
    latent_length = (num_frames - 1) // 4 + 1
    base_latent_length = (base_num_frames - 1) // 4 + 1
    if base_latent_length != latent_length:
        raise ValueError(f"Expected base latent length {base_latent_length} == latent_length {latent_length} in v1")

    pipe._guidance_scale = guidance_scale
    # Ensure feature-cache options are off unless user explicitly modifies original modules elsewhere.
    pipe.transformer.use_kvrange = False
    pipe.transformer.use_compress = False

    # Text encoding mirrors DiffusionForcingPipeline.__call__.
    pipe.text_encoder.to(pipe.device)
    prompt_embeds = pipe.text_encoder.encode(prompt).to(pipe.transformer.dtype)
    if pipe.do_classifier_free_guidance:
        negative_prompt_embeds = pipe.text_encoder.encode(negative_prompt).to(pipe.transformer.dtype)
    else:
        negative_prompt_embeds = None
    if offload:
        pipe.text_encoder.cpu()
        torch.cuda.empty_cache()

    pipe.scheduler.set_timesteps(num_inference_steps, device=prompt_embeds.device, shift=shift)
    init_timesteps = pipe.scheduler.timesteps
    if causal_block_size is None:
        causal_block_size = pipe.transformer.num_frame_per_block

    # The FlowCache-modified transformer keeps per-group counters even when
    # teacache is disabled. The original long-video path initializes these
    # fields before denoising; the short-video path in the pipeline relies on
    # prior/default state. For this isolated calibration runner we initialize
    # them explicitly to avoid touching the main code.
    if latent_length % pipe.transformer.group_size != 0:
        # Fall back to one group per latent frame if the default grouping is incompatible.
        pipe.transformer.group_size = causal_block_size
    if latent_length % pipe.transformer.group_size != 0:
        raise RuntimeError(
            f"latent_length={latent_length} is not divisible by transformer.group_size={pipe.transformer.group_size}"
        )
    pipe.transformer.num_groups = latent_length // pipe.transformer.group_size
    pipe.transformer.overlap = False
    pipe.transformer.overlap_frames = 0
    pipe.transformer.inference_steps = num_inference_steps
    pipe.transformer.clear_teacache()
    if hasattr(pipe.transformer, "kv_cluster"):
        pipe.transformer.kv_cluster.clean_chunk_idx_even = []
        pipe.transformer.kv_cluster.clean_chunk_idx_odd = []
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

    fps_embeds = [fps] * prompt_embeds.shape[0]
    fps_embeds = [0 if i == 16 else 1 for i in fps_embeds]

    transformer_dtype = pipe.transformer.dtype
    latent_shape = [16, latent_length, latent_height, latent_width]
    latents = pipe.prepare_latents(latent_shape, dtype=transformer_dtype, device=prompt_embeds.device, generator=generator)
    latents = [latents]

    step_matrix, _, step_update_mask, valid_interval = pipe.generate_timestep_matrix(
        latent_length,
        init_timesteps,
        base_latent_length,
        ar_step,
        0,
        causal_block_size,
    )
    if len(step_matrix) != num_inference_steps:
        raise RuntimeError(f"Expected {num_inference_steps} rows in step_matrix, got {len(step_matrix)}")
    if not torch.all(step_update_mask):
        raise RuntimeError("v1 synchronized calibration expected all frames to update at every step")
    if any((s != 0 or e != latent_length) for s, e in valid_interval):
        raise RuntimeError(f"v1 synchronized calibration expected valid_interval=(0,{latent_length}) every step, got {valid_interval[:3]}")

    sample_schedulers = make_sample_schedulers(latent_length, num_inference_steps, prompt_embeds.device, shift)
    sigmas = sample_schedulers[0].sigmas.detach().cpu().float().numpy().astype(np.float32)
    timesteps = sample_schedulers[0].timesteps.detach().cpu().long().numpy().astype(np.int64)
    if len(sigmas) != num_inference_steps + 1:
        raise RuntimeError(f"Expected sigmas length {num_inference_steps + 1}, got {len(sigmas)}")

    pipe.transformer.to(pipe.device)
    z_trace: List[torch.Tensor] = []
    v_trace: List[torch.Tensor] = []
    sanity_records: List[Dict[str, Any]] = []

    for i, timestep_i in enumerate(tqdm(step_matrix, desc="dense trace", leave=False)):
        update_mask_i = step_update_mask[i]
        valid_interval_start, valid_interval_end = valid_interval[i]
        timestep = timestep_i[None, valid_interval_start:valid_interval_end].clone()
        latent_model_input = [latents[0][:, valid_interval_start:valid_interval_end, :, :].clone()]

        z_before = latents[0].detach().clone()
        if not pipe.do_classifier_free_guidance:
            v_pred = pipe.transformer(
                torch.stack([latent_model_input[0]]),
                t=timestep,
                context=prompt_embeds,
                fps=fps_embeds,
                update_mask_i=update_mask_i,
            )[0]
        else:
            v_cond = pipe.transformer(
                torch.stack([latent_model_input[0]]),
                t=timestep,
                context=prompt_embeds,
                fps=fps_embeds,
                update_mask_i=update_mask_i,
            )[0]
            v_uncond = pipe.transformer(
                torch.stack([latent_model_input[0]]),
                t=timestep,
                context=negative_prompt_embeds,
                fps=fps_embeds,
                update_mask_i=update_mask_i,
            )[0]
            v_pred = v_uncond + guidance_scale * (v_cond - v_uncond)

        # For v1 valid interval is full latent. Keep the variable name explicit.
        v_full = v_pred.detach().clone()

        for idx in range(valid_interval_start, valid_interval_end):
            if update_mask_i[idx].item():
                latents[0][:, idx] = sample_schedulers[idx].step(
                    v_pred[:, idx - valid_interval_start],
                    timestep_i[idx],
                    latents[0][:, idx],
                    return_dict=False,
                    generator=generator,
                )[0]

        z_after = latents[0].detach().clone()
        z_trace.append(z_before.to("cpu", dtype=collect_cpu_dtype))
        v_trace.append(v_full.to("cpu", dtype=collect_cpu_dtype))
        sanity_records.append(
            sanity_step_record(
                i,
                z_before,
                v_full,
                z_after,
                float(sigmas[i]),
                float(sigmas[i + 1]),
            )
        )
        del z_before, z_after, v_full, v_pred, latent_model_input
        if pipe.do_classifier_free_guidance:
            del v_cond, v_uncond

    z_trace.append(latents[0].detach().clone().to("cpu", dtype=collect_cpu_dtype))
    sanity = {
        "summary": summarize_sanity(sanity_records),
        "steps": sanity_records,
    }

    if offload:
        pipe.transformer.cpu()
        torch.cuda.empty_cache()
    del latents
    gc.collect()
    return z_trace, v_trace, sigmas, timesteps, sanity


def save_edge_stats_npz(
    out_path: Path,
    edge_stats: Dict[str, np.ndarray],
    *,
    sigmas: np.ndarray,
    timesteps: np.ndarray,
    meta: Dict[str, Any],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, Any] = dict(edge_stats)
    arrays["sigmas"] = np.asarray(sigmas, dtype=np.float32)
    arrays["timesteps"] = np.asarray(timesteps, dtype=np.int64)
    arrays["meta_json"] = np.asarray(json.dumps(meta, ensure_ascii=False))
    np.savez_compressed(out_path, **arrays)


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline dense SkyReels calibration for robust MeanCache schedule v1.")
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--prompt_file", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--log_dir", required=True)
    ap.add_argument("--resolution", choices=["540P", "720P"], default="540P")
    ap.add_argument("--num_frames", type=int, default=97)
    ap.add_argument("--base_num_frames", type=int, default=97)
    ap.add_argument("--ar_step", type=int, default=0)
    ap.add_argument("--causal_block_size", type=int, default=1)
    ap.add_argument("--num_inference_steps", type=int, default=50)
    ap.add_argument("--shift", type=float, default=8.0)
    ap.add_argument("--guidance_scale", type=float, default=6.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1024)
    ap.add_argument("--fixed_seed", action="store_true", help="Use same seed for every prompt, matching fixed eval protocol")
    ap.add_argument("--start_index", type=int, default=0)
    ap.add_argument("--max_prompts", type=int, default=None)
    ap.add_argument("--k_candidates", default="1,2,4,5")
    ap.add_argument("--max_jump", type=int, default=8)
    ap.add_argument("--metric_device", default="cuda")
    ap.add_argument("--metric_dtype", choices=["float32", "float16"], default="float32")
    ap.add_argument("--collect_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="Only inspect prompts/config; do not load model")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    log_dir = Path(args.log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    prompts_all = read_prompts(args.prompt_file)
    prompts = prompts_all[args.start_index :]
    if args.max_prompts is not None:
        prompts = prompts[: args.max_prompts]
    if not prompts:
        raise SystemExit("No prompts selected")

    height, width = get_resolution(args.resolution)
    k_candidates = parse_int_list(args.k_candidates)
    collect_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.collect_dtype]

    run_meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_id": args.model_id,
        "prompt_file": args.prompt_file,
        "num_selected_prompts": len(prompts),
        "resolution": args.resolution,
        "height": height,
        "width": width,
        "num_frames": args.num_frames,
        "base_num_frames": args.base_num_frames,
        "ar_step": args.ar_step,
        "causal_block_size": args.causal_block_size,
        "num_inference_steps": args.num_inference_steps,
        "shift": args.shift,
        "guidance_scale": args.guidance_scale,
        "fps": args.fps,
        "seed": args.seed,
        "fixed_seed": bool(args.fixed_seed),
        "k_candidates": k_candidates,
        "max_jump": args.max_jump,
        "metric_device": args.metric_device,
        "metric_dtype": args.metric_dtype,
        "collect_dtype": args.collect_dtype,
        "offload": bool(args.offload),
        "v1_scope": "offline dense UniPC teacher; raw CFG transformer output as flow velocity; sigma time; fixed online schedule later",
    }
    (log_dir / "run_meta.json").write_text(json.dumps(run_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(run_meta, ensure_ascii=False, indent=2))

    if args.dry_run:
        for i, p in enumerate(prompts):
            print(f"[{i}] {p[:180]}")
        return

    device = torch.device("cuda")
    set_seed(args.seed)
    print("Loading DiffusionForcingPipeline...")
    pipe = DiffusionForcingPipeline(
        args.model_id,
        dit_path=args.model_id,
        device=device,
        weight_dtype=torch.bfloat16,
        use_usp=False,
        offload=args.offload,
        use_kvrange=False,
    )
    print("Pipeline loaded.")

    for local_i, prompt in enumerate(prompts):
        prompt_index = args.start_index + local_i
        out_path = out_dir / f"prompt_{prompt_index:04d}_edges.npz"
        log_path = log_dir / f"prompt_{prompt_index:04d}_sanity.json"
        if args.skip_existing and out_path.exists() and log_path.exists():
            print(f"[{prompt_index}] skip existing {out_path}")
            continue
        seed = args.seed if args.fixed_seed else args.seed + prompt_index
        set_seed(seed)
        generator = torch.Generator(device=device).manual_seed(seed)
        print(f"[{prompt_index}] seed={seed} prompt={prompt[:180]!r}")
        t0 = time.time()
        try:
            z_trace, v_trace, sigmas, timesteps, sanity = run_dense_trace_one_prompt(
                pipe,
                prompt,
                NEGATIVE_PROMPT,
                height=height,
                width=width,
                num_frames=args.num_frames,
                num_inference_steps=args.num_inference_steps,
                shift=args.shift,
                guidance_scale=args.guidance_scale,
                generator=generator,
                base_num_frames=args.base_num_frames,
                ar_step=args.ar_step,
                causal_block_size=args.causal_block_size,
                fps=args.fps,
                offload=args.offload,
                collect_cpu_dtype=collect_dtype,
            )
            print(f"[{prompt_index}] dense trace collected; sanity summary: {sanity['summary']}")

            edge_stats = compute_triplet_edge_stats_from_trace(
                z_trace,
                v_trace,
                sigmas,
                k_candidates=k_candidates,
                max_jump=args.max_jump,
                device=args.metric_device,
                metric_dtype=args.metric_dtype,
            )
            elapsed = time.time() - t0
            meta = dict(run_meta)
            meta.update({
                "prompt_index": prompt_index,
                "prompt": prompt,
                "seed_used": seed,
                "elapsed_sec": elapsed,
                "num_edges": int(edge_stats["edge_keys"].shape[0]),
                "sanity_summary": sanity["summary"],
            })
            save_edge_stats_npz(out_path, edge_stats, sigmas=sigmas, timesteps=timesteps, meta=meta)
            log_obj = {"meta": meta, "sanity": sanity}
            log_path.write_text(json.dumps(log_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[{prompt_index}] saved {edge_stats['edge_keys'].shape[0]} edges -> {out_path}; elapsed={elapsed:.1f}s")
        finally:
            # Aggressively free prompt-local traces before the next prompt.
            for name in ["z_trace", "v_trace", "edge_stats"]:
                if name in locals():
                    try:
                        del locals()[name]
                    except Exception:
                        pass
            gc.collect()
            torch.cuda.empty_cache()

    print("Calibration complete.")


if __name__ == "__main__":
    main()
