"""Frozen generation settings shared by inference and full VBench generation."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHARED = ROOT / "schedules/shared_schedule_section66.json"
FIRST = ROOT / "schedules/selected_boundary_schedule_p66.json"
ATGS = ROOT / "schedules/gcrs_k72_add36_47.json"
BOUNDARY_CFG = ROOT / "schedules/boundary_cfg_nodes.json"
PROMPTS = ROOT / "data/calibration_prompts.txt"

VIDEO = {
    "resolution": "540P", "num_frames": 177, "base_num_frames": 97,
    "overlap_history": 17, "addnoise_condition": 20, "ar_step": 5,
    "causal_block_size": 5, "num_inference_steps": 50, "shift": 8.0,
    "guidance_scale": 6.0, "fps": 24, "seed": 123,
}
GUIDANCE = {
    "event_log_limit": 0, "feature_dim": 32, "cfg_mode": "fixed_graph",
    "gate_mode": "early_acc", "early_protect_until": 3, "gap_threshold": 999,
    "acc_threshold": 10, "step_threshold": 999, "taylor_alpha": 0.0,
    "taylor_clip_rho": 0.0, "reused_delta_scale": 1.0,
    "reused_delta_scale_schedule": "", "reuse_delta_mode": "freq_anchor_strong",
}
SSC = {
    "lowres_ssa_pool": 4, "lowres_ssa_lambda": 0.40, "lowres_ssa_clip_rho": 0.25,
    "lowres_ssa_smooth_kernel": 3, "lowres_ssa_layer_min": 22,
    "lowres_ssa_layer_max": 31, "lowres_ssa_anchor_mode": "early",
    "lowres_ssa_anchor_groups": 1, "lowres_ssa_start_group": 1,
    "lowres_ssa_motion_gate_mode": "abs_frame_delta", "lowres_ssa_gate_floor": 0.05,
    "lowres_ssa_motion_weight_floor": 0.05, "lowres_ssa_step_max": -1,
    "lowres_ssa_lambda_dc": 0.08, "lowres_ssa_lambda_static": 0.30,
    "lowres_ssa_motion_quantile": 0.85, "lowres_ssa_motion_gamma": 1.0,
    "lowres_ssa_group_gate_strength": 0.5, "lowres_ssa_abs_motion_tau_low": 0.08,
    "lowres_ssa_abs_motion_tau_high": 0.20, "lowres_ssa_abs_motion_floor": 0.25,
    "lowres_ssa_abs_motion_gamma": 1.0,
}
DIMENSIONS = [
    "subject_consistency", "background_consistency", "temporal_flickering",
    "motion_smoothness", "dynamic_degree", "aesthetic_quality", "imaging_quality",
    "object_class", "multiple_objects", "human_action", "color",
    "spatial_relationship", "scene", "appearance_style", "temporal_style",
    "overall_consistency",
]


def cli_options(values):
    return [part for key, value in values.items() for part in ("--" + key, str(value))]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def fresh_directory(path):
    path = Path(path).expanduser().resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Use a new output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def check_backend():
    backend = Path(os.environ.get(
        "SKYREELS_REPO", str(ROOT / "third_party/FlowCache/FlowCache4SkyReels-V2"),
    )).expanduser().resolve()
    installed = backend / "skyreels_v2_infer/modules/transformer_flowcache.py"
    source = ROOT / "skyreels/transformer_trac.py"
    if not installed.is_file() or hashlib.sha256(installed.read_bytes()).digest() != hashlib.sha256(source.read_bytes()).digest():
        raise RuntimeError("Install skyreels/transformer_trac.py in the backend as shown in README.md.")
    return backend


def add_schedules(parser, include_atgs=True):
    parser.add_argument("--shared_schedule", type=Path, default=SHARED)
    parser.add_argument("--first_schedule", type=Path, default=FIRST)
    if include_atgs:
        parser.add_argument("--atgs_schedule", type=Path, default=ATGS)


def nodes(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    return [int(x) for x in obj["nodes"]]


def generate_jobs(args, jobs, out_dir):
    check_backend()
    manifest = Path(out_dir) / "jobs.jsonl"
    manifest.write_text("".join(json.dumps(j, ensure_ascii=True) + "\n" for j in jobs), encoding="utf-8")
    config = {
        "jobs_jsonl": manifest, "out_dir": out_dir, "model_id": args.model_id,
        "shard_id": 0, "num_shards": 1, "shared_schedule_json": args.shared_schedule,
        "boundary_schedule_json": args.first_schedule, "boundary_cfg_json": BOUNDARY_CFG,
        "gcrs_schedule_json": args.atgs_schedule, **VIDEO, **GUIDANCE, **SSC,
    }
    command = [sys.executable, "-B", str(ROOT / "runtime/generate.py"), *cli_options(config),
               "--lowres_ssa_enable", "--lowres_ssa_disable_uncond", "--lowres_ssa_motion_gate_enable"]
    if args.offload:
        command.append("--offload")
    subprocess.run(command, check=True)
