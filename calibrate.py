"""Collect RCS observations, select RCS paths, then calibrate ATGS."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from trac_config import (BOUNDARY_CFG, PROMPTS, ROOT, VIDEO, add_schedules,
                         check_backend, cli_options, fresh_directory, nodes, write_json)


def collect_atgs(args, out):
    check_backend()
    sys.path.insert(0, str(ROOT / "runtime"))
    import run_firstgroup_proxy30_gcrs_v2_taylorfixed as runner

    shared, first = nodes(args.shared_schedule), nodes(args.first_schedule)
    boundary_cfg = nodes(BOUNDARY_CFG)
    prompts = runner.mod.read_prompts(args.prompt_file)
    pipe = runner.mod.init_copy_exact_pipe(args.model_id, offload=args.offload)
    fn = runner.run_firstgroupdeal_video
    fn._fixed_refresh_event_indices = set()
    fn._event_log_limit = 20000
    fn._feature_dim = 128
    height, width = runner.mod.get_resolution(VIDEO["resolution"])
    config = {k: v for k, v in VIDEO.items() if k != "resolution"}
    records = []
    for index in args.prompt_ids:
        _, elapsed, stats = fn(
            pipe, prompt=prompts[index], shared_nodes=shared, boundary_nodes=first,
            boundary_cfg_nodes=boundary_cfg, mode="boundary_schedule", height=height,
            width=width, **config, cfg_mode="collect_full", gate_mode="early_acc",
            early_protect_until=3, gap_threshold=999, acc_threshold=10, step_threshold=999,
            taylor_alpha=0.0, taylor_clip_rho=0.0, reused_delta_scale=1.0,
            reused_delta_scale_schedule="", reuse_delta_mode="last",
        )
        record = {"prompt_index": index, "elapsed_sec": elapsed,
                  "cond_calls": stats["cond_calls"], "uncond_calls": stats["uncond_calls"],
                  "cfg_event_records": stats["cfg_event_records"]}
        if len(record["cfg_event_records"]) != record["cond_calls"]:
            raise RuntimeError("Incomplete ATGS event collection.")
        records.append(record)
        write_json(out / "summary.json", {"branch_stats_by_prompt": records})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["rcs", "atgs"])
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--prompt_file", type=Path, default=PROMPTS)
    parser.add_argument("--prompt_ids", default=",".join(map(str, range(3, 23))))
    parser.add_argument("--offload", action="store_true")
    add_schedules(parser, include_atgs=False)
    args = parser.parse_args()
    args.prompt_ids = [int(x) for x in args.prompt_ids.split(",") if x.strip()]
    if not args.prompt_ids:
        parser.error("At least one calibration prompt is required.")
    out = fresh_directory(args.out_dir)
    ids = ",".join(map(str, args.prompt_ids))
    if args.stage == "rcs":
        check_backend()
        options = {"model_id": args.model_id, "prompt_file": args.prompt_file,
                   "out_dir": out / "observer", "prompt_indices": ids,
                   "max_prompts": len(args.prompt_ids), "candidate_jump_lengths": "1,2,3,4,5,6,7,8",
                   "max_group_rows_per_seg": 999, **VIDEO}
        subprocess.run([sys.executable, "-B", str(ROOT / "calibration/observe_rcs.py"),
                        *cli_options(options)], check=True)
        subprocess.run([sys.executable, "-B", str(ROOT / "calibration/select_rcs.py"),
                        "--obs_csv", str(out / "observer/obs_rows.csv"),
                        "--out_dir", str(out / "shared"), "--prompt_ids", ids,
                        "--budget", "10", "--warmup", "3", "--eta", "0.03", "--rho", "0.01",
                        "--lambda_weight", "0.003", "--cvar_tau", "0.8"], check=True)
        subprocess.run([sys.executable, "-B", str(ROOT / "calibration/select_first.py"),
                        "--obs_csv", str(out / "observer/obs_rows.csv"), "--out_dir", str(out / "first"),
                        "--name", "trac_first", "--metric", "pred_l2_rel", "--aggregates", "p90,mean",
                        "--budget_nonterminal", "30", "--topk", "8", "--forced_prefix", "0,1,2,3",
                        "--select_aggregate", "p90", "--select_rank", "0"], check=True)
    else:
        collect_atgs(args, out)
        subprocess.run([sys.executable, "-B", str(ROOT / "calibration/select_atgs.py"),
                        "--summary_json", str(out / "summary.json"), "--out_dir", str(out / "schedules"),
                        "--ks", "72", "--variants", "magcos", "--weights", "flat"], check=True)
        result = out / "schedules/gcrs_v2_magcos_flat_k72.json"
        if not result.is_file():
            raise RuntimeError("ATGS selection did not produce a schedule.")
        schedule = json.loads(result.read_text(encoding="utf-8"))
        expected = min(72, int(schedule["num_events"]))
        if len(schedule["refresh_nodes"]) != expected:
            raise RuntimeError("The selected schedule does not use the requested ATGS refresh budget.")


if __name__ == "__main__":
    main()
