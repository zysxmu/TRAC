"""Run FramePack-local RCS calibration followed by ATGS calibration."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from common import (PACKAGE_ROOT, ROOT, add_runtime, benchmark_jobs,
                    fresh_directory, run_backend, write_json)

FIELDS = ["prompt_index", "prompt", "section_index", "section_role", "group_role",
          "row_idx", "group_local_step", "ref_node", "current_node", "jump_len",
          "sigma_pre", "sigma_post", "pred_l1", "pred_l2_rel", "pred_cos"]


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row.get(k, "") for k in fields} for row in rows)


def select_rcs(observer, out):
    rows = []
    for path in sorted((observer / "cache_stats").glob("*.json")):
        rows.extend(json.loads(path.read_text(encoding="utf-8")).get("rcs_observer_rows", []))
    if len({int(r["prompt_index"]) for r in rows}) != 20:
        raise RuntimeError("RCS observations do not cover all 20 calibration prompts.")
    write_csv(out / "obs_rows.csv", rows, FIELDS)
    # Preserve the role filtering and anchor fields used by the original selectors.
    first = [{**r, "seg_idx": 1, "group_idx": 0} for r in rows if r["group_role"] == "seg1_new"]
    later = [r for r in rows if r["group_role"] == "later_new"]
    write_csv(out / "obs_first.csv", first, FIELDS + ["seg_idx", "group_idx"])
    write_csv(out / "obs_later.csv", later, FIELDS)
    ids = ",".join(map(str, range(20)))
    subprocess.run([sys.executable, "-B", str(ROOT / "calibration/select_first.py"),
                    "--obs_csv", str(out / "obs_first.csv"), "--out_dir", str(out / "first"),
                    "--prompt_ids", ids, "--num_steps", "25", "--budget_nonterminal", "20",
                    "--forced_prefix", "0,1,2,3"], check=True)
    subprocess.run([sys.executable, "-B", str(PACKAGE_ROOT / "calibration/select_rcs.py"),
                    "--obs_csv", str(out / "obs_later.csv"), "--out_dir", str(out / "later"),
                    "--prompt_ids", ids, "--num_steps", "25", "--budget", "8", "--warmup", "3",
                    "--target_nodes", ""], check=True)
    for role, path in [("first", out / "first/selected_boundary_schedule.json"),
                       ("later", out / "later/best_shared_schedule_robust_pareto.json")]:
        selected = json.loads(path.read_text(encoding="utf-8"))["nodes"]
        write_json(out / f"selected_{role}.json", {"nodes": selected, "num_steps": 25})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["rcs", "atgs"])
    add_runtime(parser)
    parser.add_argument("--image_root", type=Path, required=True)
    args = parser.parse_args()
    jobs = benchmark_jobs(ROOT / "data/calibration20.jsonl", args.image_root, 20)
    out = fresh_directory(args.out_dir)
    observer = out / "observer"
    observer.mkdir()
    run_backend(args, jobs, observer, stage=args.stage)
    if args.stage == "rcs":
        select_rcs(observer, out)
    else:
        subprocess.run([sys.executable, "-B", str(ROOT / "calibration/select_atgs.py"),
                        "--cache_stats_dir", str(observer / "cache_stats"),
                        "--out_dir", str(out / "schedules"), "--ks", "36",
                        "--variants", "magcos", "--weights", "flat", "--name_prefix", "trac"], check=True)
        paths = list((out / "schedules").glob("*k36.json"))
        if len(paths) != 1:
            raise RuntimeError("ATGS selection did not produce one schedule.")
        selected = json.loads(paths[0].read_text(encoding="utf-8"))
        if len(selected["refresh_nodes"]) != 36:
            raise RuntimeError("ATGS selection did not meet the refresh budget.")
        write_json(out / "selected_atgs.json", selected)


if __name__ == "__main__":
    main()
