"""Generate and evaluate the complete fixed 94-pair FramePack I2V subset."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from common import ROOT, add_runtime, benchmark_jobs, fresh_directory, run_backend, save_jobs


def evaluate(args, out, jobs):
    missing = [j["name"] for j in jobs if not (out / "videos" / (j["name"] + ".mp4")).is_file()]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} of 94 benchmark videos.")
    repo = args.vbench_repo.expanduser().resolve()
    metadata = repo / "vbench2_beta_i2v/vbench2_i2v_full_info.json"
    if not metadata.is_file():
        raise FileNotFoundError(metadata)
    destination = fresh_directory(out / "evaluation")
    eval_jobs = destination / "jobs.jsonl"
    save_jobs(eval_jobs, jobs)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([args.vbench_python, "-B", str(ROOT / "calibration/evaluate_i2v.py"),
                    "--method_dir", str(out), "--jobs", str(eval_jobs),
                    "--official_full_info", str(metadata), "--out_dir", str(destination),
                    "--ratio", "1-1"], env=env, cwd=repo, check=True)
    scores = json.loads((destination / "score_summary.json").read_text(encoding="utf-8"))
    if scores.get("status") != "done" or not scores["score"].get("official_like_complete"):
        raise RuntimeError("The 94-pair I2V evaluation is incomplete.")
    print(json.dumps(scores["score"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime(parser)
    parser.add_argument("--image_root", type=Path, required=True)
    parser.add_argument("--stage", choices=["all", "generate", "evaluate"], default="all")
    parser.add_argument("--vbench_repo", type=Path)
    parser.add_argument("--vbench_python", default=sys.executable)
    args = parser.parse_args()
    if args.stage != "generate" and args.vbench_repo is None:
        parser.error("--vbench_repo is required for evaluation.")
    jobs = benchmark_jobs(ROOT / "data/vbench94.jsonl", args.image_root, 94)
    out = args.out_dir.expanduser().resolve()
    if args.stage in {"all", "generate"}:
        fresh_directory(out)
        run_backend(args, jobs, out)
    if args.stage in {"all", "evaluate"}:
        # Bind evaluation to the same prompt-image identities used in generation.
        saved = [json.loads(line) for line in (out / "jobs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        for current, original in zip(jobs, saved):
            if any(current[k] != original[k] for k in ("name", "prompt", "seed", "image_sha256")):
                raise RuntimeError("Evaluation inputs differ from the generation manifest.")
        if len(saved) != 94:
            raise RuntimeError("The generation manifest does not contain 94 inputs.")
        evaluate(args, out, jobs)


if __name__ == "__main__":
    main()
