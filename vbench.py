"""Generate all 946 benchmark videos and evaluate all 16 VBench dimensions."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

from trac_config import (DIMENSIONS, ROOT, add_schedules, fresh_directory,
                         generate_jobs, write_json)

GENERATION_DIMENSIONS = [
    "human_action", "object_class", "subject_consistency", "overall_consistency",
    "multiple_objects", "color", "spatial_relationship", "scene", "temporal_style",
    "temporal_flickering", "appearance_style",
]


def load_jobs(out):
    manifest = ROOT / "data/vbench946.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    identities = {(r["dim"], r["filename"]) for r in rows}
    if len(rows) != 946 or len(identities) != 946 or {r["dim"] for r in rows} != set(GENERATION_DIMENSIONS):
        raise RuntimeError("The complete 946-video manifest is required.")
    return [{**r, "out_path": str(out / "videos" / r["dim"] / r["filename"])} for r in rows]


def merge_videos(out, jobs):
    merged = fresh_directory(out / "videos_all")
    for dimension in GENERATION_DIMENSIONS:
        for job in sorted((j for j in jobs if j["dim"] == dimension), key=lambda j: j["filename"]):
            source = Path(job["out_path"])
            destination = merged / source.name
            if destination.exists():
                continue
            try:
                destination.symlink_to(source)
            except OSError:
                shutil.copy2(source, destination)
    return merged


def score(raw, vbench_repo):
    path = vbench_repo / "scripts/constant.py"
    spec = importlib.util.spec_from_file_location("vbench_score_constants", path)
    constants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(constants)
    normalized = {}
    for dimension in DIMENSIONS:
        key = dimension.replace("_", " ")
        value = float(raw[dimension][0])
        limits = constants.NORMALIZE_DIC[key]
        normalized[key] = (value - limits["Min"]) / (limits["Max"] - limits["Min"])

    def average(keys):
        return sum(normalized[k] * constants.DIM_WEIGHT[k] for k in keys) / sum(constants.DIM_WEIGHT[k] for k in keys)

    quality = average(constants.QUALITY_LIST)
    semantic = average(constants.SEMANTIC_LIST)
    total = (quality * constants.QUALITY_WEIGHT + semantic * constants.SEMANTIC_WEIGHT) / (constants.QUALITY_WEIGHT + constants.SEMANTIC_WEIGHT)
    return {"quality": quality, "semantic": semantic, "total": total}


def evaluate(args, out, jobs):
    missing = [j["out_path"] for j in jobs if not Path(j["out_path"]).is_file() or Path(j["out_path"]).stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} of 946 videos; first missing file: {missing[0]}")
    repo = args.vbench_repo.expanduser().resolve()
    if not (repo / "evaluate.py").is_file() or not (repo / "scripts/constant.py").is_file():
        raise FileNotFoundError("Use the VBench repository specified in README.md.")
    eval_root = fresh_directory(out / "evaluation")
    merged = merge_videos(out, jobs)
    full_info = repo / "vbench/VBench_full_info.json"
    metadata = json.loads(full_info.read_text(encoding="utf-8"))
    required = {item["prompt_en"] + "-0.mp4" for item in metadata if set(item["dimension"]) & set(DIMENSIONS)}
    missing = sorted(name for name in required if not (merged / name).is_file())
    if missing:
        raise RuntimeError(f"Missing {len(missing)} required VBench inputs; first missing file: {missing[0]}")
    command = [args.vbench_python, "-B", str(repo / "evaluate.py"),
               "--videos_path", str(merged), "--output_path", str(eval_root),
               "--full_json_dir", str(full_info), "--dimension", *DIMENSIONS,
               "--mode", "vbench_standard", "--imaging_quality_preprocessing_mode", "longer"]
    if args.local_checkpoints:
        command.extend(["--load_ckpt_from_local", "True"])
    subprocess.run(command, cwd=repo, check=True)
    candidates = list(eval_root.glob("*_eval_results.json"))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one complete evaluation result, found {len(candidates)}.")
    raw = json.loads(candidates[0].read_text(encoding="utf-8"))
    if set(raw) != set(DIMENSIONS):
        raise RuntimeError("VBench did not return all 16 dimensions.")
    write_json(eval_root / "raw_16_dimensions.json", raw)
    scores = {"num_generated_videos": 946, "num_unique_evaluation_videos": len(required),
              "num_dimensions": 16, **score(raw, repo)}
    timing_path = out / "timing_rows.csv"
    if timing_path.is_file():
        with timing_path.open(encoding="utf-8", newline="") as stream:
            timings = list(csv.DictReader(stream))
        if len(timings) == 946 and all(r["status"] == "done" for r in timings):
            scores["latency_seconds"] = sum(float(r["elapsed_sec"]) for r in timings) / 946
    write_json(eval_root / "scores.json", scores)
    print(json.dumps(scores, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "generate", "evaluate"], default="all")
    parser.add_argument("--model_id")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--vbench_repo", type=Path)
    parser.add_argument("--vbench_python", default=sys.executable)
    parser.add_argument("--local_checkpoints", action="store_true")
    parser.add_argument("--offload", action="store_true")
    add_schedules(parser)
    args = parser.parse_args()
    if args.stage != "evaluate" and not args.model_id:
        parser.error("--model_id is required for generation.")
    if args.stage != "generate" and args.vbench_repo is None:
        parser.error("--vbench_repo is required for evaluation.")
    out = args.out_dir.expanduser().resolve()
    jobs = load_jobs(out)
    if args.stage in {"all", "generate"}:
        fresh_directory(out)
        generate_jobs(args, jobs, out)
    if args.stage in {"all", "evaluate"}:
        evaluate(args, out, jobs)


if __name__ == "__main__":
    main()
