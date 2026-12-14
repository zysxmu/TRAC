"""Frozen settings and command dispatch for the FramePack implementation."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT.parent
FIRST = ROOT / "schedules/rcs_first.json"
LATER = ROOT / "schedules/rcs_later.json"
ATGS = ROOT / "schedules/atgs_k36.json"
SETTINGS = {
    "method": "trac", "seed": 1024, "total_second_length": 5,
    "latent_window_size": 9, "steps": 25, "cfg": 6.0, "gs": 10.0,
    "rs": 0.0, "gpu_memory_preservation": 6.0, "mp4_crf": 16,
    "trac_first_sections": 1, "trac_jvp_mode": "state_jvp",
    "trac_jvp_alpha": 1.0, "trac_jvp_clip_rho": 0.0,
}


def fresh_directory(path):
    path = Path(path).expanduser().resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Use a new output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def options(values):
    return [part for key, value in values.items() for part in ("--" + key, str(value))]


def add_runtime(parser):
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--weight_root", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--first_schedule", type=Path, default=FIRST)
    parser.add_argument("--later_schedule", type=Path, default=LATER)
    parser.add_argument("--atgs_schedule", type=Path, default=ATGS)


def benchmark_jobs(manifest, image_root, expected):
    rows = [json.loads(line) for line in Path(manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != expected or len({j["name"] for j in rows}) != expected:
        raise RuntimeError(f"Expected {expected} unique prompt-image pairs.")
    result = []
    for job in rows:
        image = (Path(image_root).expanduser().resolve() / job["image_name"]).resolve()
        if not image.is_file():
            raise FileNotFoundError(image)
        if hashlib.sha256(image.read_bytes()).hexdigest() != job["image_sha256"]:
            raise RuntimeError(f"Input image differs from the benchmark crop: {image}")
        result.append({**job, "image_path": str(image)})
    return result


def save_jobs(path, jobs):
    Path(path).write_text("".join(json.dumps(j, ensure_ascii=True) + "\n" for j in jobs), encoding="utf-8")


def run_backend(args, jobs, out, stage="generate"):
    manifest = out / "jobs.jsonl"
    save_jobs(manifest, jobs)
    config = {**SETTINGS, "repo": args.repo.expanduser().resolve(),
              "weight_root": args.weight_root.expanduser().resolve(),
              "jobs": manifest, "out_dir": out}
    flags = ["--fixed_seed"]
    if stage == "rcs":
        script = "rcs_observer.py"
        for key in ("trac_jvp_mode", "trac_jvp_alpha", "trac_jvp_clip_rho"):
            config.pop(key)
        config["trac_rcs_observer_max_jump"] = 8
        flags.extend(["--trac_disable_ssc", "--trac_collect_rcs_observer"])
    else:
        script = "trac_framepack.py" if stage == "generate" else "atgs_observer.py"
        config.update(trac_rcs_backend="inner_branch_residual",
                      trac_rcs_first_schedule=args.first_schedule,
                      trac_rcs_later_schedule=args.later_schedule)
        if stage == "generate":
            config["trac_atgs_schedule"] = args.atgs_schedule
            flags.append("--trac_enable_atgs")
        else:
            flags.append("--trac_disable_ssc")
    subprocess.run([sys.executable, "-B", str(ROOT / "runtime" / script),
                    *options(config), *flags], check=True)
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    if status.get("status") != "done" or len(status.get("rows", [])) != len(jobs):
        raise RuntimeError(f"Incomplete FramePack {stage} run: {out}")
    return status
