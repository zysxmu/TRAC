#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

DIMENSIONS = [
    "i2v_subject", "i2v_background", "camera_motion",
    "subject_consistency", "background_consistency", "aesthetic_quality", "imaging_quality",
    "temporal_flickering", "motion_smoothness", "dynamic_degree",
]
I2VKEY = {
    "camera_motion":"Video-Text Camera Motion",
    "i2v_subject":"Video-Image Subject Consistency",
    "i2v_background":"Video-Image Background Consistency",
    "subject_consistency":"Subject Consistency",
    "background_consistency":"Background Consistency",
    "motion_smoothness":"Motion Smoothness",
    "dynamic_degree":"Dynamic Degree",
    "aesthetic_quality":"Aesthetic Quality",
    "imaging_quality":"Imaging Quality",
}
DIM_WEIGHT_I2V = {
    "Video-Text Camera Motion": 0.1,
    "Video-Image Subject Consistency": 1,
    "Video-Image Background Consistency": 1,
    "Subject Consistency": 1,
    "Background Consistency": 1,
    "Motion Smoothness": 1,
    "Dynamic Degree": 0.5,
    "Aesthetic Quality": 1,
    "Imaging Quality": 1,
}
NORMALIZE_DIC_I2V = {
    "Video-Text Camera Motion" :{"Min": 0.0, "Max":1.0 },
    "Video-Image Subject Consistency":{"Min": 0.1462, "Max": 1.0},
    "Video-Image Background Consistency":{"Min": 0.2615, "Max":1.0 },
    "Subject Consistency":{"Min": 0.1462, "Max": 1.0},
    "Background Consistency":{"Min": 0.2615, "Max": 1.0 },
    "Motion Smoothness":{"Min": 0.7060, "Max": 0.9975},
    "Dynamic Degree":{"Min": 0.0, "Max": 1.0},
    "Aesthetic Quality":{"Min": 0.0, "Max": 1.0},
    "Imaging Quality":{"Min": 0.0, "Max": 1.0},
}
I2V_LIST = [
    "Video-Text Camera Motion",
    "Video-Image Subject Consistency",
    "Video-Image Background Consistency",
]
I2V_QUALITY_LIST = [
    "Subject Consistency",
    "Background Consistency",
    "Motion Smoothness",
    "Dynamic Degree",
    "Aesthetic Quality",
    "Imaging Quality",
]
I2V_WEIGHT = 1.0
I2V_QUALITY_WEIGHT = 1.0


def to_jsonable(obj: Any):
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):
        try:
            return to_jsonable(obj.tolist())
        except Exception:
            pass
    return str(obj)


def save_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jobs(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def safe_float(x: Any) -> float | None:
    try:
        if hasattr(x, "item"):
            x = x.item()
        v = float(x)
        if math.isfinite(v):
            return v
    except Exception:
        return None
    return None


def ffprobe_video(path: Path) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"path": str(path), "exists": path.exists(), "size": path.stat().st_size if path.exists() else 0}
    if not path.exists() or not path.is_file() or rec["size"] <= 0:
        rec["ok"] = False
        rec["error"] = "missing_or_empty"
        return rec
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,nb_frames,r_frame_rate,avg_frame_rate,duration",
        "-of", "json", str(path),
    ]
    try:
        p = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
        data = json.loads(p.stdout or "{}")
        streams = data.get("streams") or []
        if not streams:
            rec["ok"] = False
            rec["error"] = "no_video_stream"
            return rec
        s = streams[0]
        rec.update(s)
        nb = safe_float(s.get("nb_frames"))
        dur = safe_float(s.get("duration"))
        rec["ok"] = bool(s.get("width") and s.get("height") and (nb is None or nb > 0) and (dur is None or dur > 0))
        if not rec["ok"]:
            rec["error"] = "bad_stream_metadata"
    except Exception as e:
        rec["ok"] = False
        rec["error"] = f"ffprobe_failed:{type(e).__name__}:{e}"
    return rec


def integrity(method_dir: Path, jobs: List[Dict[str, Any]], out_dir: Path) -> Dict[str, Any]:
    videos_dir = method_dir / "videos"
    records = []
    for i, j in enumerate(jobs):
        name = j.get("name") or f"{i:04d}"
        records.append(ffprobe_video(videos_dir / f"{name}.mp4"))
    bad = [r for r in records if not r.get("ok")]
    summary = {
        "status": "ok" if not bad and len(records) == len(jobs) else "failed",
        "expected": len(jobs),
        "checked": len(records),
        "ok_count": len(records) - len(bad),
        "bad_count": len(bad),
        "bad_examples": bad[:10],
        "records": records,
        "updated_at": time.strftime("%F %T"),
    }
    save_json(out_dir / "integrity.json", summary)
    return summary


def latency_summary(method_dir: Path) -> Dict[str, Any]:
    st_path = method_dir / "status.json"
    if not st_path.exists():
        return {"status": "missing_status_json"}
    st = load_json(st_path)
    vals = []
    for r in st.get("rows", []):
        v = safe_float(r.get("elapsed_sec"))
        if v is not None:
            vals.append(v)
    if not vals:
        return {"status": st.get("status"), "n": 0, "note": "no per-row elapsed_sec in status.json"}
    return {
        "status": st.get("status"), "n": len(vals),
        "mean": statistics.mean(vals), "median": statistics.median(vals),
        "min": min(vals), "max": max(vals),
    }


def build_subset_info(method_dir: Path, jobs: List[Dict[str, Any]], official_full_info: Path, out_dir: Path) -> Tuple[Path, Dict[str, int]]:
    full = load_json(official_full_info)
    by_prompt = {x["prompt_en"]: x for x in full}
    subset = []
    counts: Dict[str, int] = {d: 0 for d in DIMENSIONS}
    for i, j in enumerate(jobs):
        prompt = j["prompt"]
        src = by_prompt[prompt]
        dims = [d for d in src.get("dimension", []) if d in DIMENSIONS]
        if not dims:
            continue
        name = j.get("name") or f"{i:04d}"
        video = method_dir / "videos" / f"{name}.mp4"
        # Deliberately omit image_name: VBench-I2V load_i2v_dimension_info
        # prioritizes image_name over custom_image_path and then resolves a
        # relative vbench2_beta_i2v/data/crop path. For this deterministic
        # subset we must bind the exact custom image path used for generation.
        item = {
            "prompt_en": prompt,
            "dimension": dims,
            "image_type": j.get("image_type", src.get("image_type")),
            "custom_image_path": j["image_path"],
            "video_list": [str(video)],
        }
        subset.append(item)
        for d in dims:
            counts[d] = counts.get(d, 0) + 1
    p = out_dir / "subset_full_info.json"
    save_json(p, subset)
    save_json(out_dir / "dimension_counts.json", counts)
    return p, counts


def compute_official_like_score(raw_scores: Dict[str, float]) -> Dict[str, Any]:
    upload = {}
    missing = []
    for dim, key in I2VKEY.items():
        if dim in raw_scores and raw_scores[dim] is not None:
            upload[key] = raw_scores[dim]
        else:
            missing.append(key)
    normalized = {}
    for key, score in upload.items():
        mn = NORMALIZE_DIC_I2V[key]["Min"]
        mx = NORMALIZE_DIC_I2V[key]["Max"]
        normalized[key] = (score - mn) / (mx - mn) * DIM_WEIGHT_I2V[key]
    def weighted(keys: List[str]) -> float | None:
        if any(k not in normalized for k in keys):
            return None
        denom = sum(DIM_WEIGHT_I2V[k] for k in keys)
        return sum(normalized[k] for k in keys) / denom
    quality = weighted(I2V_QUALITY_LIST)
    i2v = weighted(I2V_LIST)
    total = None if quality is None or i2v is None else (quality * I2V_QUALITY_WEIGHT + i2v * I2V_WEIGHT) / (I2V_QUALITY_WEIGHT + I2V_WEIGHT)
    return {
        "raw_task_scores": upload,
        "normalized_weighted_scores": normalized,
        "quality_score": quality,
        "i2v_score": i2v,
        "total_score": total,
        "missing_for_official_like_total": missing,
        "official_like_complete": not missing,
    }




def force_local_cotracker_for_camera_motion(submodules: Dict[str, Any]) -> None:
    """Avoid torch.hub github/network hangs for VBench-I2V camera_motion.

    VBench's CameraPredict calls torch.hub.load(repo, model) without
    source='local'.  When repo='facebookresearch/co-tracker', torch.hub may
    open a GitHub connection even if TORCH_HOME already has the repo/checkpoint.
    We pin camera_motion to the already downloaded local hub repo and monkey
    patch torch.hub.load only for that local path.
    """
    if "camera_motion" not in submodules:
        return
    import torch
    torch_home = Path(os.environ.get("TORCH_HOME", str(Path.home() / ".cache" / "torch")))
    local_repo = torch_home / "hub" / "facebookresearch_co-tracker_main"
    ckpt = torch_home / "hub" / "checkpoints" / "cotracker2.pth"
    if not local_repo.is_dir():
        raise FileNotFoundError(f"local CoTracker torch.hub repo missing: {local_repo}")
    if not ckpt.is_file() or ckpt.stat().st_size <= 0:
        raise FileNotFoundError(f"local CoTracker checkpoint missing/empty: {ckpt}")
    submodules["camera_motion"]["repo"] = str(local_repo)
    orig_load = torch.hub.load
    orig_load_state_dict_from_url = torch.hub.load_state_dict_from_url
    local_repo_s = str(local_repo)
    def local_aware_hub_load(repo_or_dir, model, *args, **kwargs):
        if str(repo_or_dir) == local_repo_s:
            kwargs.setdefault("source", "local")
            kwargs.setdefault("trust_repo", True)
        return orig_load(repo_or_dir, model, *args, **kwargs)
    def local_state_dict_from_url(url, *args, **kwargs):
        u = str(url)
        if "huggingface.co/facebook/cotracker" in u and u.endswith("/cotracker2.pth"):
            map_location = kwargs.get("map_location", "cpu")
            print(f"[eval-fix] camera_motion uses local CoTracker checkpoint: {ckpt}", flush=True)
            try:
                return torch.load(str(ckpt), map_location=map_location, weights_only=True)
            except TypeError:
                return torch.load(str(ckpt), map_location=map_location)
        return orig_load_state_dict_from_url(url, *args, **kwargs)
    torch.hub.load = local_aware_hub_load
    torch.hub.load_state_dict_from_url = local_state_dict_from_url
    print(f"[eval-fix] camera_motion uses local CoTracker repo: {local_repo_s}", flush=True)

def evaluate(method_dir: Path, jobs_path: Path, official_full_info: Path, out_dir: Path, ratio: str, allow_partial: bool) -> Dict[str, Any]:
    jobs = load_jobs(jobs_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    integ = integrity(method_dir, jobs, out_dir)
    subset_info, counts = build_subset_info(method_dir, jobs, official_full_info, out_dir)
    dims = [d for d in DIMENSIONS if counts.get(d, 0) > 0]

    # Import VBench after caller has set PYTHONPATH/VBENCH_CACHE_DIR.
    from vbench2_beta_i2v.utils import init_submodules, save_json as vbench_save_json

    device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "" else "cuda"
    results: Dict[str, Any] = {}
    errors: Dict[str, str] = {}
    raw_scores: Dict[str, float] = {}
    submodules = init_submodules(dims, local=True, read_frame=False, resolution=ratio)
    force_local_cotracker_for_camera_motion(submodules)
    kwargs = {"imaging_quality_preprocessing_mode": "longer"}

    for dim in dims:
        t0 = time.time()
        print(f"[eval] start {dim} at {time.strftime('%F %T')}", flush=True)
        try:
            if dim in {"i2v_subject", "i2v_background", "camera_motion"}:
                mod = importlib.import_module(f"vbench2_beta_i2v.{dim}")
            else:
                mod = importlib.import_module(f"vbench.{dim}")
            if dim == "i2v_background":
                # VBench-I2V imports dreamsim(pretrained=True) without cache_dir,
                # whose default is ./models. Pin it to a known cache to avoid
                # writing evaluator weights into whatever cwd the watcher has.
                from dreamsim import dreamsim as _dreamsim
                _cache = os.environ.get("DREAMSIM_CACHE_DIR", str(Path.home() / ".cache" / "dreamsim"))
                mod.dreamsim = lambda pretrained=True: _dreamsim(pretrained=pretrained, device=device, cache_dir=_cache)
            func = getattr(mod, f"compute_{dim}")
            res = func(str(subset_info), device, submodules[dim], **kwargs)
            results[dim] = res
            v = safe_float(res[0] if isinstance(res, (list, tuple)) and len(res) > 0 else res)
            if v is not None:
                raw_scores[dim] = v
            save_json(out_dir / f"partial_{dim}.json", {"dimension": dim, "elapsed_sec": time.time()-t0, "result": res, "raw_score": v})
            print(f"[eval] done {dim} raw={v} elapsed={time.time()-t0:.2f}s", flush=True)
        except Exception:
            tb = traceback.format_exc()
            errors[dim] = tb
            save_json(out_dir / f"error_{dim}.json", {"dimension": dim, "elapsed_sec": time.time()-t0, "traceback": tb})
            if not allow_partial:
                raise
            print(f"[eval] error {dim}: {errors[dim].splitlines()[-1] if errors.get(dim) else 'unknown'}", flush=True)

    eval_results_path = out_dir / "eval_results.json"
    save_json(eval_results_path, results)
    score = compute_official_like_score(raw_scores)
    summary = {
        "status": "done" if not errors and integ.get("status") == "ok" else ("partial" if allow_partial else "failed"),
        "method_dir": str(method_dir),
        "jobs_path": str(jobs_path),
        "official_full_info": str(official_full_info),
        "ratio": ratio,
        "dimension_counts": counts,
        "raw_scores": raw_scores,
        "score": score,
        "latency": latency_summary(method_dir),
        "integrity_status": integ.get("status"),
        "errors": {k: v.splitlines()[-1] if v else "" for k, v in errors.items()},
        "updated_at": time.strftime("%F %T"),
    }
    save_json(out_dir / "score_summary.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method_dir", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--official_full_info", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ratio", default="1-1")
    ap.add_argument("--allow_partial", action="store_true")
    args = ap.parse_args()
    s = evaluate(Path(args.method_dir), Path(args.jobs), Path(args.official_full_info), Path(args.out_dir), args.ratio, args.allow_partial)
    print(json.dumps(s, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
