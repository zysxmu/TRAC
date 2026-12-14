#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from robust_pareto_dp import edge_map_to_json, load_prompt_edge_risks, robust_pareto_search


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_ids(value: str) -> List[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def write_ranked_csv(path: Path, ranked: List[Dict[str, Any]]) -> None:
    fields = [
        "rank", "global_risk_score", "endpoint_mean_proxy", "endpoint_std_proxy",
        "endpoint_cvar_proxy", "endpoint_max_proxy", "local_cost", "proxy_norm", "nodes", "risk",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for rank, row in enumerate(ranked):
            out = {"rank": rank}
            for k in fields:
                if k == "rank":
                    continue
                v = row.get(k)
                out[k] = json.dumps(v, ensure_ascii=False) if k in {"nodes", "risk"} else v
            wr.writerow(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Section-66 prompt-robust Pareto-DP ideaD selector.")
    ap.add_argument("--obs_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--prompt_ids", default=",".join(str(x) for x in range(3, 23)))
    ap.add_argument("--metric_key", default="pred_l2_rel", choices=["pred_l1", "pred_l2_rel", "latent_step_l1", "latent_step_l2_rel"])
    ap.add_argument("--per_prompt_agg", default="p90", choices=["mean", "p50", "median", "p90", "p95"])
    ap.add_argument("--global_local_agg", default="p90", choices=["mean", "p50", "median", "p90", "p95"])
    ap.add_argument("--accumulation", default="prefix_sum", choices=["prefix_sum", "prefix_delta", "direct"])
    ap.add_argument("--weight_mode", default="ones", choices=["ones", "endpoint_linear", "endpoint_sqrt"])
    ap.add_argument("--missing_policy", default="interpolate", choices=["drop", "nearest", "interpolate"])
    ap.add_argument("--num_steps", type=int, default=50)
    ap.add_argument("--budget", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--eta", type=float, default=0.03)
    ap.add_argument("--rho", type=float, default=0.01)
    ap.add_argument("--lambda_weight", type=float, default=0.003)
    ap.add_argument("--cvar_tau", type=float, default=0.8)
    ap.add_argument("--max_labels_per_state", type=int, default=512)
    ap.add_argument("--target_nodes", default="0,1,2,3,10,15,20,28,34,42,50")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "args.json", vars(args))
    write_json(out_dir / "status.json", {"status": "running", "stage": "load_prompt_edge_risks", "started_at": time.strftime("%Y-%m-%d %H:%M:%S")})

    prompt_ids = parse_ids(args.prompt_ids)
    target_nodes = parse_ids(args.target_nodes)
    loaded = load_prompt_edge_risks(
        args.obs_csv,
        prompt_ids=prompt_ids,
        metric_key=args.metric_key,
        per_prompt_agg=args.per_prompt_agg,
        global_local_agg=args.global_local_agg,
        num_steps=args.num_steps,
        accumulation=args.accumulation,
        weight_mode=args.weight_mode,
        missing_policy=args.missing_policy,
    )
    write_json(out_dir / "edge_risk_map.json", {
        "metadata": {k: v for k, v in loaded.items() if k not in {"edge_risks", "edge_local_costs"}},
        "edges": edge_map_to_json(loaded["edge_risks"], loaded["edge_local_costs"]),
    })
    write_json(out_dir / "status.json", {
        "status": "running",
        "stage": "robust_pareto_dp",
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_edges": len(loaded["edge_risks"]),
        "prompt_ids": prompt_ids,
        "risk_formula": loaded["risk_formula"],
    })

    result = robust_pareto_search(
        edge_risks=loaded["edge_risks"],
        edge_local_costs=loaded["edge_local_costs"],
        num_steps=args.num_steps,
        budget=args.budget,
        warmup=args.warmup,
        eta=args.eta,
        rho=args.rho,
        lam=args.lambda_weight,
        cvar_tau=args.cvar_tau,
        max_labels_per_state=args.max_labels_per_state,
    )
    result.update({
        "target_nodes": target_nodes,
        "matched_target": result["selected_nodes"] == target_nodes,
        "obs_csv": str(Path(args.obs_csv)),
        "prompt_ids": prompt_ids,
        "num_edges": len(loaded["edge_risks"]),
        "edge_counts": loaded["edge_counts"],
        "loader_metadata": {k: v for k, v in loaded.items() if k not in {"edge_risks", "edge_local_costs", "edge_counts"}},
        "method": "Prompt-Robust Group-Local Path Search / Section-66 Robust Pareto-DP",
        "selection_rule": "terminal Pareto risk selection; no Top-M candidate reranking",
    })
    write_json(out_dir / "robust_pareto_result.json", result)
    write_json(out_dir / "best_shared_schedule_robust_pareto.json", {
        "nodes": result["selected_nodes"],
        "matched_target": result["matched_target"],
        "target_nodes": target_nodes,
        "global_risk": result["selected"],
        "selection_margin": result["selection_margin"],
        "method": result["method"],
        "risk_formula": loaded["risk_formula"],
        "accumulation": args.accumulation,
        "weight_mode": args.weight_mode,
    })
    write_ranked_csv(out_dir / "terminal_pareto_rows.csv", result["terminal_ranked"])
    write_json(out_dir / "status.json", {
        "status": "done",
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "matched_target": result["matched_target"],
        "selected_nodes": result["selected_nodes"],
        "target_nodes": target_nodes,
        "terminal_label_count": result["terminal_label_count"],
        "selection_margin": result["selection_margin"],
        "risk_formula": loaded["risk_formula"],
        "accumulation": args.accumulation,
        "weight_mode": args.weight_mode,
    })
    print(json.dumps({
        k: result[k] for k in ["selected_nodes", "matched_target", "terminal_label_count", "selection_margin", "selected", "runner_up"]
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
