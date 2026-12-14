#!/usr/bin/env python3
from __future__ import annotations

import argparse, csv, json, math, sys, time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

PARENT_TOOLS = Path(__file__).resolve().parents[2] / "calibration"
if str(PARENT_TOOLS) not in sys.path:
    sys.path.insert(0, str(PARENT_TOOLS))
from robust_pareto_dp import aggregate, cvar_upper, mean, std_population, step_weight  # noqa: E402


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_ids(s: str) -> List[int]:
    return [int(x.strip()) for x in str(s).split(',') if x.strip()]


def is_anchor_row(row: Mapping[str, Any]) -> bool:
    try:
        seg = int(row['seg_idx']); g = int(row['group_idx'])
    except Exception:
        return False
    role = str(row.get('group_role', ''))
    return (seg == 1 and role == 'seg1_new' and g == 0) or (seg == 2 and role == 'first_new' and g == 1)


def interp(points: Mapping[int, float], t: int, policy: str) -> Tuple[float, bool]:
    t = int(t)
    if t in points:
        return float(points[t]), False
    if policy == 'drop':
        raise KeyError(t)
    if not points:
        raise KeyError(t)
    keys = sorted(points)
    if policy == 'nearest':
        k = min(keys, key=lambda x: (abs(x - t), x))
        return float(points[k]), True
    if policy == 'interpolate':
        lows = [k for k in keys if k < t]
        highs = [k for k in keys if k > t]
        if lows and highs:
            lo, hi = max(lows), min(highs)
            ratio = (t - lo) / float(hi - lo)
            return float(points[lo] + (points[hi] - points[lo]) * ratio), True
        k = max(lows) if lows else min(highs)
        return float(points[k]), True
    raise ValueError(policy)


@dataclass(frozen=True)
class Label:
    nodes: Tuple[int, ...]
    risk: Tuple[float, ...]
    local_cost: float


def dominates(a: Label, b: Label, tol: float = 1e-12) -> bool:
    no_worse = all(x <= y + tol for x, y in zip(a.risk, b.risk)) and a.local_cost <= b.local_cost + tol
    strict = any(x < y - tol for x, y in zip(a.risk, b.risk)) or a.local_cost < b.local_cost - tol
    return bool(no_worse and strict)


def pareto_prune(labels: Iterable[Label], max_labels: Optional[int] = None) -> List[Label]:
    uniq: Dict[Tuple[Tuple[int, ...], Tuple[float, ...], float], Label] = {}
    for lab in labels:
        uniq[(lab.nodes, tuple(round(x, 15) for x in lab.risk), round(lab.local_cost, 15))] = lab
    ordered = sorted(uniq.values(), key=lambda x: (mean(x.risk), std_population(x.risk), x.local_cost, x.nodes))
    keep: List[Label] = []
    for cand in ordered:
        if any(dominates(ex, cand) for ex in keep):
            continue
        keep = [ex for ex in keep if not dominates(cand, ex)]
        keep.append(cand)
    if max_labels and len(keep) > max_labels:
        keep = sorted(keep, key=lambda x: (mean(x.risk), std_population(x.risk), cvar_upper(x.risk, 0.8), x.local_cost, x.nodes))[:max_labels]
    return keep


def load_firstgroup_edges(
    obs_csv: Path,
    *,
    prompt_ids: Sequence[int],
    metric_key: str,
    per_prompt_agg: str,
    global_local_agg: str,
    accumulation: str,
    weight_mode: str,
    missing_policy: str,
    num_steps: int,
) -> Dict[str, Any]:
    prompt_ids = sorted({int(x) for x in prompt_ids})
    pset = set(prompt_ids)
    buckets: MutableMapping[Tuple[int,int,int], List[float]] = defaultdict(list)  # pid, src, dst
    local_buckets: MutableMapping[Tuple[int,int], List[float]] = defaultdict(list)
    rows_seen = rows_used = 0
    with obs_csv.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows_seen += 1
            if not is_anchor_row(row):
                continue
            try:
                pid = int(row['prompt_index'])
                if pid not in pset:
                    continue
                src = int(float(row['group_local_step']))
                dst = src + int(float(row['jump_len']))
                val = float(row[metric_key])
            except Exception:
                continue
            if not (0 <= src < dst <= num_steps) or not math.isfinite(val):
                continue
            buckets[(pid, src, dst)].append(val)
            local_buckets[(src, dst)].append(val)
            rows_used += 1
    prompt_points: Dict[Tuple[int,int], Dict[int,float]] = defaultdict(dict)
    prompt_counts: Dict[Tuple[int,int,int], int] = {}
    for (pid, src, dst), vals in buckets.items():
        prompt_points[(pid,src)][dst] = aggregate(vals, per_prompt_agg)
        prompt_counts[(pid,src,dst)] = len(vals)
    local_points: Dict[int, Dict[int,float]] = defaultdict(dict)
    for (src,dst), vals in local_buckets.items():
        local_points[src][dst] = aggregate(vals, global_local_agg)
    edge_risks: Dict[Tuple[int,int], List[float]] = {}
    edge_local: Dict[Tuple[int,int], float] = {}
    edge_counts: Dict[str, Any] = {}
    dropped = imputed_prompt = imputed_local = 0
    for src in sorted(local_points):
        max_dst = min(num_steps, max(local_points[src]))
        for dst in range(src+1, max_dst+1):
            rv: List[float] = []
            counts: Dict[str, Any] = {}
            ok = True
            for pid in prompt_ids:
                if accumulation == 'direct':
                    vals = buckets.get((pid, src, dst), [])
                    if not vals:
                        ok = False; break
                    risk_val = aggregate(vals, per_prompt_agg)
                    counts[str(pid)] = {'observed_count': len(vals), 'imputed_terms': 0}
                else:
                    pts = prompt_points.get((pid,src), {})
                    risk_val = 0.0; obs_count = 0; imp_terms = 0; prev = 0.0
                    for t in range(src+1, dst+1):
                        try:
                            ell, imp = interp(pts, t, missing_policy)
                        except KeyError:
                            ok = False; break
                        term = ell if accumulation == 'prefix_sum' else max(0.0, ell - prev)
                        risk_val += step_weight(t, num_steps=num_steps, mode=weight_mode) * term
                        prev = ell
                        if imp:
                            imp_terms += 1; imputed_prompt += 1
                        else:
                            obs_count += prompt_counts.get((pid,src,t), 0)
                    if not ok: break
                    counts[str(pid)] = {'observed_count': obs_count, 'imputed_terms': imp_terms}
                rv.append(float(risk_val))
            if not ok:
                dropped += 1; continue
            if accumulation == 'direct':
                vals = local_buckets.get((src,dst), [])
                if not vals:
                    dropped += 1; continue
                lc = aggregate(vals, global_local_agg)
            else:
                pts = local_points.get(src, {})
                lc = 0.0; prev = 0.0
                try:
                    for t in range(src+1, dst+1):
                        ell, imp = interp(pts, t, missing_policy)
                        term = ell if accumulation == 'prefix_sum' else max(0.0, ell - prev)
                        lc += step_weight(t, num_steps=num_steps, mode=weight_mode) * term
                        prev = ell
                        if imp: imputed_local += 1
                except KeyError:
                    dropped += 1; continue
            edge_risks[(src,dst)] = rv
            edge_local[(src,dst)] = float(lc)
            edge_counts[f'{src},{dst}'] = counts
    return {
        'edge_risks': edge_risks,
        'edge_local_costs': edge_local,
        'edge_counts': edge_counts,
        'metadata': {
            'prompt_ids': prompt_ids, 'metric_key': metric_key, 'per_prompt_agg': per_prompt_agg,
            'global_local_agg': global_local_agg, 'accumulation': accumulation, 'weight_mode': weight_mode,
            'missing_policy': missing_policy, 'num_steps': num_steps, 'rows_seen': rows_seen, 'rows_used': rows_used,
            'num_edges': len(edge_risks), 'dropped_missing_edges': dropped,
            'imputed_prompt_values': imputed_prompt, 'imputed_local_values': imputed_local,
            'risk_formula': 'r_p(i,j)=sum_t w_t ell_p(i,t)' if accumulation == 'prefix_sum' else 'r_p(i,j)=sum_t w_t max(0, ell_t-ell_{t-1})' if accumulation == 'prefix_delta' else 'r_p(i,j)=ell_p(i,j)',
        }
    }


def score_label(lab: Label, local_min: float, local_max: float, eta: float, rho: float, lam: float, tau: float) -> Dict[str, Any]:
    mu = mean(lab.risk); sd = std_population(lab.risk); cv = cvar_upper(lab.risk, tau)
    q = 0.0 if local_max <= local_min + 1e-12 else (lab.local_cost-local_min)/(local_max-local_min)
    return {'nodes': list(lab.nodes), 'risk': list(lab.risk), 'mean': mu, 'std': sd, 'cvar': cv, 'max': max(lab.risk), 'local_cost': lab.local_cost, 'proxy_norm': q, 'score': mu + eta*sd + rho*cv + lam*q}


def search(edge_risks: Mapping[Tuple[int,int], Sequence[float]], edge_local: Mapping[Tuple[int,int],float], *, budget_nonterminal: int, forced_prefix: Sequence[int], eta: float, rho: float, lam: float, tau: float, max_labels: int, num_steps: int) -> Dict[str,Any]:
    forced = tuple(int(x) for x in forced_prefix)
    total_nodes = budget_nonterminal + 1
    edges_needed = total_nodes - len(forced)
    dim = len(next(iter(edge_risks.values())))
    order: Dict[int,List[int]] = defaultdict(list)
    for s,d in edge_risks:
        order[s].append(d)
    for s in order: order[s].sort()
    states: Dict[Tuple[int,int], List[Label]] = {(forced[-1],0): [Label(forced, tuple(0.0 for _ in range(dim)), 0.0)]}
    expanded = pruned = bounded = 0; max_seen=1
    for used in range(edges_needed):
        new: Dict[Tuple[int,int], List[Label]] = defaultdict(list)
        for (node,u), labs in states.items():
            if u != used: continue
            for dst in order.get(node, []):
                rem = edges_needed - (used+1)
                if dst < num_steps and rem <= 0: continue
                if dst == num_steps and rem != 0: continue
                # reachability under observed max jump 8-ish; allow exact by observed order only
                if dst + rem > num_steps: continue
                if dst + rem*8 < num_steps: continue
                er = edge_risks[(node,dst)]; lc = edge_local[(node,dst)]
                ext = [Label(lab.nodes+(dst,), tuple(a+b for a,b in zip(lab.risk,er)), lab.local_cost+lc) for lab in labs]
                expanded += len(ext)
                key=(dst,used+1); before=len(new[key])
                exact=pareto_prune(new[key]+ext, None)
                pruned += max(0,before+len(ext)-len(exact))
                kept=pareto_prune(exact, max_labels)
                bounded += max(0,len(exact)-len(kept)); max_seen=max(max_seen,len(kept)); new[key]=kept
        states = new
    terminal = pareto_prune(states.get((num_steps,edges_needed), []), None)
    if not terminal: raise RuntimeError('no terminal firstgroup path')
    locals=[x.local_cost for x in terminal]; lmin=min(locals); lmax=max(locals)
    ranked=[score_label(x,lmin,lmax,eta,rho,lam,tau) for x in terminal]
    ranked.sort(key=lambda r:(r['score'],r['mean'],r['local_cost'],r['nodes']))
    return {'selected_nodes': ranked[0]['nodes'], 'selected': ranked[0], 'runner_up': ranked[1] if len(ranked)>1 else None, 'terminal_label_count': len(terminal), 'terminal_ranked': ranked, 'expanded_labels': expanded, 'pruned_labels': pruned, 'bounded_pruned_labels': bounded, 'max_state_labels_seen': max_seen}


def main() -> int:
    ap=argparse.ArgumentParser()
    ap.add_argument('--obs_csv', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--prompt_ids', default=','.join(str(x) for x in range(3,23)))
    ap.add_argument('--metric_key', default='pred_l2_rel')
    ap.add_argument('--per_prompt_agg', default='p90')
    ap.add_argument('--global_local_agg', default='p90')
    ap.add_argument('--accumulation', default='prefix_sum', choices=['prefix_sum','prefix_delta','direct'])
    ap.add_argument('--weight_mode', default='ones', choices=['ones','endpoint_sqrt','endpoint_linear'])
    ap.add_argument('--missing_policy', default='interpolate', choices=['drop','nearest','interpolate'])
    ap.add_argument('--num_steps', type=int, default=50)
    ap.add_argument('--budget_nonterminal', type=int, default=30)
    ap.add_argument('--forced_prefix', default='0,1,2,3')
    ap.add_argument('--eta', type=float, default=0.03)
    ap.add_argument('--rho', type=float, default=0.01)
    ap.add_argument('--lambda_weight', type=float, default=0.003)
    ap.add_argument('--cvar_tau', type=float, default=0.8)
    ap.add_argument('--max_labels_per_state', type=int, default=512)
    args=ap.parse_args()
    out=Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    write_json(out/'args.json', vars(args))
    write_json(out/'status.json', {'status':'running','stage':'load_edges','started_at':time.strftime('%F %T')})
    loaded=load_firstgroup_edges(Path(args.obs_csv), prompt_ids=parse_ids(args.prompt_ids), metric_key=args.metric_key, per_prompt_agg=args.per_prompt_agg, global_local_agg=args.global_local_agg, accumulation=args.accumulation, weight_mode=args.weight_mode, missing_policy=args.missing_policy, num_steps=args.num_steps)
    write_json(out/'edge_risk_map.json', {'metadata': loaded['metadata'], 'edges': {f'{s},{d}': {'risk':r,'local_cost':loaded['edge_local_costs'][(s,d)]} for (s,d),r in sorted(loaded['edge_risks'].items())}})
    write_json(out/'status.json', {'status':'running','stage':'pareto_dp','started_at':time.strftime('%F %T'), **loaded['metadata']})
    res=search(loaded['edge_risks'], loaded['edge_local_costs'], budget_nonterminal=args.budget_nonterminal, forced_prefix=parse_ids(args.forced_prefix), eta=args.eta, rho=args.rho, lam=args.lambda_weight, tau=args.cvar_tau, max_labels=args.max_labels_per_state, num_steps=args.num_steps)
    res.update({'loader_metadata': loaded['metadata'], 'method':'FirstGroup Prompt-Robust Pareto-DP', 'budget_nonterminal':args.budget_nonterminal})
    write_json(out/'firstgroup_robust_pareto_result.json', res)
    write_json(out/'selected_boundary_schedule.json', {'nodes': res['selected_nodes'], 'selected': res['selected'], 'method': res['method'], 'loader_metadata': loaded['metadata']})
    write_json(out/'boundary_nodes.json', {'nodes': res['selected_nodes']})
    write_json(out/'status.json', {'status':'done','finished_at':time.strftime('%F %T'), 'selected_nodes':res['selected_nodes'], 'terminal_label_count':res['terminal_label_count'], **loaded['metadata']})
    print(json.dumps({'selected_nodes':res['selected_nodes'], 'selected':res['selected'], 'terminal_label_count':res['terminal_label_count'], 'runner_up':res['runner_up']}, ensure_ascii=False, indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
