#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


def read_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding='utf-8'))


def write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def shape_numel(shape_key: str) -> int:
    n = 1
    for x in str(shape_key).split('x'):
        if not x:
            continue
        n *= int(x)
    return max(1, int(n))


def feat_cos(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    fa = a.get('feature') or []
    fb = b.get('feature') or []
    if (not fa) or (not fb) or len(fa) != len(fb):
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(fa, fb))
    na = math.sqrt(sum(float(x) * float(x) for x in fa))
    nb = math.sqrt(sum(float(y) * float(y) for y in fb))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def pair_cost(ri: Dict[str, Any], rt: Dict[str, Any], variant: str) -> float:
    if str(ri.get('shape_key')) != str(rt.get('shape_key')):
        return math.inf
    li = float(ri.get('l2', 0.0)); lt = float(rt.get('l2', 0.0))
    n = shape_numel(str(rt.get('shape_key')))
    cos = feat_cos(ri, rt)
    mse = max(0.0, (li * li + lt * lt - 2.0 * li * lt * cos) / max(1, n))
    ai = float(ri.get('abs_mean', 0.0)); at = float(rt.get('abs_mean', 0.0))
    si = float(ri.get('std', 0.0)); st = float(rt.get('std', 0.0))
    log_l2 = (math.log((lt + 1e-8) / (li + 1e-8))) ** 2
    scalar = (at - ai) ** 2 + 0.25 * (st - si) ** 2 + 0.01 * log_l2
    dirterm = max(0.0, 1.0 - cos)
    if variant == 'magcos':
        return mse
    if variant == 'sqrt_magcos':
        return math.sqrt(mse + 1e-12)
    if variant == 'scalar':
        return scalar
    if variant == 'hybrid':
        return mse + 5.0 * scalar + 0.002 * dirterm
    if variant == 'huber':
        x = math.sqrt(mse + 1e-12); delta = 0.03
        return 0.5 * x * x if x <= delta else delta * (x - 0.5 * delta)
    raise ValueError(f'unknown variant={variant}')


def event_weight(r: Dict[str, Any], mode: str) -> float:
    if mode == 'flat':
        return 1.0
    step = int(r.get('step_idx', r.get('section_local_call_idx', 0)))
    abs_m = float(r.get('abs_mean', 0.0)); l2 = float(r.get('l2', 0.0))
    if mode == 'abs':
        return max(1e-8, abs_m)
    if mode == 'l2':
        return max(1e-8, l2)
    if mode == 'early':
        return 1.0 + 2.0 * math.exp(-step / 8.0)
    if mode == 'hybrid':
        return (1.0 + 2.0 * math.exp(-step / 8.0)) * (1.0 + min(3.0, abs_m / 0.03))
    raise ValueError(f'unknown weight mode={mode}')


def load_prompt_records(cache_stats_dir: Path) -> Tuple[List[Dict[str, Any]], List[Path]]:
    files = sorted(cache_stats_dir.glob('*.json'))
    if not files:
        raise RuntimeError(f'no cache_stats json files under {cache_stats_dir}')
    prompts: List[Dict[str, Any]] = []
    used: List[Path] = []
    for p in files:
        obj = read_json(p)
        recs = sorted(obj.get('cfg_event_records') or [], key=lambda r: int(r.get('event_idx', -1)))
        if not recs:
            continue
        got = [int(r['event_idx']) for r in recs]
        if got != list(range(len(recs))):
            raise RuntimeError(f'{p} event_idx not contiguous 0..M-1, got len={len(got)} first={got[:8]} last={got[-8:]}')
        missing = [int(r['event_idx']) for r in recs if not r.get('feature')]
        if missing:
            raise RuntimeError(f'{p} missing DP feature records at events {missing[:10]} (use v11 collect_full runner)')
        prompts.append({'path': str(p), 'records': recs})
        used.append(p)
    if not prompts:
        raise RuntimeError(f'no usable prompt records under {cache_stats_dir}')
    m = len(prompts[0]['records'])
    for pr in prompts:
        if len(pr['records']) != m:
            raise RuntimeError(f'event length mismatch {pr["path"]}: {len(pr["records"])} vs {m}')
    return prompts, used


def mandatory_nodes(prompts: Sequence[Dict[str, Any]]) -> List[int]:
    rec = prompts[0]['records']
    mand = {0}
    for i in range(1, len(rec)):
        prev = rec[i-1]; cur = rec[i]
        if int(cur.get('section_idx', -1)) != int(prev.get('section_idx', -1)):
            mand.add(i)
        if str(cur.get('shape_key', 'unknown')) != str(prev.get('shape_key', 'unknown')):
            mand.add(i)
    return sorted(int(x) for x in mand)


def build_costs(prompts: Sequence[Dict[str, Any]], variant: str, weight_mode: str) -> List[List[float]]:
    m = len(prompts[0]['records'])
    costs = [[math.inf] * m for _ in range(m)]
    for i in range(m):
        for j in range(i, m):
            vals = []
            bad = False
            for pr in prompts:
                rec = pr['records']
                base = rec[i]
                for t in range(i, j + 1):
                    if int(rec[t].get('section_idx', -1)) != int(base.get('section_idx', -1)):
                        bad = True; break
                    if str(rec[t].get('shape_key', 'unknown')) != str(base.get('shape_key', 'unknown')):
                        bad = True; break
                if bad:
                    break
                total = 0.0
                for t in range(i + 1, j + 1):
                    pc = pair_cost(rec[i], rec[t], variant)
                    if math.isinf(pc) or math.isnan(pc):
                        bad = True; break
                    total += event_weight(rec[t], weight_mode) * pc
                if bad:
                    break
                vals.append(total)
            if not bad:
                costs[i][j] = float(sum(vals) / max(1, len(vals)))
    return costs


def solve_fixed_k(costs: Sequence[Sequence[float]], k: int, mand: Sequence[int]) -> Tuple[List[int], float]:
    m = len(costs); mand_set = set(int(x) for x in mand) | {0}; inf = math.inf
    if k < len(mand_set):
        raise RuntimeError(f'budget k={k} smaller than mandatory refresh nodes {sorted(mand_set)}')
    dp = [[inf] * (k + 1) for _ in range(m + 1)]
    prev: List[List[Any]] = [[None] * (k + 1) for _ in range(m + 1)]
    dp[0][0] = 0.0
    for start in range(m):
        for used in range(k):
            base = dp[start][used]
            if math.isinf(base):
                continue
            for end in range(start, m):
                if mand_set & set(range(start + 1, end + 1)):
                    break
                c = float(costs[start][end])
                if math.isinf(c) or math.isnan(c):
                    continue
                new = base + c
                if new < dp[end + 1][used + 1]:
                    dp[end + 1][used + 1] = new
                    prev[end + 1][used + 1] = (start, used)
    best_cost, best_used = min((dp[m][u], u) for u in range(len(mand_set), k + 1))
    if math.isinf(best_cost):
        raise RuntimeError('no feasible schedule')
    nodes: List[int] = []
    pos = m; used = best_used
    while pos > 0:
        item = prev[pos][used]
        if item is None:
            raise RuntimeError('failed to reconstruct DP path')
        st, pu = item
        nodes.append(int(st)); pos = int(st); used = int(pu)
    nodes = sorted(nodes)
    if not mand_set.issubset(set(nodes)):
        raise RuntimeError(f'DP result missing mandatory nodes {sorted(mand_set - set(nodes))}')
    return nodes, float(best_cost)


def segments(nodes: Sequence[int], m: int) -> List[Dict[str, int]]:
    ns = sorted(set(int(x) for x in nodes))
    return [{'start': int(a), 'end': int(ns[i+1] - 1 if i + 1 < len(ns) else m - 1)} for i, a in enumerate(ns)]


def main() -> None:
    ap = argparse.ArgumentParser(description='FramePack ATGS/GCRS DP schedule selector from v11 collect_full cfg_event_records')
    ap.add_argument('--cache_stats_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--ks', default='4')
    ap.add_argument('--variants', default='magcos')
    ap.add_argument('--weights', default='flat')
    ap.add_argument('--name_prefix', default='framepack_atgs_dp')
    args = ap.parse_args()
    prompts, used = load_prompt_records(Path(args.cache_stats_dir))
    m = len(prompts[0]['records'])
    mand = mandatory_nodes(prompts)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    schedules = []
    for variant in [x.strip() for x in args.variants.split(',') if x.strip()]:
        for weight in [x.strip() for x in args.weights.split(',') if x.strip()]:
            costs = build_costs(prompts, variant, weight)
            for k in [int(x) for x in args.ks.split(',') if x.strip()]:
                try:
                    nodes, cost = solve_fixed_k(costs, k, mand)
                except Exception as e:
                    schedules.append({'variant': variant, 'weight_mode': weight, 'target_k': k, 'status': 'failed', 'error': str(e)})
                    continue
                section_starts = mand
                obj = {
                    'method': 'FramePack_ATGS_GCRS_DP',
                    'variant': variant,
                    'weight_mode': weight,
                    'target_k': int(k),
                    'num_events_total': int(m),
                    'mandatory_nodes': [int(x) for x in mand],
                    'mandatory_reason': 'event 0 plus FramePack section starts / shape boundaries; v10 resets CFG delta cache at each section boundary',
                    'refresh_events': [int(x) for x in nodes],
                    'refresh_nodes': [int(x) for x in nodes],
                    'reuse_events': [int(x) for x in range(m) if int(x) not in set(nodes)],
                    'refresh_nodes_csv': ','.join(map(str, nodes)),
                    'total_cost': float(cost),
                    'segments': segments(nodes, m),
                    'calib_prompt_count': len(prompts),
                    'source_cache_stats_dir': str(Path(args.cache_stats_dir)),
                    'source_cache_stats_files': [str(p) for p in used],
                    'created_at': time.strftime('%F %T UTC', time.gmtime()),
                    'note': 'Selected by fixed-budget DP over RCS-full CFG-delta records; SSC disabled during collection; RCS-skip nodes are outside ATGS.',
                }
                name = f'{args.name_prefix}_{variant}_{weight}_k{k}.json'
                write_json(out_dir / name, obj)
                schedules.append({'name': name, 'status': 'ok', 'variant': variant, 'weight_mode': weight, 'target_k': k, 'total_cost': cost, 'refresh_nodes_csv': obj['refresh_nodes_csv'], 'num_refresh': len(nodes), 'num_reuse': m - len(nodes)})
    manifest = {'cache_stats_dir': str(Path(args.cache_stats_dir)), 'num_prompts': len(prompts), 'num_events_total': m, 'mandatory_nodes': mand, 'schedules': schedules, 'created_at': time.strftime('%F %T UTC', time.gmtime())}
    write_json(out_dir / 'manifest.json', manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
