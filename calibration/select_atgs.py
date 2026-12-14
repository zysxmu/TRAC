#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

def read(path): return json.loads(Path(path).read_text())
def write(path,obj): Path(path).parent.mkdir(parents=True,exist_ok=True); Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

def parse_records(summary_json):
    s=read(summary_json); prompts=[]
    for bs in s.get('branch_stats_by_prompt',[]):
        recs=sorted(bs['cfg_event_records'], key=lambda r:int(r['event_idx']))
        prompts.append({'prompt_index':bs.get('prompt_index'), 'records':recs})
    if not prompts: raise RuntimeError('no prompt records')
    m=len(prompts[0]['records'])
    for p in prompts:
        if len(p['records'])!=m: raise RuntimeError('length mismatch')
    return prompts

def shape_numel(shape_key):
    n=1
    for x in str(shape_key).split('x'):
        n*=int(x)
    return n

def feat_cos(a,b):
    fa=a.get('feature') or [] ; fb=b.get('feature') or []
    if not fa or not fb or len(fa)!=len(fb): return 0.0
    dot=sum(float(x)*float(y) for x,y in zip(fa,fb))
    na=math.sqrt(sum(float(x)*float(x) for x in fa)); nb=math.sqrt(sum(float(y)*float(y) for y in fb))
    if na<=1e-12 or nb<=1e-12: return 0.0
    return max(-1.0,min(1.0,dot/(na*nb)))

def event_weight(r, mode):
    # target-side sensitivity. Keep deterministic and prompt-agnostic.
    if mode=='flat': return 1.0
    l2=float(r.get('l2',0.0)); abs_m=float(r.get('abs_mean',0.0)); std=float(r.get('std',0.0))
    if mode=='abs': return max(1e-8, abs_m)
    if mode=='l2': return max(1e-8, l2)
    if mode=='early':
        ks=[int(x) for x in r.get('full_k_values',[])] or [50]
        mink=min(ks)
        return 1.0 + 2.0*math.exp(-mink/8.0)
    if mode=='hybrid':
        ks=[int(x) for x in r.get('full_k_values',[])] or [50]
        mink=min(ks)
        return (1.0 + 2.0*math.exp(-mink/8.0)) * (1.0 + min(3.0, abs_m/0.03))
    return 1.0

def pair_cost(ri, rt, variant):
    if str(ri.get('shape_key')) != str(rt.get('shape_key')):
        return math.inf
    # MSE estimate of ||D_t-D_i||^2 / N using true norms and sampled cosine.
    li=float(ri.get('l2',0.0)); lt=float(rt.get('l2',0.0)); n=shape_numel(rt.get('shape_key'))
    cos=feat_cos(ri,rt)
    mse=max(0.0,(li*li + lt*lt - 2.0*li*lt*cos)/max(1,n))
    # scalar drift terms; useful when sampled direction is noisy.
    ai=float(ri.get('abs_mean',0.0)); at=float(rt.get('abs_mean',0.0))
    si=float(ri.get('std',0.0)); st=float(rt.get('std',0.0))
    log_l2=(math.log((lt+1e-8)/(li+1e-8)))**2
    scalar=(at-ai)**2 + 0.25*(st-si)**2 + 0.01*log_l2
    dirterm=max(0.0,1.0-cos)
    if variant=='magcos':
        return mse
    if variant=='sqrt_magcos':
        return math.sqrt(mse+1e-12)
    if variant=='scalar':
        return scalar
    if variant=='hybrid':
        return mse + 5.0*scalar + 0.002*dirterm
    if variant=='huber':
        x=math.sqrt(mse+1e-12); delta=0.03
        return 0.5*x*x if x<=delta else delta*(x-0.5*delta)
    raise ValueError(variant)

def build_costs(prompts, variant, weight_mode):
    m=len(prompts[0]['records']); costs=[[math.inf]*m for _ in range(m)]
    for i in range(m):
        for j in range(i,m):
            vals=[]; bad=False
            for p in prompts:
                rec=p['records']
                # do not allow a segment to cross shape/segment boundary because cache resets/shape changes.
                if any(str(rec[t].get('shape_key'))!=str(rec[i].get('shape_key')) or int(rec[t].get('seg_idx',-1))!=int(rec[i].get('seg_idx',-1)) for t in range(i,j+1)):
                    bad=True; break
                total=0.0
                for t in range(i+1,j+1):
                    pc=pair_cost(rec[i], rec[t], variant)
                    if math.isinf(pc) or math.isnan(pc): bad=True; break
                    total += event_weight(rec[t], weight_mode)*pc
                if bad: break
                vals.append(total)
            if not bad:
                costs[i][j]=sum(vals)/len(vals)
    return costs

def mandatory(prompts):
    rec=prompts[0]['records']; out={0}
    for i in range(1,len(rec)):
        if int(rec[i].get('seg_idx',-1))!=int(rec[i-1].get('seg_idx',-1)): out.add(i)
        if str(rec[i].get('shape_key'))!=str(rec[i-1].get('shape_key')): out.add(i)
    return sorted(out)

def solve(costs,k,mand):
    m=len(costs); mand=set(mand)|{0}; inf=math.inf
    dp=[[inf]*(k+1) for _ in range(m+1)]; prev=[[None]*(k+1) for _ in range(m+1)]
    dp[0][0]=0.0
    for start in range(m):
        for used in range(k):
            base=dp[start][used]
            if math.isinf(base): continue
            for end in range(start,m):
                if mand & set(range(start+1,end+1)): break
                c=costs[start][end]
                if math.isinf(c) or math.isnan(c): continue
                new=base+c
                if new<dp[end+1][used+1]:
                    dp[end+1][used+1]=new; prev[end+1][used+1]=(start,used)
    best=min((dp[m][u],u) for u in range(len(mand),k+1))
    if math.isinf(best[0]): raise RuntimeError('no path')
    nodes=[]; pos=m; used=best[1]
    while pos>0:
        st,pu=prev[pos][used]; nodes.append(st); pos=st; used=pu
    return sorted(nodes), best[0]

def segments(nodes,m):
    return [{'start':int(a),'end':int((nodes[i+1]-1) if i+1<len(nodes) else m-1)} for i,a in enumerate(nodes)]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--summary_json',required=True); ap.add_argument('--out_dir',required=True); ap.add_argument('--ks',default='47,53,59'); ap.add_argument('--variants',default='magcos,sqrt_magcos,scalar,hybrid,huber'); ap.add_argument('--weights',default='flat,early,hybrid')
    args=ap.parse_args(); prompts=parse_records(args.summary_json); m=len(prompts[0]['records']); mand=mandatory(prompts)
    out=[]
    for variant in args.variants.split(','):
      for weight in args.weights.split(','):
        costs=build_costs(prompts,variant,weight)
        for k in [int(x) for x in args.ks.split(',') if x.strip()]:
          if k < len(mand): continue
          try: nodes,cost=solve(costs,k,mand)
          except Exception as e:
            print('FAIL',variant,weight,k,e); continue
          obj={'method':'GCRS_v2','variant':variant,'weight_mode':weight,'target_k':k,'num_events':m,'mandatory_nodes':mand,'refresh_nodes':nodes,'refresh_nodes_csv':','.join(map(str,nodes)),'total_cost':cost,'segments':segments(nodes,m),'source_summary_json':args.summary_json,'calib_prompt_indices':[p['prompt_index'] for p in prompts]}
          name=f'gcrs_v2_{variant}_{weight}_k{k}.json'
          write(Path(args.out_dir)/name,obj); out.append({'name':name, **{kk:obj[kk] for kk in ['variant','weight_mode','target_k','total_cost','refresh_nodes_csv']}})
    write(Path(args.out_dir)/'manifest.json',{'summary_json':args.summary_json,'num_events':m,'mandatory_nodes':mand,'schedules':out})
    print(json.dumps({'out_dir':args.out_dir,'num_schedules':len(out),'mandatory':mand,'first_schedules':out[:5]},indent=2))
if __name__=='__main__': main()
