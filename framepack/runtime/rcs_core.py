#!/usr/bin/env python3
from __future__ import annotations
from typing import Any, Dict, List
import torch


def rcs_nodes_to_model_steps(nodes: List[int], num_model_steps: int) -> List[int]:
    """Validate an RCS graph path and remove its graph-only terminal node.

    For a 25-step FramePack sampler, legal graph nodes are 0..25 while actual
    model calls are 0..24. This mirrors final_novedio nodes 0..50 with terminal
    50 excluded from should-calc decisions.
    """
    n=int(num_model_steps); xs=[int(x) for x in nodes]
    if not xs or xs[0]!=0 or xs[-1]!=n:
        raise ValueError(f'RCS nodes must start at 0 and end at terminal {n}: {xs}')
    if any(x<0 or x>n for x in xs) or any(a>=b for a,b in zip(xs,xs[1:])):
        raise ValueError(f'RCS nodes must be strictly increasing in [0,{n}]: {xs}')
    return xs[:-1]


def _compute_current_jvp(log: Dict[str,List[torch.Tensor]], steps: int, dtype=torch.float32):
    L=len(log['v'])
    if L==0: return None
    actual=min(int(steps),L); i1=L-1; i0=L-actual
    x_start=log['latents_pre'][i0].to(dtype)
    x_end=log['latents'][i1].to(dtype).to(x_start.device)
    s_start=log['sigmas_pre'][i0].to(dtype).to(x_start.device)
    s_end=log['sigmas'][i1].to(dtype).to(x_start.device)
    denom=s_end-s_start
    denom_b=denom.view(-1,*([1]*(x_start.ndim-denom.dim())))
    avg_u=(x_end-x_start)/denom_b
    inst_u=log['v'][i0].to(dtype).to(x_start.device)
    return (inst_u-avg_u)/denom_b


def predict_current_velocity_from_dense_history(log: Dict[str,List[torch.Tensor]], jump_len: int, sigma_pre: float, sigma_post: float) -> torch.Tensor:
    jvp=_compute_current_jvp(log,int(jump_len))
    if jvp is None: raise ValueError('dense history is empty')
    prev_v=log['v'][-1].to(dtype=torch.float32)
    denom=torch.as_tensor(float(sigma_post)-float(sigma_pre),device=prev_v.device,dtype=prev_v.dtype)
    while denom.dim()<prev_v.dim(): denom=denom.unsqueeze(-1)
    return prev_v-jvp.to(prev_v)*denom


def make_rcs_observer_row(log: Dict[str,List[torch.Tensor]], true_v: torch.Tensor, jump_len: int, sigma_pre: float, sigma_post: float, *, prompt_index: int, section_index: int, current_node: int) -> Dict[str,Any]:
    jump=int(jump_len); current=int(current_node); ref=current-jump
    if ref<0: raise ValueError(f'illegal reference node {ref}')
    pred=predict_current_velocity_from_dense_history(log,jump,sigma_pre,sigma_post).to(device=true_v.device,dtype=true_v.dtype)
    diff=(pred.float()-true_v.float()).reshape(-1)
    target=true_v.float().reshape(-1)
    pred_l2_rel=float(torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(target).clamp_min(1e-8))
    pred_l1=float(diff.abs().mean())
    pred_cos=float(torch.nn.functional.cosine_similarity(pred.reshape(1,-1).float(),true_v.reshape(1,-1).float(),dim=1,eps=1e-8)[0])
    return {'prompt_index':int(prompt_index),'section_index':int(section_index),'section_role':'first' if int(section_index)==0 else 'later','group_local_step':current,'ref_node':ref,'current_node':current,'jump_len':jump,'sigma_pre':float(sigma_pre),'sigma_post':float(sigma_post),'pred_l1':pred_l1,'pred_l2_rel':pred_l2_rel,'pred_cos':pred_cos}
