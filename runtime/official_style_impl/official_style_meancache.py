from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import torch


def compute_current_jvp(log_dict: Dict[str, List[torch.Tensor]], u_all_1step: List[torch.Tensor], steps: int = 2, dtype=torch.float32):
    L = len(log_dict["v"])
    if L == 0:
        return None
    actual_steps = min(steps, L)
    i1 = L - 1
    i0 = L - actual_steps
    x_start = log_dict["latents_pre"][i0].to(dtype)
    x_end = log_dict["latents"][i1].to(dtype).to(x_start.device)
    s_start = log_dict["sigmas_pre"][i0].to(dtype).to(x_start.device)
    s_end = log_dict["sigmas"][i1].to(dtype).to(x_start.device)
    denom = s_end - s_start
    denom_b = denom.view(-1, *([1] * (x_start.ndim - denom.dim())))
    avg_u = (x_end - x_start) / denom_b
    inst_u = u_all_1step[i0].to(dtype).to(x_start.device)
    jvp = (inst_u - avg_u) / denom_b
    return jvp


@dataclass
class MeanCacheConfig:
    should_calc_list: List[bool]
    edge_order: List[int]
    cache_jvp: bool = True


def build_should_calc_list_from_nodes(num_steps: int, nodes: Sequence[int]) -> List[bool]:
    calc = [False] * num_steps
    for n in nodes[:-1]:
        if 0 <= int(n) < num_steps:
            calc[int(n)] = True
    return calc


def build_edge_order_from_nodes(num_steps: int, nodes: Sequence[int]) -> List[int]:
    edge_order = [0] * num_steps
    for i in range(len(nodes) - 1):
        src = int(nodes[i])
        dst = int(nodes[i + 1])
        span = max(1, dst - src)
        for pos in range(src, min(dst, num_steps)):
            edge_order[pos] = span
    return edge_order


def init_log_dict() -> Dict[str, List[torch.Tensor]]:
    return {
        'timesteps': [],
        'sigmas_pre': [],
        'sigmas': [],
        'v': [],
        'latents_pre': [],
        'latents': [],
    }


def init_transformer_runtime_state(pipe, latent_length: int, num_inference_steps: int) -> None:
    """Initialize SkyReels transformer runtime state following the original diffusion_forcing_pipeline short-video path expectations."""
    if latent_length % pipe.transformer.group_size != 0:
        pipe.transformer.group_size = 1
    if latent_length % pipe.transformer.group_size != 0:
        raise RuntimeError(f"latent_length={latent_length} is not divisible by group_size={pipe.transformer.group_size}")
    pipe.transformer.num_groups = latent_length // pipe.transformer.group_size
    pipe.transformer.overlap = False
    pipe.transformer.overlap_frames = 0
    pipe.transformer.use_kvrange = False
    pipe.transformer.use_compress = False
    pipe.transformer.enable_teacache = False
    pipe.transformer.inference_steps = int(num_inference_steps)
    pipe.transformer.clear_teacache()
    if hasattr(pipe.transformer, 'kv_cluster'):
        pipe.transformer.kv_cluster.clean_chunk_idx_even = []
        pipe.transformer.kv_cluster.clean_chunk_idx_odd = []
    pipe.transformer.accumulated_rel_l1_distance_even = [0.0] * pipe.transformer.num_groups
    pipe.transformer.accumulated_rel_l1_distance_odd = [0.0] * pipe.transformer.num_groups
    pipe.transformer.previous_e0_even = [None] * pipe.transformer.num_groups
    pipe.transformer.previous_e0_odd = [None] * pipe.transformer.num_groups
    pipe.transformer.previous_residual_even = [None] * pipe.transformer.num_groups
    pipe.transformer.previous_residual_odd = [None] * pipe.transformer.num_groups
    pipe.transformer.cnt_even = [0] * pipe.transformer.num_groups
    pipe.transformer.cnt_odd = [0] * pipe.transformer.num_groups
    pipe.transformer.cnt = 0
    pipe.transformer.skip_even = [[] for _ in range(pipe.transformer.num_groups)]
    pipe.transformer.skip_odd = [[] for _ in range(pipe.transformer.num_groups)]
