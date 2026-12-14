# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import math
import numpy as np
import torch
import torch.amp as amp
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin
from diffusers.configuration_utils import register_to_config
from diffusers.loaders import PeftAdapterMixin
from diffusers.models.modeling_utils import ModelMixin
from torch.backends.cuda import sdp_kernel
from torch.nn.attention.flex_attention import BlockMask
from torch.nn.attention.flex_attention import create_block_mask
from torch.nn.attention.flex_attention import flex_attention

from .attention import flash_attention

from .compression.compress_kv import R1KV
import time

flex_attention = torch.compile(flex_attention, dynamic=False, mode="max-autotune")

DISABLE_COMPILE = False  # get os env

__all__ = ["WanModel"]


def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    sinusoid = torch.outer(position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


@amp.autocast("cuda", enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len), 1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float32).div(dim))
    )
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


@amp.autocast("cuda", enabled=False)
def rope_apply(x, grid_sizes, freqs, group_idx):
    n, c = x.size(2), x.size(3) // 2
    bs = x.size(0)

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    f, h, w = grid_sizes.tolist()
    seq_len = f * h * w

    # precompute multipliers
    start_f = group_idx * f
    end_f = start_f + f

    x = torch.view_as_complex(x.to(torch.float32).reshape(bs, seq_len, n, -1, 2))
    freqs_i = torch.cat(
        [
            freqs[0][start_f:end_f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(seq_len, 1, -1)

    # apply rotary embedding
    x = torch.view_as_real(x * freqs_i).flatten(3)

    return x


@torch.compile(dynamic=True, disable=DISABLE_COMPILE)
def fast_rms_norm(x, weight, eps):
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    x = x.type_as(x) * weight
    return x


class WanRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return fast_rms_norm(x, self.weight, self.eps)

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):
    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return super().forward(x)


class WanSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, window_size=(-1, -1), qk_norm=True, eps=1e-6, layer_id=0, num_layers=0):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

        self._flag_ar_attention = False

        self.layer_id = layer_id
        self.num_layers = num_layers

        self.register_buffer('kv_cache', None)  # [B, L, nH, d]
        self.register_buffer('k_cache_even', None)
        self.register_buffer('v_cache_even',  None)
        self.register_buffer('k_cache_odd', None)
        self.register_buffer('v_cache_odd',  None)
        # Optional pre-RoPE K cache for FreqForcing-style anchor RoPE rebasing.
        # The normal k_cache_even/odd stores K after rope_apply (see forward).
        self.register_buffer('k_cache_raw_even', None)
        self.register_buffer('k_cache_raw_odd', None)
        self.register_buffer('k_cache', None)
        self.register_buffer('v_cache', None)

    def set_ar_attention(self):
        self._flag_ar_attention = True

    def _alloc_kv(self, total_tokens, batch_size, device, dtype):
        return torch.zeros(
            batch_size,
            total_tokens,
            self.num_heads,
            self.head_dim,
            dtype=dtype,
            device=device,
        )

    def _update_lowres_ssa_raw_k_cache(self, k_raw, cond_flag, group_idx, group_size, grid_hw, num_groups, batch_size):
        """Store pre-RoPE K so the anchor branch can re-apply RoPE at aligned positions."""
        total_tokens = int(num_groups) * int(group_size) * int(grid_hw)
        token_per_grp = int(group_size) * int(grid_hw)
        start = int(group_idx) * token_per_grp
        end = start + int(k_raw.size(1))
        buf = self.k_cache_raw_even if bool(cond_flag) else self.k_cache_raw_odd
        if buf is None or int(buf.shape[1]) != total_tokens or int(buf.shape[0]) != int(batch_size):
            buf = self._alloc_kv(total_tokens, batch_size, k_raw.device, k_raw.dtype)
        buf[:, start:end] = k_raw.detach()
        if bool(cond_flag):
            self.k_cache_raw_even = buf
        else:
            self.k_cache_raw_odd = buf
        return buf

    def _update_and_return_kv(self, q, k, v, cond_flag, group_idx, group_size, grid_hw, num_groups, batch_size,
                              update_mask_per_group_list=None, kv_cluster=None, use_kvrange: bool = False, use_compress: bool = False):
        total_tokens   = num_groups *group_size* grid_hw         
        token_per_grp  = group_size * grid_hw 
        start = group_idx * token_per_grp
        end   = start + k.size(1)

        buf_k = self.k_cache_even if cond_flag else self.k_cache_odd
        buf_v = self.v_cache_even if cond_flag else self.v_cache_odd

        if buf_k is None and buf_v is None:
            buf_k = self._alloc_kv(total_tokens, batch_size, k.device, k.dtype)
            buf_v = self._alloc_kv(total_tokens, batch_size, v.device, v.dtype)
            
        buf_k[:,start:end] = k.detach()
        buf_v[:,start:end] = v.detach()

        if cond_flag: 
            self.k_cache_even = buf_k
            self.v_cache_even = buf_v
        else:
            self.k_cache_odd  = buf_k
            self.v_cache_odd  = buf_v

        if not use_kvrange and not use_compress:
            k_full = buf_k[:, :end]
            v_full = buf_v[:, :end]
            return k_full, v_full

        if use_compress:
            clean_idx_all = kv_cluster.clean_chunk_idx_even if cond_flag else kv_cluster.clean_chunk_idx_odd
            budget_block = getattr(kv_cluster, 'budget_block', 0) or 0

            if update_mask_per_group_list is None:
                update_mask_per_group_list = [False] * num_groups
            active_indices = [idx for idx in range(group_idx + 1) if update_mask_per_group_list[idx]]

            if len(clean_idx_all) <= budget_block or budget_block <= 0:
                parts_k = []
                parts_v = []

                if clean_idx_all:
                    for idx in sorted(clean_idx_all):
                        s_c = idx * token_per_grp
                        e_c = s_c + token_per_grp
                        parts_k.append(buf_k[:, s_c:e_c])
                        parts_v.append(buf_v[:, s_c:e_c])

                active_indices = [idx for idx in active_indices if idx not in clean_idx_all]
                
                for idx in active_indices:
                    s_a = idx * token_per_grp
                    e_a = s_a + token_per_grp
                    parts_k.append(buf_k[:, s_a:e_a])
                    parts_v.append(buf_v[:, s_a:e_a])

                if len(parts_k) == 0:
                    parts_k.append(buf_k[:, start:end])
                    parts_v.append(buf_v[:, start:end])

                k_full = torch.cat(parts_k, dim=1)
                v_full = torch.cat(parts_v, dim=1)
                return k_full, v_full
            else:
                clean_k_parts = []
                clean_v_parts = []
                for idx in sorted(clean_idx_all):
                    s_c = idx * token_per_grp
                    e_c = s_c + token_per_grp
                    clean_k_parts.append(buf_k[:, s_c:e_c])
                    clean_v_parts.append(buf_v[:, s_c:e_c])

                if len(clean_k_parts) == 0:
                    k_full = buf_k[:, :end]
                    v_full = buf_v[:, :end]
                    return k_full, v_full

                clean_k_cat = torch.cat(clean_k_parts, dim=1)  # [B, clean_tokens, nH, d]
                clean_v_cat = torch.cat(clean_v_parts, dim=1)

                clean_tokens = clean_k_cat.size(1)

                key_states = clean_k_cat[0]
                value_states = clean_v_cat[0]
                query_states = q[0]  # [token_per_grp, nH, d]


                key_comp, val_comp, _ = kv_cluster.update_kv_token(
                    key_states=key_states,
                    query_states=query_states,
                    value_states=value_states,
                    clean_chunk_tokens=clean_tokens,
                )

                keep_idx = sorted(clean_idx_all)[-budget_block:]
                for i, idx in enumerate(keep_idx):
                    s = idx * token_per_grp
                    e = s + token_per_grp
                    s_comp = i * token_per_grp
                    e_comp = s_comp + token_per_grp
                    buf_k[0, s:e] = key_comp[s_comp:e_comp]
                    buf_v[0, s:e] = val_comp[s_comp:e_comp]

                if self.layer_id == self.num_layers - 1:
                    if cond_flag:
                        kv_cluster.clean_chunk_idx_even = keep_idx
                    else:
                        kv_cluster.clean_chunk_idx_odd = keep_idx

                parts_k = []
                parts_v = []
                for idx in keep_idx:
                    s = idx * token_per_grp
                    e = s + token_per_grp
                    parts_k.append(buf_k[:, s:e])
                    parts_v.append(buf_v[:, s:e])
                
                active_indices = [idx for idx in active_indices if idx not in clean_idx_all]

                for idx in active_indices:
                    s_a = idx * token_per_grp
                    e_a = s_a + token_per_grp
                    parts_k.append(buf_k[:, s_a:e_a])
                    parts_v.append(buf_v[:, s_a:e_a])

                k_full = torch.cat(parts_k, dim=1)
                v_full = torch.cat(parts_v, dim=1)
                return k_full, v_full
            
        if not use_compress and use_kvrange:
            parts_k = []
            parts_v = []

            if kv_cluster is not None:
                clean_idx_all = kv_cluster.clean_chunk_idx_even if cond_flag else kv_cluster.clean_chunk_idx_odd
                kvrange = getattr(kv_cluster, 'kvrange', 0)
                if clean_idx_all:
                    clean_sorted = sorted(clean_idx_all)
                    select_clean = clean_sorted[-kvrange:] if kvrange > 0 else []
                    for idx in select_clean:
                        s_c = idx * token_per_grp
                        e_c = s_c + token_per_grp
                        parts_k.append(buf_k[:, s_c:e_c])
                        parts_v.append(buf_v[:, s_c:e_c])

            if update_mask_per_group_list is None:
                update_mask_per_group_list = [False] * num_groups
            active_indices = [idx for idx in range(group_idx + 1) if update_mask_per_group_list[idx]]
            active_indices = [idx for idx in active_indices if idx not in clean_idx_all]
            
            for idx in active_indices:
                s_a = idx * token_per_grp
                e_a = s_a + token_per_grp
                parts_k.append(buf_k[:, s_a:e_a])
                parts_v.append(buf_v[:, s_a:e_a])

            if len(parts_k) == 0:
                parts_k.append(buf_k[:, start:end])
                parts_v.append(buf_v[:, start:end])

            k_full = torch.cat(parts_k, dim=1)
            v_full = torch.cat(parts_v, dim=1)
            return k_full, v_full

    # ---- Low-resolution original-style frequency self-anchoring (off by default) ----
    # Local branch: the existing attention output x_loc.
    # Anchor branch: full cached KV branch evaluated only after spatial downsampling.
    # Fusion: A_loc + lambda * upsample(clip(LPF(A_anchor_low - pool(A_loc)))).
    def _lowres_ssa_pool_spatial(self, x, height: int, width: int, pool: int):
        if x is None or pool <= 1:
            return x, height, width
        bsz, tokens, nheads, hdim = x.shape
        hw = int(height) * int(width)
        if hw <= 0 or tokens % hw != 0:
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return None, 0, 0
        frames = tokens // hw
        y = x.reshape(bsz, frames, int(height), int(width), nheads, hdim)
        y = y.permute(0, 1, 4, 5, 2, 3).contiguous().reshape(bsz * frames * nheads, hdim, int(height), int(width))
        y = torch.nn.functional.avg_pool2d(y.float(), kernel_size=int(pool), stride=int(pool), ceil_mode=True)
        h2, w2 = int(y.shape[-2]), int(y.shape[-1])
        y = y.to(dtype=x.dtype)
        y = y.reshape(bsz, frames, nheads, hdim, h2, w2).permute(0, 1, 4, 5, 2, 3).contiguous()
        y = y.reshape(bsz, frames * h2 * w2, nheads, hdim)
        return y, h2, w2

    def _lowres_ssa_upsample_spatial(self, x_low, frames: int, h2: int, w2: int, height: int, width: int):
        bsz, tokens, nheads, hdim = x_low.shape
        if int(frames) <= 0 or tokens != int(frames) * int(h2) * int(w2):
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return None
        y = x_low.reshape(bsz, int(frames), int(h2), int(w2), nheads, hdim)
        y = y.permute(0, 1, 4, 5, 2, 3).contiguous().reshape(bsz * int(frames) * nheads, hdim, int(h2), int(w2))
        y = torch.nn.functional.interpolate(y.float(), size=(int(height), int(width)), mode='bilinear', align_corners=False)
        y = y.to(dtype=x_low.dtype)
        y = y.reshape(bsz, int(frames), nheads, hdim, int(height), int(width)).permute(0, 1, 4, 5, 2, 3).contiguous()
        y = y.reshape(bsz, int(frames) * int(height) * int(width), nheads, hdim)
        return y

    def _lowres_ssa_smooth_low(self, x_low, frames: int, h2: int, w2: int, kernel: int):
        kernel = int(kernel)
        if kernel <= 1:
            return x_low
        if kernel % 2 == 0:
            kernel += 1
        bsz, tokens, nheads, hdim = x_low.shape
        if tokens != int(frames) * int(h2) * int(w2):
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return x_low
        y = x_low.reshape(bsz, int(frames), int(h2), int(w2), nheads, hdim)
        y = y.permute(0, 1, 4, 5, 2, 3).contiguous().reshape(bsz * int(frames) * nheads, hdim, int(h2), int(w2))
        y = torch.nn.functional.avg_pool2d(y.float(), kernel_size=kernel, stride=1, padding=kernel // 2)
        if int(y.shape[-2]) != int(h2) or int(y.shape[-1]) != int(w2):
            y = torch.nn.functional.interpolate(y, size=(int(h2), int(w2)), mode='bilinear', align_corners=False)
        y = y.to(dtype=x_low.dtype)
        y = y.reshape(bsz, int(frames), nheads, hdim, int(h2), int(w2)).permute(0, 1, 4, 5, 2, 3).contiguous()
        y = y.reshape(bsz, tokens, nheads, hdim)
        return y

    def _lowres_ssa_fft3d_lowpass(self, residual_low, frames: int, h2: int, w2: int):
        """FreqForcing-style 3D spectral low-pass on the anchor-local residual.

        Applies a Gaussian low-pass in temporal and spatial frequency over
        (frames, height, width).  This is closer to SSA than avg-pool/smooth:
        high spatio-temporal frequencies remain local because only the
        low-frequency part of (A_anchor - A_local) is injected.
        """
        if residual_low is None or int(frames) <= 0 or int(h2) <= 0 or int(w2) <= 0:
            return residual_low
        bsz, tokens, nheads, hdim = residual_low.shape
        if int(tokens) != int(frames) * int(h2) * int(w2):
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return residual_low
        try:
            sigma_t = float(getattr(self, '_lowres_ssa_fft_sigma_t', 0.125))
            sigma_xy = float(getattr(self, '_lowres_ssa_fft_sigma_xy', 0.125))
            sigma_t = max(1e-4, sigma_t)
            sigma_xy = max(1e-4, sigma_xy)
            y = residual_low.float().reshape(bsz, int(frames), int(h2), int(w2), nheads, hdim)
            y = y.permute(0, 4, 5, 1, 2, 3).contiguous()  # [B, heads, dim, T, H, W]
            ft = torch.fft.fftfreq(int(frames), d=1.0, device=residual_low.device).reshape(1, 1, 1, int(frames), 1, 1)
            fy = torch.fft.fftfreq(int(h2), d=1.0, device=residual_low.device).reshape(1, 1, 1, 1, int(h2), 1)
            fx = torch.fft.fftfreq(int(w2), d=1.0, device=residual_low.device).reshape(1, 1, 1, 1, 1, int(w2))
            filt = torch.exp(-0.5 * ((ft / sigma_t).pow(2) + (fy.pow(2) + fx.pow(2)) / (sigma_xy ** 2)))
            yf = torch.fft.fftn(y, dim=(-3, -2, -1), norm='ortho')
            out = torch.fft.ifftn(yf * filt, dim=(-3, -2, -1), norm='ortho').real
            out = out.permute(0, 3, 4, 5, 1, 2).contiguous().reshape(bsz, tokens, nheads, hdim)
            self._lowres_ssa_fft3d_events = int(getattr(self, '_lowres_ssa_fft3d_events', 0)) + 1
            return out.to(dtype=residual_low.dtype)
        except Exception:
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return residual_low

    def _lowres_ssa_clip_residual(self, residual, ref, clip_rho: float):
        clip_rho = float(clip_rho)
        if clip_rho <= 0:
            return residual
        bsz = residual.shape[0]
        r_norm = residual.float().reshape(bsz, -1).norm(dim=1).clamp_min(1e-6)
        ref_norm = ref.float().reshape(bsz, -1).norm(dim=1).clamp_min(1e-6)
        scale = torch.clamp((clip_rho * ref_norm) / r_norm, max=1.0).to(device=residual.device, dtype=residual.dtype)
        return residual * scale.reshape(bsz, 1, 1, 1)

    def _lowres_ssa_normalize_score_map(self, score, q: float, gamma: float):
        if score is None or score.numel() == 0:
            return None
        bsz = score.shape[0]
        flat = score.float().reshape(bsz, -1)
        q = min(0.99, max(0.50, float(q)))
        thresh = torch.quantile(flat, q, dim=1, keepdim=True).clamp_min(1e-6)
        norm = (flat / thresh).reshape_as(score).clamp(0.0, 1.0)
        gamma = float(gamma)
        if gamma != 1.0:
            norm = norm.pow(max(0.05, gamma))
        return norm

    def _lowres_ssa_motion_gate_from_local(self, x_loc_low, frames: int, h2: int, w2: int):
        """Return a static-region gate from low-res local temporal differences."""
        if x_loc_low is None or int(frames) <= 1 or int(h2) <= 0 or int(w2) <= 0:
            return None
        bsz, tokens, nheads, hdim = x_loc_low.shape
        if int(tokens) != int(frames) * int(h2) * int(w2):
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return None
        try:
            y = x_loc_low.float().reshape(bsz, int(frames), int(h2), int(w2), nheads, hdim)
            diff = (y[:, 1:] - y[:, :-1]).pow(2).mean(dim=(-1, -2)).sqrt()
            motion = torch.zeros((bsz, int(frames), int(h2), int(w2)), device=x_loc_low.device, dtype=torch.float32)
            motion[:, 0] = diff[:, 0]
            motion[:, 1:] = diff
            q = float(getattr(self, '_lowres_ssa_motion_quantile', 0.85))
            gamma = float(getattr(self, '_lowres_ssa_motion_gamma', 1.0))
            norm = self._lowres_ssa_normalize_score_map(motion, q, gamma)
            if norm is None:
                return None
            gate_floor = float(getattr(self, '_lowres_ssa_gate_floor', 0.05))
            token_gate = (1.0 - norm).clamp(0.0, 1.0)
            if gate_floor > 0.0:
                token_gate = gate_floor + (1.0 - gate_floor) * token_gate
            # Relative group-level motion scalar: suppress all anchor injection
            # mildly when the whole group is moving, while retaining token-level
            # selectivity for static background regions.
            rel_diff = (y[:, 1:] - y[:, :-1]).abs().mean(dim=(-1, -2))
            rel_base = y[:, :-1].abs().mean(dim=(-1, -2)).clamp_min(1e-4)
            group_motion = (rel_diff / rel_base).mean(dim=(1, 2, 3)).clamp(0.0, 1.0)
            strength = float(getattr(self, '_lowres_ssa_group_gate_strength', 0.5))
            group_gate = (1.0 - max(0.0, min(1.0, strength)) * group_motion).clamp(0.25, 1.0)
            token_gate = token_gate.reshape(bsz, int(frames) * int(h2) * int(w2), 1, 1).to(dtype=x_loc_low.dtype)
            group_gate = group_gate.reshape(bsz, 1, 1, 1).to(dtype=x_loc_low.dtype)
            return token_gate, group_gate
        except Exception:
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return None

    def _lowres_ssa_motion_gate_from_frame_delta(self, x_src_low, frames: int, h2: int, w2: int, cond_flag: bool, group_idx: int):
        """MotionCache-like gate from raw/block-input relative frame deltas.

        The source is the self-attention block input, not the attention output.
        We compute |x_t-x_{t-1}|/(|x_{t-1}|+eps), use the previous group's last
        frame for the first frame of a later group, then apply MotionCache's
        per-frame max_rescale + weight_floor normalization.  The resulting
        motion weight is inverted into an anchor-residual gate: high-motion
        tokens receive less low-frequency anchor correction.
        """
        if x_src_low is None or int(frames) <= 0 or int(h2) <= 0 or int(w2) <= 0:
            return None
        bsz, tokens, nheads, hdim = x_src_low.shape
        if int(tokens) != int(frames) * int(h2) * int(w2):
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return None
        try:
            y = x_src_low.float().reshape(bsz, int(frames), int(h2), int(w2), nheads, hdim)
            attr = '_lowres_ssa_prev_group_last_frame_even' if bool(cond_flag) else '_lowres_ssa_prev_group_last_frame_odd'
            prev_dict = getattr(self, attr, None)
            if prev_dict is None:
                prev_dict = {}
                setattr(self, attr, prev_dict)

            eps = 1e-8
            motion = torch.zeros((bsz, int(frames), int(h2), int(w2)), device=x_src_low.device, dtype=torch.float32)

            def relative_delta(cur, prev):
                diff = (cur - prev).abs().mean(dim=(-1, -2))
                base = prev.abs().mean(dim=(-1, -2)).clamp_min(eps)
                return diff / base

            prev_last = prev_dict.get(int(group_idx) - 1)
            for fi in range(int(frames)):
                cur = y[:, fi]
                if fi == 0:
                    if int(group_idx) == 0:
                        # Filled from the first within-group transition below,
                        # matching MotionCache's group-0 handling.
                        continue
                    if prev_last is None:
                        motion[:, fi] = 1.0
                    else:
                        motion[:, fi] = relative_delta(cur, prev_last.to(device=cur.device, dtype=cur.dtype))
                else:
                    motion[:, fi] = relative_delta(cur, y[:, fi - 1])

            if int(group_idx) == 0:
                if int(frames) > 1:
                    motion[:, 0] = motion[:, 1]
                else:
                    motion[:, 0] = 0.0

            # Store detached state so the next group compares against the
            # previous group's final block-input frame without retaining graphs.
            prev_dict[int(group_idx)] = y[:, -1].detach()

            # MotionCache's max_rescale is per frame over spatial locations,
            # rather than over all frames jointly.
            frame_min = motion.amin(dim=(2, 3), keepdim=True)
            frame_max = motion.amax(dim=(2, 3), keepdim=True)
            normalized = ((motion - frame_min) / (frame_max - frame_min + 1e-8)).clamp(0.0, 1.0)
            weight_floor = float(getattr(self, '_lowres_ssa_motion_weight_floor', getattr(self, '_lowres_ssa_gate_floor', 0.05)))
            weight_floor = max(0.0, min(1.0, weight_floor))
            motion_weight = weight_floor + (1.0 - weight_floor) * normalized

            # Invert motion weight for anchor injection.  Static locations keep
            # the most anchor residual; dynamic locations are suppressed.
            token_gate = (1.0 - motion_weight).clamp(0.0, 1.0)
            group_motion = normalized.mean(dim=(1, 2, 3)).clamp(0.0, 1.0)
            strength = float(getattr(self, '_lowres_ssa_group_gate_strength', 0.5))
            group_gate = (1.0 - max(0.0, min(1.0, strength)) * group_motion).clamp(0.25, 1.0)
            token_gate = token_gate.reshape(bsz, int(frames) * int(h2) * int(w2), 1, 1).to(dtype=x_src_low.dtype)
            group_gate = group_gate.reshape(bsz, 1, 1, 1).to(dtype=x_src_low.dtype)
            return token_gate, group_gate
        except Exception:
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return None

    def _lowres_ssa_abs_motion_attenuation_from_frame_delta(self, x_src_low, frames: int, h2: int, w2: int, cond_flag: bool, group_idx: int):
        """Absolute-threshold frame-delta attenuation for LowResSSA residual.

        This is intentionally simpler than the MotionCache-style min-max gate:
        it does not rewrite the residual into DC/structure terms and it does not
        normalize every frame to [0,1].  Instead it computes an absolute relative
        frame-delta score |x_t-x_prev|/(|x_prev|+eps), maps it through a soft
        threshold, and returns a token-wise multiplier for the original LowResSSA
        residual.  Low-motion tokens keep the original anchor residual; high-
        motion tokens retain only ``floor`` of that residual.
        """
        if x_src_low is None or int(frames) <= 0 or int(h2) <= 0 or int(w2) <= 0:
            return None
        bsz, tokens, nheads, hdim = x_src_low.shape
        if int(tokens) != int(frames) * int(h2) * int(w2):
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return None
        try:
            y = x_src_low.float().reshape(bsz, int(frames), int(h2), int(w2), nheads, hdim)
            attr = '_lowres_ssa_prev_group_last_frame_even' if bool(cond_flag) else '_lowres_ssa_prev_group_last_frame_odd'
            prev_dict = getattr(self, attr, None)
            if prev_dict is None:
                prev_dict = {}
                setattr(self, attr, prev_dict)

            eps = 1e-8
            motion = torch.zeros((bsz, int(frames), int(h2), int(w2)), device=x_src_low.device, dtype=torch.float32)

            def relative_delta(cur, prev):
                diff = (cur - prev).abs().mean(dim=(-1, -2))
                base = prev.abs().mean(dim=(-1, -2)).clamp_min(eps)
                return diff / base

            prev_last = prev_dict.get(int(group_idx) - 1)
            for fi in range(int(frames)):
                cur = y[:, fi]
                if fi == 0:
                    if int(group_idx) == 0:
                        continue
                    if prev_last is None:
                        # If LowResSSA starts at group 1, group 0 may never have
                        # called this helper.  Use the first within-group motion
                        # as a conservative proxy instead of forcing a fake high
                        # motion score for the first frame.
                        if int(frames) > 1:
                            motion[:, fi] = relative_delta(y[:, 1], y[:, 0])
                        else:
                            motion[:, fi] = 0.0
                    else:
                        motion[:, fi] = relative_delta(cur, prev_last.to(device=cur.device, dtype=cur.dtype))
                else:
                    motion[:, fi] = relative_delta(cur, y[:, fi - 1])

            if int(group_idx) == 0:
                if int(frames) > 1:
                    motion[:, 0] = motion[:, 1]
                else:
                    motion[:, 0] = 0.0

            prev_dict[int(group_idx)] = y[:, -1].detach()

            tau_low = float(getattr(self, '_lowres_ssa_abs_motion_tau_low', 0.05))
            tau_high = float(getattr(self, '_lowres_ssa_abs_motion_tau_high', 0.15))
            if tau_high <= tau_low:
                tau_high = tau_low + 1e-6
            floor = float(getattr(self, '_lowres_ssa_abs_motion_floor', 0.20))
            floor = max(0.0, min(1.0, floor))
            gamma = float(getattr(self, '_lowres_ssa_abs_motion_gamma', 1.0))
            gamma = max(0.05, gamma)

            z = ((motion - tau_low) / (tau_high - tau_low)).clamp(0.0, 1.0)
            # Smoothstep avoids a hard discontinuity at the threshold boundary.
            risk = z * z * (3.0 - 2.0 * z)
            if gamma != 1.0:
                risk = risk.pow(gamma)
            gate = (1.0 - risk * (1.0 - floor)).clamp(floor, 1.0)
            return gate.reshape(bsz, int(frames) * int(h2) * int(w2), 1, 1).to(dtype=x_src_low.dtype)
        except Exception:
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return None

    def _lowres_ssa_motion_gate_from_hybrid(self, x_loc_low, residual_low, frames: int, h2: int, w2: int):
        """Hybrid motion gate from local motion, anchor disagreement and motion conflict."""
        if x_loc_low is None or residual_low is None or int(frames) <= 0 or int(h2) <= 0 or int(w2) <= 0:
            return None
        bsz, tokens, nheads, hdim = x_loc_low.shape
        if int(tokens) != int(frames) * int(h2) * int(w2):
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return None
        try:
            y = x_loc_low.float().reshape(bsz, int(frames), int(h2), int(w2), nheads, hdim)
            r = residual_low.float().reshape(bsz, int(frames), int(h2), int(w2), nheads, hdim)
            if int(frames) > 1:
                diff = (y[:, 1:] - y[:, :-1]).pow(2).mean(dim=(-1, -2)).sqrt()
                motion = torch.zeros((bsz, int(frames), int(h2), int(w2)), device=x_loc_low.device, dtype=torch.float32)
                motion[:, 0] = diff[:, 0]
                motion[:, 1:] = diff
            else:
                motion = torch.zeros((bsz, int(frames), int(h2), int(w2)), device=x_loc_low.device, dtype=torch.float32)
            loc_norm = y.pow(2).mean(dim=(-1, -2)).sqrt().clamp_min(1e-6)
            disagree = r.pow(2).mean(dim=(-1, -2)).sqrt() / loc_norm
            if int(frames) > 1:
                loc_delta = y[:, 1:] - y[:, :-1]
                res_delta = r[:, 1:] - r[:, :-1]
                dot = (loc_delta * res_delta).mean(dim=(-1, -2))
                loc_delta_norm = loc_delta.pow(2).mean(dim=(-1, -2)).sqrt().clamp_min(1e-6)
                res_delta_norm = res_delta.pow(2).mean(dim=(-1, -2)).sqrt().clamp_min(1e-6)
                cos = dot / (loc_delta_norm * res_delta_norm).clamp_min(1e-6)
                conflict = torch.zeros_like(motion)
                conflict[:, 1:] = torch.relu(-cos) * disagree[:, 1:]
                conflict[:, 0] = conflict[:, 1]
            else:
                conflict = torch.zeros_like(motion)
            q = float(getattr(self, '_lowres_ssa_motion_quantile', 0.85))
            gamma = float(getattr(self, '_lowres_ssa_motion_gamma', 1.0))
            motion_risk = self._lowres_ssa_normalize_score_map(motion, q, gamma)
            disagree_risk = self._lowres_ssa_normalize_score_map(disagree, q, gamma)
            conflict_risk = self._lowres_ssa_normalize_score_map(conflict, q, gamma)
            if motion_risk is None or disagree_risk is None or conflict_risk is None:
                return None
            motion_risk = torch.maximum(motion_risk, conflict_risk)
            risk = (motion_risk * (0.5 + 0.5 * disagree_risk)).clamp(0.0, 1.0)
            gate_floor = float(getattr(self, '_lowres_ssa_gate_floor', 0.05))
            gate = (1.0 - risk).clamp(0.0, 1.0)
            if gate_floor > 0.0:
                gate = gate_floor + (1.0 - gate_floor) * gate
            return gate.reshape(bsz, int(frames) * int(h2) * int(w2), 1, 1).to(dtype=x_loc_low.dtype)
        except Exception:
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return None

    def _maybe_lowres_ssa_fuse(self, x_loc, q, cond_flag, group_idx, group_size, height, width, grid_hw, x_motion_source=None, freqs=None, grid_sizes=None):
        if not bool(getattr(self, '_lowres_ssa_enable', False)):
            return x_loc
        if bool(cond_flag) and not bool(getattr(self, '_lowres_ssa_apply_cond', True)):
            return x_loc
        if (not bool(cond_flag)) and not bool(getattr(self, '_lowres_ssa_apply_uncond', True)):
            return x_loc
        layer_min = int(getattr(self, '_lowres_ssa_layer_min', 0))
        layer_max = int(getattr(self, '_lowres_ssa_layer_max', -1))
        if int(self.layer_id) < layer_min or (layer_max >= 0 and int(self.layer_id) > layer_max):
            return x_loc
        pool = int(getattr(self, '_lowres_ssa_pool', 4))
        lam = float(getattr(self, '_lowres_ssa_lambda', 0.25))
        # pool=1 is a valid full-resolution SSA diagnostic (no spatial pooling).
        # Only lambda==0 disables the branch.  _lowres_ssa_pool_spatial already
        # returns the original tensor when pool<=1.
        if lam == 0.0:
            return x_loc
        if bool(getattr(self, '_lowres_ssa_motion_gate_enable', False)):
            step_max = int(getattr(self, '_lowres_ssa_step_max', -1))
            cur_step = getattr(self, '_lowres_ssa_current_step_cnt', None)
            if step_max >= 0 and cur_step is not None and int(cur_step) > step_max:
                self._lowres_ssa_step_skipped_events = int(getattr(self, '_lowres_ssa_step_skipped_events', 0)) + 1
                return x_loc
        h_i, w_i = int(height), int(width)
        group_size_i = int(group_size)
        hw_i = h_i * w_i
        if hw_i <= 0 or x_loc.shape[1] != group_size_i * hw_i:
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return x_loc
        buf_k = self.k_cache_even if bool(cond_flag) else self.k_cache_odd
        buf_v = self.v_cache_even if bool(cond_flag) else self.v_cache_odd
        if buf_k is None or buf_v is None:
            self._lowres_ssa_missing_anchor = int(getattr(self, '_lowres_ssa_missing_anchor', 0)) + 1
            return x_loc
        token_per_grp = group_size_i * hw_i
        start_group = int(getattr(self, '_lowres_ssa_start_group', 1))
        if int(group_idx) < start_group:
            return x_loc

        # Select a compact frozen/sparse anchor cache.  The earlier implementation
        # used buf_k[:, :(group_idx+1)*token_per_grp], i.e. every visible group as
        # anchor KV.  That collapses the distinction between local and anchor
        # branches and is not what FreqForcing means by an early anchor cache.
        anchor_mode = str(getattr(self, '_lowres_ssa_anchor_mode', 'early')).lower()
        anchor_groups_cfg = max(1, int(getattr(self, '_lowres_ssa_anchor_groups', 2)))
        cur_g = int(group_idx)
        if anchor_mode in ('full', 'all', 'all_past'):
            anchor_group_indices = list(range(cur_g + 1))
        elif anchor_mode in ('recent', 'prev', 'previous'):
            lo = max(0, cur_g - anchor_groups_cfg)
            anchor_group_indices = list(range(lo, cur_g))
        elif anchor_mode in ('early_recent', 'early+recent'):
            n_early = min(anchor_groups_cfg, cur_g)
            anchor_group_indices = list(range(n_early))
            prev_g = cur_g - 1
            if prev_g >= 0 and prev_g not in anchor_group_indices:
                anchor_group_indices.append(prev_g)
            anchor_group_indices = sorted(anchor_group_indices)
        elif anchor_mode in ('current', 'self'):
            anchor_group_indices = [cur_g]
        else:
            # Paper-like default: a small frozen cache from the first high-quality
            # groups only; current group is excluded to avoid self-anchoring.
            n_early = min(anchor_groups_cfg, cur_g)
            anchor_group_indices = list(range(n_early))
        if not anchor_group_indices:
            self._lowres_ssa_missing_anchor = int(getattr(self, '_lowres_ssa_missing_anchor', 0)) + 1
            return x_loc
        k_parts = []
        v_parts = []
        max_tokens = int(min(buf_k.shape[1], buf_v.shape[1]))
        use_anchor_rebase = bool(getattr(self, '_lowres_ssa_anchor_rope_rebase', False)) and freqs is not None and grid_sizes is not None
        raw_buf_k = self.k_cache_raw_even if bool(cond_flag) else self.k_cache_raw_odd
        if raw_buf_k is None:
            use_anchor_rebase = False
        rebase_mode = str(getattr(self, '_lowres_ssa_anchor_rope_rebase_mode', 'prev')).lower()
        for ai, gi in enumerate(anchor_group_indices):
            s0 = int(gi) * token_per_grp
            e0 = s0 + token_per_grp
            if s0 < 0 or e0 > max_tokens:
                continue
            if use_anchor_rebase and e0 <= int(raw_buf_k.shape[1]):
                raw_part = raw_buf_k[:, s0:e0]
                if rebase_mode in ('current', 'cur'):
                    aligned_gi = cur_g
                elif rebase_mode in ('original', 'none', 'zero'):
                    aligned_gi = int(gi)
                else:
                    # Default FreqForcing/Rolling-style sink placement: map the
                    # frozen early anchor block(s) to just before the current group.
                    # For anchor_groups=1 this is group_idx-1.
                    aligned_base = max(0, cur_g - len(anchor_group_indices))
                    aligned_gi = aligned_base + int(ai)
                k_parts.append(rope_apply(raw_part, grid_sizes, freqs, int(aligned_gi)))
                self._lowres_ssa_anchor_rebase_events = int(getattr(self, '_lowres_ssa_anchor_rebase_events', 0)) + 1
            else:
                k_parts.append(buf_k[:, s0:e0])
            v_parts.append(buf_v[:, s0:e0])
        if not k_parts:
            self._lowres_ssa_missing_anchor = int(getattr(self, '_lowres_ssa_missing_anchor', 0)) + 1
            return x_loc
        anchor_k = torch.cat(k_parts, dim=1)
        anchor_v = torch.cat(v_parts, dim=1)
        self._lowres_ssa_anchor_group_events = int(getattr(self, '_lowres_ssa_anchor_group_events', 0)) + len(anchor_group_indices)
        self._lowres_ssa_anchor_token_events = int(getattr(self, '_lowres_ssa_anchor_token_events', 0)) + int(anchor_k.shape[1])

        # Downsample local output and low-res anchor Q/K/V.
        x_loc_low, h2, w2 = self._lowres_ssa_pool_spatial(x_loc, h_i, w_i, pool)
        if x_loc_low is None:
            return x_loc
        q_low, qh2, qw2 = self._lowres_ssa_pool_spatial(q, h_i, w_i, pool)
        if q_low is None or int(qh2) != int(h2) or int(qw2) != int(w2):
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return x_loc
        k_low, kh2, kw2 = self._lowres_ssa_pool_spatial(anchor_k, h_i, w_i, pool)
        v_low, vh2, vw2 = self._lowres_ssa_pool_spatial(anchor_v, h_i, w_i, pool)
        if k_low is None or v_low is None or int(kh2) != int(h2) or int(kw2) != int(w2) or int(vh2) != int(h2) or int(vw2) != int(w2):
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return x_loc

        x_anchor_low = flash_attention(q=q_low, k=k_low, v=v_low, window_size=self.window_size)
        residual_low = x_anchor_low - x_loc_low
        filter_mode = str(getattr(self, '_lowres_ssa_filter_mode', 'smooth')).lower()
        if filter_mode in ('fft', 'fft3d', 'spectral', 'freqforcing'):
            residual_low = self._lowres_ssa_fft3d_lowpass(residual_low, group_size_i, h2, w2)
        else:
            smooth_kernel = int(getattr(self, '_lowres_ssa_smooth_kernel', 3))
            residual_low = self._lowres_ssa_smooth_low(residual_low, group_size_i, h2, w2, smooth_kernel)
        if bool(getattr(self, '_lowres_ssa_motion_gate_enable', False)):
            gate_mode = str(getattr(self, '_lowres_ssa_motion_gate_mode', 'static')).lower()
            if gate_mode in ('abs_frame_delta', 'frame_delta_abs', 'abs_motion_attenuate', 'motion_attenuate'):
                src_low = None
                if x_motion_source is not None:
                    try:
                        if x_motion_source.ndim == 3:
                            src = x_motion_source.to(device=x_loc.device, dtype=x_loc.dtype).reshape(x_loc.shape[0], x_loc.shape[1], x_loc.shape[2], x_loc.shape[3])
                        else:
                            src = x_motion_source.to(device=x_loc.device, dtype=x_loc.dtype)
                        src_low, sh2, sw2 = self._lowres_ssa_pool_spatial(src, h_i, w_i, pool)
                        if src_low is None or int(sh2) != int(h2) or int(sw2) != int(w2):
                            src_low = None
                    except Exception:
                        src_low = None
                static_gate = self._lowres_ssa_abs_motion_attenuation_from_frame_delta(src_low, group_size_i, h2, w2, cond_flag, group_idx)
                if static_gate is None:
                    static_gate = torch.ones((x_loc_low.shape[0], x_loc_low.shape[1], 1, 1), device=x_loc_low.device, dtype=x_loc_low.dtype)
                residual_low = residual_low * static_gate.clamp(0.0, 1.0)
                residual_low = self._lowres_ssa_clip_residual(residual_low, x_loc_low, float(getattr(self, '_lowres_ssa_clip_rho', 0.25)))
                self._lowres_ssa_motion_gate_events = int(getattr(self, '_lowres_ssa_motion_gate_events', 0)) + 1
                residual = self._lowres_ssa_upsample_spatial(residual_low, group_size_i, h2, w2, h_i, w_i)
                if residual is None or tuple(residual.shape) != tuple(x_loc.shape):
                    self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
                    return x_loc
                self._lowres_ssa_fused_events = int(getattr(self, '_lowres_ssa_fused_events', 0)) + 1
                return (x_loc + residual.to(dtype=x_loc.dtype) * lam).to(dtype=x_loc.dtype)
            if gate_mode in ('frame_delta', 'raw_frame_delta', 'motioncache', 'motioncache_frame_delta'):
                src_low = None
                if x_motion_source is not None:
                    try:
                        if x_motion_source.ndim == 3:
                            src = x_motion_source.to(device=x_loc.device, dtype=x_loc.dtype).reshape(x_loc.shape[0], x_loc.shape[1], x_loc.shape[2], x_loc.shape[3])
                        else:
                            src = x_motion_source.to(device=x_loc.device, dtype=x_loc.dtype)
                        src_low, sh2, sw2 = self._lowres_ssa_pool_spatial(src, h_i, w_i, pool)
                        if src_low is None or int(sh2) != int(h2) or int(sw2) != int(w2):
                            src_low = None
                    except Exception:
                        src_low = None
                gate_out = self._lowres_ssa_motion_gate_from_frame_delta(src_low, group_size_i, h2, w2, cond_flag, group_idx)
            elif gate_mode in ('static', 'local'):
                gate_out = self._lowres_ssa_motion_gate_from_local(x_loc_low, group_size_i, h2, w2)
            else:
                gate_out = self._lowres_ssa_motion_gate_from_hybrid(x_loc_low, residual_low, group_size_i, h2, w2)
            if isinstance(gate_out, tuple):
                static_gate, group_gate = gate_out
            else:
                static_gate = gate_out
                group_gate = torch.ones((x_loc_low.shape[0], 1, 1, 1), device=x_loc_low.device, dtype=x_loc_low.dtype)
            if static_gate is None:
                static_gate = torch.ones((x_loc_low.shape[0], x_loc_low.shape[1], 1, 1), device=x_loc_low.device, dtype=x_loc_low.dtype)
            if group_gate is None:
                group_gate = torch.ones((x_loc_low.shape[0], 1, 1, 1), device=x_loc_low.device, dtype=x_loc_low.dtype)
            static_gate = static_gate.clamp(0.0, 1.0)
            group_gate = group_gate.clamp(0.25, 1.0)
            r_dc = residual_low.float().mean(dim=1, keepdim=True).to(dtype=residual_low.dtype)
            r_struct = residual_low - r_dc
            lam_dc = float(getattr(self, '_lowres_ssa_lambda_dc', 0.08))
            lam_static = float(getattr(self, '_lowres_ssa_lambda_static', 0.30))
            residual_low = r_dc * lam_dc * group_gate + r_struct * static_gate * group_gate * lam_static
            residual_low = self._lowres_ssa_clip_residual(residual_low, x_loc_low, float(getattr(self, '_lowres_ssa_clip_rho', 0.12)))
            self._lowres_ssa_motion_gate_events = int(getattr(self, '_lowres_ssa_motion_gate_events', 0)) + 1
            residual = self._lowres_ssa_upsample_spatial(residual_low, group_size_i, h2, w2, h_i, w_i)
            if residual is None or tuple(residual.shape) != tuple(x_loc.shape):
                self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
                return x_loc
            self._lowres_ssa_fused_events = int(getattr(self, '_lowres_ssa_fused_events', 0)) + 1
            return (x_loc + residual.to(dtype=x_loc.dtype)).to(dtype=x_loc.dtype)
        residual_low = self._lowres_ssa_clip_residual(residual_low, x_loc_low, float(getattr(self, '_lowres_ssa_clip_rho', 0.25)))
        residual = self._lowres_ssa_upsample_spatial(residual_low, group_size_i, h2, w2, h_i, w_i)
        if residual is None or tuple(residual.shape) != tuple(x_loc.shape):
            self._lowres_ssa_shape_mismatch = int(getattr(self, '_lowres_ssa_shape_mismatch', 0)) + 1
            return x_loc
        self._lowres_ssa_fused_events = int(getattr(self, '_lowres_ssa_fused_events', 0)) + 1
        return (x_loc + residual.to(dtype=x_loc.dtype) * lam).to(dtype=x_loc.dtype)
    # ---- end low-resolution frequency self-anchoring ----
    
    def forward(self, x, grid_sizes, freqs, block_mask, group_idx, cond_flag, num_groups,
                update_mask_per_group_list=None, kv_cluster=None, use_kvrange: bool = False, use_compress: bool = False):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v
        x = x.to(self.q.weight.dtype)
        x_motion_source = x
        q, k, v = qkv_fn(x)
        k_pre_rope_for_anchor = k

        if not self._flag_ar_attention:
            #------------
            group_size = grid_sizes[0]
            grid_hw    = grid_sizes[1] * grid_sizes[2]
            if bool(getattr(self, '_lowres_ssa_anchor_rope_rebase', False)):
                self._update_lowres_ssa_raw_k_cache(k_pre_rope_for_anchor, cond_flag, group_idx, group_size, grid_hw, num_groups, batch_size=b)
            q = rope_apply(q, grid_sizes, freqs, group_idx)
            k = rope_apply(k, grid_sizes, freqs, group_idx)
            k_full, v_full = self._update_and_return_kv(
                q, k, v, cond_flag, group_idx, group_size, grid_hw, num_groups, batch_size=b,
                update_mask_per_group_list=update_mask_per_group_list,
                kv_cluster=kv_cluster,
                use_kvrange=use_kvrange,
                use_compress=use_compress,
            )
            #------------
            x = flash_attention(q=q, k=k_full, v=v_full, window_size=self.window_size)
            x = self._maybe_lowres_ssa_fuse(
                x, q, cond_flag, group_idx, group_size, grid_sizes[1], grid_sizes[2], grid_hw, x_motion_source=x_motion_source, freqs=freqs, grid_sizes=grid_sizes
            )
        else:
            q = rope_apply(q, grid_sizes, freqs)
            k = rope_apply(k, grid_sizes, freqs)
            q = q.to(torch.bfloat16)
            k = k.to(torch.bfloat16)
            v = v.to(torch.bfloat16)

            with sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=False):
                x = (
                    torch.nn.functional.scaled_dot_product_attention(
                        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=block_mask
                    )
                    .transpose(1, 2)
                    .contiguous()
                )

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanT2VCrossAttention(WanSelfAttention):
    def forward(self, x, context):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)

        x = flash_attention(q, k, v)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanI2VCrossAttention(WanSelfAttention):
    def __init__(self, dim, num_heads, window_size=(-1, -1), qk_norm=True, eps=1e-6):
        super().__init__(dim, num_heads, window_size, qk_norm, eps)

        self.k_img = nn.Linear(dim, dim)
        self.v_img = nn.Linear(dim, dim)
        # self.alpha = nn.Parameter(torch.zeros((1, )))
        self.norm_k_img = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, context):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        context_img = context[:, :257]
        context = context[:, 257:]
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)
        k_img = self.norm_k_img(self.k_img(context_img)).view(b, -1, n, d)
        v_img = self.v_img(context_img).view(b, -1, n, d)
        img_x = flash_attention(q, k_img, v_img)
        # compute attention
        x = flash_attention(q, k, v)

        # output
        x = x.flatten(2)
        img_x = img_x.flatten(2)
        x = x + img_x
        x = self.o(x)
        return x


WAN_CROSSATTENTION_CLASSES = {
    "t2v_cross_attn": WanT2VCrossAttention,
    "i2v_cross_attn": WanI2VCrossAttention,
}


def mul_add(x, y, z):
    return x.float() + y.float() * z.float()


def mul_add_add(x, y, z):
    return x.float() * (1 + y) + z


mul_add_compile = torch.compile(mul_add, dynamic=True, disable=DISABLE_COMPILE)
mul_add_add_compile = torch.compile(mul_add_add, dynamic=True, disable=DISABLE_COMPILE)


class WanAttentionBlock(nn.Module):
    def __init__(
        self,
        cross_attn_type,
        dim,
        ffn_dim,
        num_heads,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=False,
        eps=1e-6,
        layer_id=0,
        num_layers=0,
    ):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        
        self.layer_id = layer_id
        self.num_layers = num_layers

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm, eps, layer_id, num_layers) 
        self.norm3 = WanLayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim, num_heads, (-1, -1), qk_norm, eps) 
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)


    def set_ar_attention(self):
        self.self_attn.set_ar_attention()

    def forward(
        self,
        x,
        e,
        grid_sizes,
        freqs,
        context,
        block_mask,
        group_idx, 
        cond_flag,
        num_groups,
        update_mask_per_group_list=None,
        kv_cluster=None,
        use_kvrange: bool = False,
        use_compress: bool = False,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """

        if e.dim() == 3:
            modulation = self.modulation  # 1, 6, dim
            with amp.autocast("cuda", dtype=torch.float32):
                e = (modulation + e).chunk(6, dim=1)
        elif e.dim() == 4:
            modulation = self.modulation.unsqueeze(2)  # 1, 6, 1, dim
            with amp.autocast("cuda", dtype=torch.float32):
                e = (modulation + e).chunk(6, dim=1)
            e = [ei.squeeze(1) for ei in e]

        # self-attention
        out = mul_add_add_compile(self.norm1(x), e[1], e[0])
        y = self.self_attn(
            out, grid_sizes, freqs, block_mask, group_idx, cond_flag, num_groups,
            update_mask_per_group_list=update_mask_per_group_list,
            kv_cluster=kv_cluster,
            use_kvrange=use_kvrange,
            use_compress=use_compress,
        )

        with amp.autocast("cuda", dtype=torch.float32):
            x = mul_add_compile(x, y, e[2])

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, e):
            dtype = context.dtype
            x = x + self.cross_attn(self.norm3(x.to(dtype)), context)
            y = self.ffn(mul_add_add_compile(self.norm2(x), e[4], e[3]).to(dtype))
            with amp.autocast("cuda", dtype=torch.float32):
                x = mul_add_compile(x, y, e[5])
            return x

        x = cross_attn_ffn(x, context, e)
        return x.to(torch.bfloat16)


class Head(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, C]
        """
        with amp.autocast("cuda", dtype=torch.float32):
            if e.dim() == 2:
                modulation = self.modulation  # 1, 2, dim
                e = (modulation + e.unsqueeze(1)).chunk(2, dim=1)

            elif e.dim() == 3:
                modulation = self.modulation.unsqueeze(2)  # 1, 2, seq, dim
                e = (modulation + e.unsqueeze(1)).chunk(2, dim=1)
                e = [ei.squeeze(1) for ei in e]
            x = self.head(self.norm(x) * (1 + e[1]) + e[0])
        return x


class MLPProj(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.proj = torch.nn.Sequential(
            torch.nn.LayerNorm(in_dim),
            torch.nn.Linear(in_dim, in_dim),
            torch.nn.GELU(),
            torch.nn.Linear(in_dim, out_dim),
            torch.nn.LayerNorm(out_dim),
        )

    def forward(self, image_embeds):
        clip_extra_context_tokens = self.proj(image_embeds)
        return clip_extra_context_tokens


class WanModel(ModelMixin, ConfigMixin, PeftAdapterMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = ["patch_size", "cross_attn_norm", "qk_norm", "text_dim", "window_size"]
    _no_split_modules = ["WanAttentionBlock"]

    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        model_type="t2v",
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=2048,
        ffn_dim=8192,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=16,
        num_layers=32,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        inject_sample_info=False,
        eps=1e-6,
    ):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            window_size (`tuple`, *optional*, defaults to (-1, -1)):
                Window size for local attention (-1 indicates global attention)
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ["t2v", "i2v"]
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        self.num_frame_per_block = 1
        self.flag_causal_attention = False
        self.block_mask = None
        self.enable_teacache = False
        

        # embeddings
        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        if inject_sample_info:
            self.fps_embedding = nn.Embedding(2, dim)
            self.fps_projection = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        cross_attn_type = "t2v_cross_attn" if model_type == "t2v" else "i2v_cross_attn"
        self.blocks = nn.ModuleList(
            [
                WanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads, window_size, qk_norm, cross_attn_norm, eps, layer_id=i, num_layers=num_layers)
                for i in range(num_layers)
            ]
        )

        # head
        self.head = Head(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat(
            [rope_params(1024, d - 4 * (d // 6)), rope_params(1024, 2 * (d // 6)), rope_params(1024, 2 * (d // 6))],
            dim=1,
        )

        if model_type == "i2v":
            self.img_emb = MLPProj(1280, dim)

        self.gradient_checkpointing = False

        self.cpu_offloading = False

        self.inject_sample_info = inject_sample_info
        # initialize weights
        self.init_weights()

        self.group_size = 5 
        self.num_groups = 5 
        self.overlap = False 
        self.overlap_frames = 0 
        self.latent_width = 0 
        self.latent_height = 0 
        self.cnt_even = None 
        self.cnt_odd = None 
        self.cnt = 0 
        self.inference_steps = 0
        self.kv_cluster = R1KV()
        self.use_kvrange = False
        self.use_compress = False

    def _set_gradient_checkpointing(self, module, value=False):
        self.gradient_checkpointing = value

    def zero_init_i2v_cross_attn(self):
        print("zero init i2v cross attn")
        for i in range(self.num_layers):
            self.blocks[i].cross_attn.v_img.weight.data.zero_()
            self.blocks[i].cross_attn.v_img.bias.data.zero_()

    @staticmethod
    def _prepare_blockwise_causal_attn_mask(
        device: torch.device | str, num_frames: int = 21, frame_seqlen: int = 1560, num_frame_per_block=1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [1 latent frame] ... [1 latent frame]
        We use flexattention to construct the attention mask
        """
        total_length = num_frames * frame_seqlen

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        frame_indices = torch.arange(start=0, end=total_length, step=frame_seqlen * num_frame_per_block, device=device)

        for tmp in frame_indices:
            ends[tmp : tmp + frame_seqlen * num_frame_per_block] = tmp + frame_seqlen * num_frame_per_block

        def attention_mask(b, h, q_idx, kv_idx):
            return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            # return ((kv_idx < total_length) & (q_idx < total_length))  | (q_idx == kv_idx) # bidirectional mask

        block_mask = create_block_mask(
            attention_mask,
            B=None,
            H=None,
            Q_LEN=total_length + padded_length,
            KV_LEN=total_length + padded_length,
            _compile=False,
            device=device,
        )

        return block_mask
                
    def initialize_asynchronous_teacache(self, enable_teacache=True, num_steps=25, teacache_thresh=0.15, use_ret_steps=False, ckpt_dir='', inference_steps=0):
        self.enable_teacache = enable_teacache
        self.inference_steps = inference_steps
        print('using asynchronous teacache')
        self.cnt = 0
        self.num_steps = num_steps
        self.teacache_thresh = teacache_thresh
        self.use_ref_steps = use_ret_steps
        if use_ret_steps:
            if '1.3B' in ckpt_dir:
                self.coefficients = [-5.21862437e+04, 9.23041404e+03, -5.28275948e+02, 1.36987616e+01, -4.99875664e-02]
            if '14B' in ckpt_dir:
                self.coefficients = [-3.03318725e+05, 4.90537029e+04, -2.65530556e+03, 5.87365115e+01, -3.15583525e-01]
            self.ret_steps = 5
            self.cutoff_steps = inference_steps - 1
        else:
            if '1.3B' in ckpt_dir:
                self.coefficients = [2.39676752e+03, -1.31110545e+03,  2.01331979e+02, -8.29855975e+00, 1.37887774e-01]
            if '14B' in ckpt_dir:
                self.coefficients = [-5784.54975374,  5449.50911966, -1811.16591783,   256.27178429, -13.02252404]
            self.ret_steps = 1
            self.cutoff_steps = inference_steps - 1

    def clear_teacache(self):
        for i in range(self.num_layers):
            self.blocks[i].self_attn.kv_cache = None
            self.blocks[i].self_attn.k_cache_even = None
            self.blocks[i].self_attn.v_cache_even = None
            self.blocks[i].self_attn.k_cache_odd  = None
            self.blocks[i].self_attn.v_cache_odd  = None


    def forward(self, x, t, context, update_mask_i, clip_fea=None, y=None, fps=None, cfg_branch=None):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        if self.model_type == "i2v":
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        #-----------------
        group_size      = self.group_size   
        num_groups      = self.num_groups 
        overlap         = self.overlap           
        overlap_frames  = self.overlap_frames
        update_mask_per_group = update_mask_i.view(num_groups, group_size).any(dim=1)
        update_mask_per_group_list = [False]*num_groups 
        for indx in range(num_groups):
            if update_mask_per_group[indx]==True:
                update_mask_per_group_list[indx] = True
        should_forward_groupe = [False]*num_groups 
        for indx in range(num_groups-1, -1, -1):
            if update_mask_per_group_list[indx]==True:
                last_true = indx
                break
        for j in range(last_true+1):
            should_forward_groupe[j] = True

        #------------------------------------------------
        # Explicit branch selection for CFG / KVBank.  The old implementation
        # inferred cond/uncond from global self.cnt parity, which becomes unsafe
        # when GCRS reuses the uncond branch and skips some uncond forwards.
        # cfg_branch='cond' always uses the even KV bank/counters;
        # cfg_branch='uncond' always uses the odd KV bank/counters.
        if cfg_branch is None:
            cond_flag = (self.cnt % 2 == 0)
            kv_bank_branch_mode = 'parity_fallback'
        else:
            cfg_branch = str(cfg_branch).lower()
            if cfg_branch not in ('cond', 'uncond'):
                raise ValueError(f"cfg_branch must be None/'cond'/'uncond', got {cfg_branch!r}")
            cond_flag = (cfg_branch == 'cond')
            kv_bank_branch_mode = 'explicit_cfg_branch'
        self._flowcache_last_cfg_branch = 'cond' if cond_flag else 'uncond'
        self._flowcache_kv_bank_branch_mode = kv_bank_branch_mode

        for g in range(num_groups):
            if should_forward_groupe[g]:
                cnt_vec = self.cnt_even if cond_flag else self.cnt_odd
                if cnt_vec[g] >= self.inference_steps: 
                    should_forward_groupe[g] = False
        if self.overlap:
            if self.cnt <= 1:
                should_forward_groupe[0] = True
            else:
                should_forward_groupe[0] = False

        if self.overlap and self.cnt==1: 
            self.kv_cluster.clean_chunk_idx_even.append(0)
        if self.overlap and self.cnt==2:
            self.kv_cluster.clean_chunk_idx_odd.append(0)
        if y is not None: 
            x = torch.cat([x, y], dim=1)

        # embeddings
        x = self.patch_embedding(x)
        grid_sizes = torch.tensor(x.shape[2:], dtype=torch.long)

        #-----------------
        self.latent_width = grid_sizes[2]
        self.latent_height = grid_sizes[1]
        token_per_frame = self.latent_width * self.latent_height
        token_per_group = group_size * token_per_frame
        #-----------------

        x = x.flatten(2).transpose(1, 2)

        if self.flag_causal_attention:
            frame_num = grid_sizes[0]
            height = grid_sizes[1]
            width = grid_sizes[2]
            block_num = frame_num // self.num_frame_per_block
            range_tensor = torch.arange(block_num).view(-1, 1)
            range_tensor = range_tensor.repeat(1, self.num_frame_per_block).flatten()
            casual_mask = range_tensor.unsqueeze(0) <= range_tensor.unsqueeze(1)  # f, f
            casual_mask = casual_mask.view(frame_num, 1, 1, frame_num, 1, 1).to(x.device)
            casual_mask = casual_mask.repeat(1, height, width, 1, height, width)
            casual_mask = casual_mask.reshape(frame_num * height * width, frame_num * height * width)
            self.block_mask = casual_mask.unsqueeze(0).unsqueeze(0)

        # time embeddings
        with amp.autocast("cuda", dtype=torch.float32):
            if t.dim() == 2:
                b, f = t.shape
                _flag_df = True
            else:
                _flag_df = False

            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, t.flatten()).to(self.patch_embedding.weight.dtype) 
            )  # b, dim

            e0 = self.time_projection(e).unflatten(1, (6, self.dim))  

            if self.inject_sample_info:
                fps = torch.tensor(fps, dtype=torch.long, device=device)

                fps_emb = self.fps_embedding(fps).float()
                if _flag_df:
                    e0 = e0 + self.fps_projection(fps_emb).unflatten(1, (6, self.dim)).repeat(t.shape[1], 1, 1)
                else:
                    e0 = e0 + self.fps_projection(fps_emb).unflatten(1, (6, self.dim))

            if _flag_df:
                e = e.view(b, f, 1, 1, self.dim)
                e0 = e0.view(b, f, 1, 1, 6, self.dim)
                e = e.repeat(1, 1, grid_sizes[1], grid_sizes[2], 1).flatten(1, 3)
                e0 = e0.repeat(1, 1, grid_sizes[1], grid_sizes[2], 1, 1).flatten(1, 3)
                e0 = e0.transpose(1, 2).contiguous()

            assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context
        context = self.text_embedding(context)

        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)
            context = torch.concat([context_clip, context], dim=1)

        x_chunks = torch.chunk(x,  num_groups, dim=1)   
        e0_chunks = torch.chunk(e0, num_groups, dim=2)  

        out_chunks = [torch.zeros_like(x_g) for x_g in x_chunks]
        
        for g, (x_g, e0_g) in enumerate(zip(x_chunks, e0_chunks)):
            if should_forward_groupe[g]==True: 
                grid_sizes[0] =  group_size
                kwargs = dict(
                    e=e0_g,
                    grid_sizes=grid_sizes,
                    freqs=self.freqs,
                    context=context,
                    block_mask=self.block_mask,
                    group_idx=g,
                    cond_flag=cond_flag,
                    num_groups=num_groups,
                    update_mask_per_group_list=update_mask_per_group_list,
                    kv_cluster=self.kv_cluster,
                    use_kvrange=self.use_kvrange,
                    use_compress=self.use_compress,
                )

                modulated_inp = e0_g     
                cnt_vec   = self.cnt_even if cond_flag else self.cnt_odd
                step_cnt  = cnt_vec[g]
                if cond_flag:
                    acc   = getattr(self, 'accumulated_rel_l1_distance_even', {})
                    prev  = getattr(self, 'previous_e0_even', {})
                    res   = getattr(self, 'previous_residual_even', {})
                else:
                    acc   = getattr(self, 'accumulated_rel_l1_distance_odd', {})
                    prev  = getattr(self, 'previous_e0_odd', {})
                    res   = getattr(self, 'previous_residual_odd', {})

                if self.enable_teacache and update_mask_per_group_list[g]==True: 
                    if step_cnt < self.ret_steps or step_cnt >= self.cutoff_steps: 
                        should_calc = True
                        acc[g] = 0.0
                    else:
                        prev_feat = prev[g]
                        rescale_func = np.poly1d(self.coefficients)
                        dist = rescale_func(((modulated_inp - prev_feat).abs().mean() / prev_feat.abs().mean()).cpu().item())
                        acc[g] = acc[g] + dist
                        should_calc = acc[g] >= self.teacache_thresh
                        if should_calc:
                            acc[g] = 0.0
                    prev[g] = modulated_inp.clone()
                    if cond_flag: 
                        self.accumulated_rel_l1_distance_even = acc
                        self.previous_e0_even = prev
                    else:
                        self.accumulated_rel_l1_distance_odd = acc
                        self.previous_e0_odd  = prev
                else:
                    should_calc = True
            
                if not should_calc:
                    if cond_flag:
                        self.skip_even[g].append(self.cnt//2+1)
                    else:
                        self.skip_odd[g].append((self.cnt+1)//2)
                    x_g = x_g + res[g]
                else:
                    ori_g = x_g.clone()
                    for block in self.blocks:
                        sa = getattr(block, 'self_attn', None)
                        if sa is not None:
                            sa._lowres_ssa_current_step_cnt = int(step_cnt)
                            sa._lowres_ssa_current_group_idx = int(g)
                        x_g = block(x_g,**kwargs)
                    if update_mask_per_group_list[g]==True:
                        res[g] = x_g - ori_g
                        if cond_flag:
                            self.previous_residual_even = res
                        else:
                            self.previous_residual_odd = res
                if update_mask_per_group_list[g]==True:
                    cnt_vec[g] = cnt_vec[g]+1

                    if cnt_vec[g] >= self.inference_steps: 
                        if cond_flag:
                            self.kv_cluster.clean_chunk_idx_even.append(g) 
                        else:
                            self.kv_cluster.clean_chunk_idx_odd.append(g)
                        
                    if cond_flag:
                        self.cnt_even = cnt_vec
                    else:
                        self.cnt_odd = cnt_vec

                out_chunks[g] = x_g
            else:
                continue

        self.cnt = self.cnt + 1
        

        x = torch.cat(out_chunks, dim=1)

        x = self.head(x, e)

        grid_sizes[2] = self.latent_width
        grid_sizes[1] = self.latent_height
        grid_sizes[0] = group_size * num_groups

        # unpatchify
        x = self.unpatchify(x, grid_sizes)

        return x.float()

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        bs = x.shape[0]
        x = x.view(bs, *grid_sizes, *self.patch_size, c)
        x = torch.einsum("bfhwpqrc->bcfphqwr", x)
        x = x.reshape(bs, c, *[i * j for i, j in zip(grid_sizes, self.patch_size)])

        return x

    def set_ar_attention(self, causal_block_size):
        self.num_frame_per_block = causal_block_size
        self.flag_causal_attention = True
        for block in self.blocks:
            block.set_ar_attention()

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)

        if self.inject_sample_info:
            nn.init.normal_(self.fps_embedding.weight, std=0.02)

            for m in self.fps_projection.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.02)

            nn.init.zeros_(self.fps_projection[-1].weight)
            nn.init.zeros_(self.fps_projection[-1].bias)

        # init output layer
        nn.init.zeros_(self.head.head.weight)
