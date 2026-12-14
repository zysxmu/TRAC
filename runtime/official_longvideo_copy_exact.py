#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Union

import numpy as np
import torch
from diffusers.image_processor import PipelineImageInput
from tqdm import tqdm

from backend import REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skyreels_v2_infer import DiffusionForcingPipeline
from skyreels_v2_infer.scheduler.fm_solvers_unipc import FlowUniPCMultistepScheduler


def make_runtime_args(use_kvrange: bool = False, use_compress: bool = False, kvrange: int = 0, budget_block: int = 0, nooptimize: bool = False):
    return SimpleNamespace(
        use_kvrange=use_kvrange,
        use_compress=use_compress,
        kvrange=kvrange,
        budget_block=budget_block,
        nooptimize=nooptimize,
    )


class OfficialLongVideoCopyExactPipeline(DiffusionForcingPipeline):
    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Union[str, List[str]] = "",
        image: PipelineImageInput = None,
        end_image: PipelineImageInput = None,
        height: int = 480,
        width: int = 832,
        num_frames: int = 97,
        num_inference_steps: int = 50,
        shift: float = 1.0,
        guidance_scale: float = 5.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        overlap_history: int = None,
        addnoise_condition: int = 0,
        base_num_frames: int = 97,
        ar_step: int = 5,
        causal_block_size: int = None,
        fps: int = 24,
        args=None,
    ):
        self.transformer.use_kvrange = args.use_kvrange
        self.transformer.use_compress = args.use_compress
        latent_height = height // 8
        latent_width = width // 8
        latent_length = (num_frames - 1) // 4 + 1

        self._guidance_scale = guidance_scale

        i2v_extra_kwrags = {}
        prefix_video = None
        predix_video_latent_length = 0
        end_video = None
        end_video_latent_length = 0

        if image:
            prefix_video, predix_video_latent_length = self.encode_image(image, height, width, num_frames)

        if end_image:
            end_video, end_video_latent_length = self.encode_image(end_image, height, width, num_frames)

        self.text_encoder.to(self.device)
        prompt_embeds = self.text_encoder.encode(prompt).to(self.transformer.dtype)
        if self.do_classifier_free_guidance:
            negative_prompt_embeds = self.text_encoder.encode(negative_prompt).to(self.transformer.dtype)
        if self.offload:
            self.text_encoder.cpu()
            torch.cuda.empty_cache()

        self.scheduler.set_timesteps(num_inference_steps, device=prompt_embeds.device, shift=shift)
        init_timesteps = self.scheduler.timesteps
        if causal_block_size is None:
            causal_block_size = self.transformer.num_frame_per_block
        fps_embeds = [fps] * prompt_embeds.shape[0]
        fps_embeds = [0 if i == 16 else 1 for i in fps_embeds]
        transformer_dtype = self.transformer.dtype
        if overlap_history is None or base_num_frames is None or num_frames <= base_num_frames:
            latent_shape = [16, latent_length, latent_height, latent_width]
            latents = self.prepare_latents(
                latent_shape, dtype=transformer_dtype, device=prompt_embeds.device, generator=generator
            )
            latents = [latents]
            if prefix_video is not None:
                latents[0][:, :predix_video_latent_length] = prefix_video[0].to(transformer_dtype)

            if end_video is not None:
                latents[0] = torch.cat([latents[0], end_video[0].to(transformer_dtype)], dim=1)

            base_num_frames = num_frames
            base_num_frames = (base_num_frames - 1) // 4 + 1 if base_num_frames is not None else latent_length
            if end_video is not None:
                base_num_frames += end_video_latent_length
                latent_length += end_video_latent_length

            step_matrix, _, step_update_mask, valid_interval = self.generate_timestep_matrix(
                latent_length, init_timesteps, base_num_frames, ar_step, predix_video_latent_length, causal_block_size
            )
            if end_video is not None:
                step_matrix[:, -end_video_latent_length:] = 0
                step_update_mask[:, -end_video_latent_length:] = False

            sample_schedulers = []
            for _ in range(latent_length):
                sample_scheduler = FlowUniPCMultistepScheduler(
                    num_train_timesteps=1000, shift=1, use_dynamic_shifting=False
                )
                sample_scheduler.set_timesteps(num_inference_steps, device=prompt_embeds.device, shift=shift)
                sample_schedulers.append(sample_scheduler)
            sample_schedulers_counter = [0] * latent_length
            self.transformer.to(self.device)
            for i, timestep_i in enumerate(tqdm(step_matrix)):
                update_mask_i = step_update_mask[i]
                valid_interval_i = valid_interval[i]
                valid_interval_start, valid_interval_end = valid_interval_i
                timestep = timestep_i[None, valid_interval_start:valid_interval_end].clone()
                latent_model_input = [latents[0][:, valid_interval_start:valid_interval_end, :, :].clone()]
                if addnoise_condition > 0 and valid_interval_start < predix_video_latent_length:
                    noise_factor = 0.001 * addnoise_condition
                    timestep_for_noised_condition = addnoise_condition
                    latent_model_input[0][:, valid_interval_start:predix_video_latent_length] = (
                        latent_model_input[0][:, valid_interval_start:predix_video_latent_length] * (1.0 - noise_factor)
                        + torch.randn_like(latent_model_input[0][:, valid_interval_start:predix_video_latent_length])
                        * noise_factor
                    )
                    timestep[:, valid_interval_start:predix_video_latent_length] = timestep_for_noised_condition
                if not self.do_classifier_free_guidance:
                    noise_pred = self.transformer(
                        torch.stack([latent_model_input[0]]),
                        t=timestep,
                        context=prompt_embeds,
                        fps=fps_embeds,
                        update_mask_i=update_mask_i,
                        **i2v_extra_kwrags,
                    )[0]
                else:
                    noise_pred_cond = self.transformer(
                        torch.stack([latent_model_input[0]]),
                        t=timestep,
                        context=prompt_embeds,
                        fps=fps_embeds,
                        update_mask_i=update_mask_i,
                        **i2v_extra_kwrags,
                    )[0]
                    noise_pred_uncond = self.transformer(
                        torch.stack([latent_model_input[0]]),
                        t=timestep,
                        context=negative_prompt_embeds,
                        fps=fps_embeds,
                        update_mask_i=update_mask_i,
                        **i2v_extra_kwrags,
                    )[0]
                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
                for idx in range(valid_interval_start, valid_interval_end):
                    if update_mask_i[idx].item():
                        latents[0][:, idx] = sample_schedulers[idx].step(
                            noise_pred[:, idx - valid_interval_start],
                            timestep_i[idx],
                            latents[0][:, idx],
                            return_dict=False,
                            generator=generator,
                        )[0]
                        sample_schedulers_counter[idx] += 1
            if self.offload:
                self.transformer.cpu()
                torch.cuda.empty_cache()
            x0 = latents[0].unsqueeze(0)
            if end_video is not None:
                x0 = latents[0][:, :-end_video_latent_length].unsqueeze(0)

            videos = self.vae.decode(x0)
            videos = (videos / 2 + 0.5).clamp(0, 1)
            videos = [video for video in videos]
            videos = [video.permute(1, 2, 3, 0) * 255 for video in videos]
            videos = [video.cpu().numpy().astype(np.uint8) for video in videos]
            return videos
        else:
            base_num_frames = (base_num_frames - 1) // 4 + 1 if base_num_frames is not None else latent_length
            overlap_history_frames = (overlap_history - 1) // 4 + 1
            self.transformer.overlap_frames = overlap_history_frames
            self.transformer.group_size = causal_block_size
            self.transformer.num_groups = base_num_frames // causal_block_size

            if hasattr(self.transformer, 'kv_cluster'):
                self.transformer.kv_cluster.kvrange = args.kvrange
                self.transformer.kv_cluster.budget_block = args.budget_block
                self.transformer.kv_cluster.budget = int(args.budget_block * causal_block_size * latent_height * latent_width / 4.0)

            self.transformer.inference_steps = num_inference_steps
            n_iter = 1 + (latent_length - base_num_frames - 1) // (base_num_frames - overlap_history_frames) + 1
            print(f"n_iter:{n_iter}")
            output_video = None
            for i in range(n_iter):
                self.transformer.clear_teacache()
                if hasattr(self.transformer, 'kv_cluster'):
                    self.transformer.kv_cluster.clean_chunk_idx_even = []
                    self.transformer.kv_cluster.clean_chunk_idx_odd = []
                if args.nooptimize:
                    self.transformer.optimize = False
                else:
                    self.transformer.optimize = True
                self.transformer.accumulated_rel_l1_distance_even = [0.0]*self.transformer.num_groups
                self.transformer.accumulated_rel_l1_distance_odd = [0.0]*self.transformer.num_groups
                self.transformer.previous_e0_even = [None]*self.transformer.num_groups
                self.transformer.previous_e0_odd = [None]*self.transformer.num_groups
                self.transformer.previous_residual_even = [None]*self.transformer.num_groups
                self.transformer.previous_residual_odd = [None]*self.transformer.num_groups
                self.transformer.cnt_even = [0]*self.transformer.num_groups
                self.transformer.cnt_odd = [0]*self.transformer.num_groups
                self.transformer.cnt = 0
                self.transformer.skip_even =  [[] for _ in range(self.transformer.num_groups)]
                self.transformer.skip_odd =  [[] for _ in range(self.transformer.num_groups)]
                if output_video is not None:
                    prefix_video = output_video[:, -overlap_history:].to(prompt_embeds.device)
                    prefix_video = [self.vae.encode(prefix_video.unsqueeze(0))[0]]
                    if prefix_video[0].shape[1] % causal_block_size != 0:
                        truncate_len = prefix_video[0].shape[1] % causal_block_size
                        print("the length of prefix video is truncated for the casual block size alignment.")
                        prefix_video[0] = prefix_video[0][:, : prefix_video[0].shape[1] - truncate_len]
                    predix_video_latent_length = prefix_video[0].shape[1]
                    finished_frame_num = i * (base_num_frames - overlap_history_frames) + overlap_history_frames
                    left_frame_num = latent_length - finished_frame_num
                    base_num_frames_iter = min(left_frame_num + overlap_history_frames, base_num_frames)
                    if ar_step > 0 and self.transformer.enable_teacache:
                        num_steps = num_inference_steps + ((base_num_frames_iter - overlap_history_frames) // causal_block_size - 1) * ar_step
                        self.transformer.num_steps = num_steps
                        self.transformer.overlap = True
                else:
                    self.transformer.overlap = False
                    base_num_frames_iter = base_num_frames

                latent_shape = [16, base_num_frames_iter, latent_height, latent_width]
                latents = self.prepare_latents(
                    latent_shape, dtype=transformer_dtype, device=prompt_embeds.device, generator=generator
                )
                latents = [latents]
                if prefix_video is not None:
                    latents[0][:, :predix_video_latent_length] = prefix_video[0].to(transformer_dtype)

                if end_video is not None and i == n_iter - 1:
                    base_num_frames_iter += end_video_latent_length
                    latents[0] = torch.cat([latents[0], end_video[0].to(transformer_dtype)], dim=1)

                step_matrix, _, step_update_mask, valid_interval = self.generate_timestep_matrix(
                    base_num_frames_iter,
                    init_timesteps,
                    base_num_frames_iter,
                    ar_step,
                    predix_video_latent_length,
                    causal_block_size,
                )
                if end_video is not None and i == n_iter - 1:
                    step_matrix[:, -end_video_latent_length:] = 0
                    step_update_mask[:, -end_video_latent_length:] = False

                sample_schedulers = []
                for _ in range(base_num_frames_iter):
                    sample_scheduler = FlowUniPCMultistepScheduler(
                        num_train_timesteps=1000, shift=1, use_dynamic_shifting=False
                    )
                    sample_scheduler.set_timesteps(num_inference_steps, device=prompt_embeds.device, shift=shift)
                    sample_schedulers.append(sample_scheduler)
                sample_schedulers_counter = [0] * base_num_frames_iter
                self.transformer.to(self.device)
                for i, timestep_i in enumerate(tqdm(step_matrix)):
                    update_mask_i = step_update_mask[i]
                    valid_interval_i = valid_interval[i]
                    valid_interval_start, valid_interval_end = valid_interval_i
                    timestep = timestep_i[None, valid_interval_start:valid_interval_end].clone()
                    latent_model_input = [latents[0][:, valid_interval_start:valid_interval_end, :, :].clone()]
                    if addnoise_condition > 0 and valid_interval_start < predix_video_latent_length:
                        noise_factor = 0.001 * addnoise_condition
                        timestep_for_noised_condition = addnoise_condition
                        latent_model_input[0][:, valid_interval_start:predix_video_latent_length] = (
                            latent_model_input[0][:, valid_interval_start:predix_video_latent_length]
                            * (1.0 - noise_factor)
                            + torch.randn_like(
                                latent_model_input[0][:, valid_interval_start:predix_video_latent_length]
                            )
                            * noise_factor
                        )
                        timestep[:, valid_interval_start:predix_video_latent_length] = timestep_for_noised_condition
                    if not self.do_classifier_free_guidance:
                        noise_pred = self.transformer(
                            torch.stack([latent_model_input[0]]),
                            t=timestep,
                            context=prompt_embeds,
                            fps=fps_embeds,
                            update_mask_i=update_mask_i,
                            **i2v_extra_kwrags,
                        )[0]
                    else:
                        noise_pred_cond = self.transformer(
                            torch.stack([latent_model_input[0]]),
                            t=timestep,
                            context=prompt_embeds,
                            fps=fps_embeds,
                            update_mask_i=update_mask_i,
                            **i2v_extra_kwrags,
                        )[0]
                        noise_pred_uncond = self.transformer(
                            torch.stack([latent_model_input[0]]),
                            t=timestep,
                            context=negative_prompt_embeds,
                            fps=fps_embeds,
                            update_mask_i=update_mask_i,
                            **i2v_extra_kwrags,
                        )[0]
                        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
                    for idx in range(valid_interval_start, valid_interval_end):
                        if update_mask_i[idx].item():
                            latents[0][:, idx] = sample_schedulers[idx].step(
                                noise_pred[:, idx - valid_interval_start],
                                timestep_i[idx],
                                latents[0][:, idx],
                                return_dict=False,
                                generator=generator,
                            )[0]
                            sample_schedulers_counter[idx] += 1

                for groupe_idx in range(len(self.transformer.skip_even)):
                    if len(self.transformer.skip_even[groupe_idx]) ==0:
                        print(f"block { groupe_idx+1 } not skip any step")
                    else:
                        for skip_cnt_idx in range(len(self.transformer.skip_even[groupe_idx])):
                            print(f"block { groupe_idx+1 } skip at step {self.transformer.skip_even[groupe_idx][skip_cnt_idx]}")

                if self.offload:
                    self.transformer.cpu()
                    torch.cuda.empty_cache()
                x0 = latents[0].unsqueeze(0)
                if end_video is not None and i == n_iter - 1:
                    x0 = latents[0][:, :-end_video_latent_length].unsqueeze(0)

                videos = [self.vae.decode(x0)[0]]
                if output_video is None:
                    output_video = videos[0].clamp(-1, 1).cpu()
                else:
                    output_video = torch.cat(
                        [output_video, videos[0][:, overlap_history:].clamp(-1, 1).cpu()], 1
                    )
            output_video = [(output_video / 2 + 0.5).clamp(0, 1)]
            output_video = [video for video in output_video]
            output_video = [video.permute(1, 2, 3, 0) * 255 for video in output_video]
            output_video = [video.cpu().numpy().astype(np.uint8) for video in output_video]
            return output_video


def init_copy_exact_pipe(model_id: str, offload: bool):
    return OfficialLongVideoCopyExactPipeline(
        model_path=model_id,
        dit_path=model_id,
        device=torch.device('cuda'),
        weight_dtype=torch.bfloat16,
        use_usp=False,
        offload=offload,
        use_kvrange=False,
    )
