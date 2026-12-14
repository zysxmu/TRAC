# Code for 'TRAC: Trajectory-aware Reuse and Adaptive Correction for Efficient Autoregressive Video Generation (https://arxiv.org/abs/2610.02779)'

TRAC implementations for SkyReels-V2-DF-1.3B-540P and FramePack-F1.

## SkyReels-V2 environment

Linux, an NVIDIA GPU, and a CUDA toolkit compatible with PyTorch CUDA 12.4 are required.

```bash
conda env create -f environment.yml
conda activate trac
pip install flash-attn==2.7.4.post1 --no-build-isolation

git clone https://github.com/mikeallen39/FlowCache.git third_party/FlowCache
git -C third_party/FlowCache checkout 1cdd43de8e3be3ab241715a780b7ccb48a53edd1
export SKYREELS_REPO="$PWD/third_party/FlowCache/FlowCache4SkyReels-V2"
cp -n "$SKYREELS_REPO/skyreels_v2_infer/modules/transformer_flowcache.py" \
  "$SKYREELS_REPO/skyreels_v2_infer/modules/transformer_flowcache.py.original"
cp skyreels/transformer_trac.py "$SKYREELS_REPO/skyreels_v2_infer/modules/transformer_flowcache.py"
cp -n "$SKYREELS_REPO/skyreels_v2_infer/modules/compression/__init__.py" \
  "$SKYREELS_REPO/skyreels_v2_infer/modules/compression/__init__.py.original"
cp skyreels/compression_init.py "$SKYREELS_REPO/skyreels_v2_infer/modules/compression/__init__.py"

export MODEL_DIR="/path/to/SkyReels-V2-DF-1.3B-540P"
```

Download the [SkyReels-V2-DF-1.3B-540P weights](https://huggingface.co/Skywork/SkyReels-V2-DF-1.3B-540P) into `MODEL_DIR`.

## SkyReels-V2 calibration

RCS calibration collects dense observations and selects the shared and first-group paths using calibration prompt indices 3--22. ATGS and SSC are disabled during this stage.

```bash
CUDA_VISIBLE_DEVICES=0 python -B calibrate.py rcs \
  --model_id "$MODEL_DIR" \
  --out_dir outputs/calibration/rcs
```

Fix the selected RCS paths, collect guidance residuals with SSC disabled, and select the ATGS schedule:

```bash
CUDA_VISIBLE_DEVICES=0 python -B calibrate.py atgs \
  --model_id "$MODEL_DIR" \
  --shared_schedule outputs/calibration/rcs/shared/best_shared_schedule_robust_pareto.json \
  --first_schedule outputs/calibration/rcs/first/selected_boundary_schedule.json \
  --out_dir outputs/calibration/atgs
```

The selected ATGS schedule is saved to `outputs/calibration/atgs/schedules/gcrs_v2_magcos_flat_k72.json`.

## SkyReels-V2 single-video inference

The default commands use the supplied frozen schedules and enable RCS, ATGS, and SSC: 177 frames, 50 denoising steps, CFG 6.0, shift 8.0, seed 123, and 24 fps. The frozen execution graph uses 86 conditional predictions and 72 guidance refreshes.

```bash
CUDA_VISIBLE_DEVICES=0 python -B inference.py \
  --model_id "$MODEL_DIR" \
  --prompt "A cat walks through a sunlit garden." \
  --out_dir outputs/example
```

The video is saved as `outputs/example/video.mp4`. To use newly calibrated schedules, add these options to either inference command:

```bash
  --shared_schedule outputs/calibration/rcs/shared/best_shared_schedule_robust_pareto.json \
  --first_schedule outputs/calibration/rcs/first/selected_boundary_schedule.json \
  --atgs_schedule outputs/calibration/atgs/schedules/gcrs_v2_magcos_flat_k72.json
```

Recalibration produces a new selection; use the bundled frozen schedules to reproduce the reported configuration.

## SkyReels-V2 full VBench validation

Install [VBench](https://github.com/Vchitect/VBench) and its evaluation models in a separate environment using the upstream installation instructions. Use revision `98c21aa533342ec43e319cb3fedf46b51399a502`.

```bash
git clone https://github.com/Vchitect/VBench.git third_party/VBench
git -C third_party/VBench checkout 98c21aa533342ec43e319cb3fedf46b51399a502
export VBENCH_REPO="$PWD/third_party/VBench"
export VBENCH_PYTHON="/path/to/vbench/environment/bin/python"

CUDA_VISIBLE_DEVICES=0 python -B vbench.py \
  --model_id "$MODEL_DIR" \
  --out_dir outputs/vbench946 \
  --vbench_repo "$VBENCH_REPO" \
  --vbench_python "$VBENCH_PYTHON"
```

This command generates all 946 videos using `data/vbench946.jsonl`, evaluates all 16 dimensions, and computes the official normalized Quality, Semantic, and Total scores. The 11 generation groups supply the videos shared by the 16 evaluation dimensions. Videos remain in `outputs/vbench946/videos/<dimension>/`; the original merge order creates `outputs/vbench946/videos_all/` for evaluation. Scores are saved to `outputs/vbench946/evaluation/scores.json`.

To evaluate an already completed 946-video run:

```bash
CUDA_VISIBLE_DEVICES=0 python -B vbench.py \
  --stage evaluate \
  --out_dir outputs/vbench946 \
  --vbench_repo "$VBENCH_REPO" \
  --vbench_python "$VBENCH_PYTHON"
```

## FramePack-F1 environment

```bash
conda env create -f framepack/environment.yml
conda activate trac-framepack
pip install flash-attn==2.7.4.post1 --no-build-isolation

git clone https://github.com/lllyasviel/FramePack.git third_party/FramePack
git -C third_party/FramePack checkout 97fe5dbe06ac1f337ece08935b1076a35eefeeb9
export FP_REPO="$PWD/third_party/FramePack"
export FP_WEIGHTS="/path/to/framepack_weights"
```

Place the following model repositories in `FP_WEIGHTS`, using these directory names:

- `HunyuanVideo`: [hunyuanvideo-community/HunyuanVideo](https://huggingface.co/hunyuanvideo-community/HunyuanVideo)
- `flux_redux_bfl`: [lllyasviel/flux_redux_bfl](https://huggingface.co/lllyasviel/flux_redux_bfl)
- `FramePack_F1_I2V_HY_20250503`: [lllyasviel/FramePack_F1_I2V_HY_20250503](https://huggingface.co/lllyasviel/FramePack_F1_I2V_HY_20250503)

Install VBench-I2V and its evaluation models using the upstream instructions, in a separate evaluation environment:

```bash
git clone https://github.com/Vchitect/VBench.git third_party/VBench-I2V
git -C third_party/VBench-I2V checkout fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490
export FP_VBENCH_REPO="$PWD/third_party/VBench-I2V"
export FP_VBENCH_PYTHON="/path/to/vbench-i2v/environment/bin/python"

(cd "$FP_VBENCH_REPO" && bash vbench2_beta_i2v/download_data.sh)
export FP_IMAGE_ROOT="$FP_VBENCH_REPO/vbench2_beta_i2v/data/crop/1-1"

"$FP_VBENCH_PYTHON" -c "import torch; torch.hub.load('facebookresearch/co-tracker:main', 'cotracker2', pretrained=True, trust_repo=True)"
```

`FP_IMAGE_ROOT` must contain the official square crops from the [VBench-I2V Image Suite](https://github.com/Vchitect/VBench/tree/master/vbench2_beta_i2v). The supplied manifests retain the original prompt-image pairs and check each input image against its recorded SHA-256.

## FramePack-F1 calibration

Collect dense RCS observations on the fixed 20 calibration pairs, then select the first-section and later-section paths with budgets 20 and 8:

```bash
CUDA_VISIBLE_DEVICES=0 python -B framepack/calibrate.py rcs \
  --repo "$FP_REPO" --weight_root "$FP_WEIGHTS" \
  --image_root "$FP_IMAGE_ROOT" \
  --out_dir outputs/framepack/calibration/rcs
```

Fix these RCS paths, collect guidance residuals with SSC disabled, and select 36 ATGS refresh events:

```bash
CUDA_VISIBLE_DEVICES=0 python -B framepack/calibrate.py atgs \
  --repo "$FP_REPO" --weight_root "$FP_WEIGHTS" \
  --image_root "$FP_IMAGE_ROOT" \
  --first_schedule outputs/framepack/calibration/rcs/selected_first.json \
  --later_schedule outputs/framepack/calibration/rcs/selected_later.json \
  --out_dir outputs/framepack/calibration/atgs
```

## FramePack-F1 single-video inference

The default configuration uses the supplied FramePack-local schedules with RCS, ATGS, and SSC: 25 steps per section, CFG 6.0, seed 1024, and 5 seconds of video. The frozen RCS budgets are 20/8, and ATGS refreshes 36 of its 44 events.

```bash
CUDA_VISIBLE_DEVICES=0 python -B framepack/inference.py \
  --repo "$FP_REPO" --weight_root "$FP_WEIGHTS" \
  --image_path /path/to/input.png \
  --prompt "A cyclist rides along a mountain road." \
  --out_dir outputs/framepack/example
```

The video is saved as `outputs/framepack/example/videos/sample.mp4`. To use recalibrated schedules, append:

```bash
  --first_schedule outputs/framepack/calibration/rcs/selected_first.json \
  --later_schedule outputs/framepack/calibration/rcs/selected_later.json \
  --atgs_schedule outputs/framepack/calibration/atgs/selected_atgs.json
```

## FramePack-F1 complete 94-pair I2V validation

```bash
CUDA_VISIBLE_DEVICES=0 python -B framepack/vbench.py \
  --repo "$FP_REPO" --weight_root "$FP_WEIGHTS" \
  --image_root "$FP_IMAGE_ROOT" \
  --vbench_repo "$FP_VBENCH_REPO" \
  --vbench_python "$FP_VBENCH_PYTHON" \
  --out_dir outputs/framepack/vbench94
```

This command generates every pair in the fixed 94-pair subset and runs the original nine-dimension VBench-I2V evaluator. Scores are saved to `outputs/framepack/vbench94/evaluation/score_summary.json`. Use `--stage evaluate` with the same arguments to evaluate an already completed run.


If you find this code useful, please consider citing our paper:

```
@misc{song2026tractrajectoryawarereuseadaptive,
      title={TRAC: Trajectory-aware Reuse and Adaptive Correction for Efficient Autoregressive Video Generation}, 
      author={Jiaxing Song and Weiqi Yan and You Huang and Mingte Qiu and Huazhong Liu and Xiaofeng Zhu and Yunshan Zhong},
      year={2026},
      eprint={2610.02779},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2610.02779}, 
}
```

