# d_qwen3_vl lmms-eval online auto evaluation

This guide describes the online lmms-eval flow for the custom `d_qwen3_vl` model in this repository.

## Script

```bash
/efs/share/250911/qwen3vl/lmms-eval/examples/models/d_qwen3_vl_auto_eval.sh
```

The script uses stock lmms-eval task names and does not pass `--include_path`, so it does not use local `_local` task YAML files.

Default online tasks:

```text
ai2d,chartqa,mme,mmbench_en_dev,mathvista_testmini_cot,realworldqa
```

## Setup

Run from any directory; the script automatically changes into the local lmms-eval fork before launching each benchmark.

If an online dataset requires Hugging Face authentication, set `HF_TOKEN` first:

```bash
export HF_TOKEN=your_huggingface_token
```

The default checkpoint is:

```text
/efs/share/250911/qwen3vl/Qwen3-VL-8B-Instruct_blk4
```

Override it with `PRETRAINED=/path/to/checkpoint`.

## Full multi-GPU run

Use one GPU per benchmark. For the default six benchmarks, provide six GPUs:

```bash
PRETRAINED=/efs/share/250911/qwen3vl/Qwen3-VL-8B-Instruct_blk4 \
GPUS=0,1,2,3,4,5 \
bash /efs/share/250911/qwen3vl/lmms-eval/examples/models/d_qwen3_vl_auto_eval.sh
```

Each benchmark is launched as a separate subprocess with exactly one visible GPU:

```text
CUDA_VISIBLE_DEVICES=<one_gpu> uv run python -m lmms_eval ... --tasks <one_task>
```

## Smoke test

Use a small `LIMIT` before launching a full run:

```bash
PRETRAINED=/efs/share/250911/qwen3vl/Qwen3-VL-8B-Instruct_blk4 \
TASKS=ai2d \
GPUS=0 \
LIMIT=1 \
bash /efs/share/250911/qwen3vl/lmms-eval/examples/models/d_qwen3_vl_auto_eval.sh
```

A slightly larger check:

```bash
PRETRAINED=/efs/share/250911/qwen3vl/Qwen3-VL-8B-Instruct_blk4 \
TASKS=ai2d,chartqa \
GPUS=0,1 \
LIMIT=8 \
bash /efs/share/250911/qwen3vl/lmms-eval/examples/models/d_qwen3_vl_auto_eval.sh
```

## Dry run

Print the commands without executing lmms-eval:

```bash
DRY_RUN=1 TASKS=ai2d,chartqa GPUS=0,1 \
bash /efs/share/250911/qwen3vl/lmms-eval/examples/models/d_qwen3_vl_auto_eval.sh
```

The printed commands should not contain `--include_path`.

## Useful overrides

```bash
DIFFUSION_MODE=echo
MAX_PIXELS=1605632
BLOCK_LENGTH=4
DENOISING_STEPS=1
FUSED_DECODE=False
GEN_LENGTH=128
CONFIDENCE_THRESHOLD=0.85
REMASKING_STRATEGY=low_confidence_dynamic
TORCH_DTYPE=bfloat16
VERBOSITY=INFO
```

Example:

```bash
TASKS=realworldqa GPUS=0 LIMIT=8 GEN_LENGTH=256 DENOISING_STEPS=2 \
bash /efs/share/250911/qwen3vl/lmms-eval/examples/models/d_qwen3_vl_auto_eval.sh
```

Keep `BATCH_SIZE=1`. The current `d_qwen3_vl` lmms-eval wrapper only supports batch size 1 safely.

## Output layout

Default output root:

```text
/efs/share/250911/qwen3vl/eval_results/lmms_eval_online
```

Each run creates:

```text
<OUTPUT_ROOT>/<RUN_NAME>/
  logs/
    ai2d.log
    chartqa.log
    ...
  ai2d/
  chartqa/
  mme/
  mmbench_en_dev/
  mathvista_testmini_cot/
  realworldqa/
```

Override the run name or output root if needed:

```bash
RUN_NAME=my_eval_run OUTPUT_ROOT=/path/to/results \
bash /efs/share/250911/qwen3vl/lmms-eval/examples/models/d_qwen3_vl_auto_eval.sh
```

## Troubleshooting

### Not enough GPUs

The script requires at least one GPU per selected benchmark:

```text
[error] Need at least one GPU per benchmark
```

Reduce `TASKS` or provide more IDs in `GPUS`.

### Hugging Face authentication

If dataset loading fails with an authorization or gated-dataset error, set `HF_TOKEN` and retry.

### Batch size error

If you see:

```text
[error] d_qwen3_vl currently supports batch size 1
```

unset `BATCH_SIZE` or set `BATCH_SIZE=1`.

### Wrong GPU visibility

Each subprocess should see one GPU only. Prefer explicit `GPUS=0,1,...` rather than relying on inherited `CUDA_VISIBLE_DEVICES` when launching many benchmarks.

### Dataset cache or network failures

Online lmms-eval tasks may download datasets the first time they run. Check the per-task log under `<RUN_NAME>/logs/<task>.log` for the real dataset or network error.
