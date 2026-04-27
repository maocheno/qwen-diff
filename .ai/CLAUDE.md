# qwen3vl assistant notes

- Main project root: `/efs/share/250911/qwen3vl`.
- Local lmms-eval fork: `/efs/share/250911/qwen3vl/lmms-eval`.
- Custom lmms-eval model id: `d_qwen3_vl`.
- Model registration: `lmms-eval/lmms_eval/models/__init__.py`.
- Model implementation: `lmms-eval/lmms_eval/models/simple/d_qwen3_vl.py`.
- Online auto-eval script: `lmms-eval/examples/models/d_qwen3_vl_auto_eval.sh`.
- Online default tasks: `ai2d,chartqa,mme,mmbench_en_dev,mathvista_testmini_cot,realworldqa`.
- Auto-eval should use stock online lmms-eval tasks and should not add `--include_path` for local `_local` YAMLs unless explicitly requested.
- Multi-GPU evaluation strategy: launch one subprocess per benchmark, and pin each subprocess to one GPU with `CUDA_VISIBLE_DEVICES=<gpu>`.
- Keep `d_qwen3_vl` lmms-eval batch size at 1 unless the wrapper implementation is changed and verified.
- Avoid broad `git add -A` in this repo because it contains large ignored checkpoints, tokenized datasets, and evaluation outputs.
