#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LMMS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PRETRAINED="${PRETRAINED:-/efs/share/250911/qwen3vl/Qwen3-VL-8B-Instruct_blk4}"
TASKS="${TASKS:-ai2d,chartqa,mme,mmbench_en_dev,mathvista_testmini_cot,realworldqa}"
GPUS="${GPUS:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/efs/share/250911/qwen3vl/eval_results/lmms_eval_online}"
RUN_NAME="${RUN_NAME:-d_qwen3_vl_$(date +%Y%m%d_%H%M%S)}"

DIFFUSION_MODE="${DIFFUSION_MODE:-echo}"
MAX_PIXELS="${MAX_PIXELS:-1605632}"
BLOCK_LENGTH="${BLOCK_LENGTH:-4}"
DENOISING_STEPS="${DENOISING_STEPS:-1}"
FUSED_DECODE="${FUSED_DECODE:-False}"
GEN_LENGTH="${GEN_LENGTH:-128}"
CONFIDENCE_THRESHOLD="${CONFIDENCE_THRESHOLD:-0.85}"
REMASKING_STRATEGY="${REMASKING_STRATEGY:-low_confidence_dynamic}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
BATCH_SIZE="${BATCH_SIZE:-1}"
VERBOSITY="${VERBOSITY:-INFO}"
LIMIT="${LIMIT:-}"
DRY_RUN="${DRY_RUN:-0}"

split_csv() {
  local value="$1"
  local -n split_csv_out="$2"
  local old_ifs="${IFS}"
  IFS=',' read -r -a split_csv_out <<< "${value}"
  IFS="${old_ifs}"
}

infer_gpus() {
  local -n infer_gpus_out="$1"
  if [[ -n "${GPUS}" ]]; then
    split_csv "${GPUS}" infer_gpus_out
    return
  fi

  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    split_csv "${CUDA_VISIBLE_DEVICES}" infer_gpus_out
    return
  fi

  if command -v nvidia-smi >/dev/null 2>&1; then
    mapfile -t infer_gpus_out < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
    return
  fi

  infer_gpus_out=(0)
}

quote_cmd() {
  printf '%q ' "$@"
  printf '\n'
}

run_task() {
  local task="$1"
  local gpu="$2"
  local output_dir="$3"
  local log_file="$4"
  local model_args="pretrained=${PRETRAINED},device_map=cuda,diffusion_mode=${DIFFUSION_MODE},max_pixels=${MAX_PIXELS},block_length=${BLOCK_LENGTH},denoising_steps=${DENOISING_STEPS},fused_decode=${FUSED_DECODE},gen_length=${GEN_LENGTH},confidence_threshold=${CONFIDENCE_THRESHOLD},remasking_strategy=${REMASKING_STRATEGY},torch_dtype=${TORCH_DTYPE},batch_size=1"

  local cmd=(
    uv run python -m lmms_eval
    --model d_qwen3_vl
    --model_args "${model_args}"
    --tasks "${task}"
    --batch_size "${BATCH_SIZE}"
    --output_path "${output_dir}"
    --log_samples
    --verbosity "${VERBOSITY}"
  )

  if [[ -n "${LIMIT}" ]]; then
    cmd+=(--limit "${LIMIT}")
  fi

  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] CUDA_VISIBLE_DEVICES=%s ' "${gpu}"
    quote_cmd "${cmd[@]}"
    return 0
  fi

  echo "[start] task=${task} gpu=${gpu} log=${log_file}"
  (
    cd "${LMMS_ROOT}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${cmd[@]}"
  ) >"${log_file}" 2>&1
}

main() {
  if [[ "${BATCH_SIZE}" != "1" ]]; then
    echo "[error] d_qwen3_vl currently supports batch size 1; set BATCH_SIZE=1." >&2
    exit 2
  fi

  local tasks=()
  local gpus=()
  split_csv "${TASKS}" tasks
  infer_gpus gpus

  if [[ "${#tasks[@]}" -eq 0 ]]; then
    echo "[error] TASKS is empty." >&2
    exit 2
  fi

  if [[ "${#gpus[@]}" -lt "${#tasks[@]}" ]]; then
    echo "[error] Need at least one GPU per benchmark: tasks=${#tasks[@]} gpus=${#gpus[@]}." >&2
    echo "        Set GPUS=0,1,... or reduce TASKS." >&2
    exit 2
  fi

  if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "[warn] HF_TOKEN is not set. Some online lmms-eval datasets may require Hugging Face authentication." >&2
  fi

  local run_dir="${OUTPUT_ROOT}/${RUN_NAME}"
  local log_dir="${run_dir}/logs"
  mkdir -p "${log_dir}"

  echo "d_qwen3_vl online lmms-eval"
  echo "  lmms root:       ${LMMS_ROOT}"
  echo "  pretrained:      ${PRETRAINED}"
  echo "  run dir:         ${run_dir}"
  echo "  tasks:           ${TASKS}"
  echo "  gpus:            ${gpus[*]}"
  echo "  diffusion_mode:  ${DIFFUSION_MODE}"
  echo "  max_pixels:      ${MAX_PIXELS}"
  echo "  block_length:    ${BLOCK_LENGTH}"
  echo "  denoising_steps: ${DENOISING_STEPS}"
  echo "  fused_decode:    ${FUSED_DECODE}"
  echo "  gen_length:      ${GEN_LENGTH}"
  if [[ -n "${LIMIT}" ]]; then
    echo "  limit:           ${LIMIT}"
  fi
  echo

  local pids=()
  local pid_tasks=()
  local pid_logs=()

  for i in "${!tasks[@]}"; do
    local task="${tasks[$i]}"
    local gpu="${gpus[$i]}"
    local output_dir="${run_dir}/${task}"
    local log_file="${log_dir}/${task}.log"
    mkdir -p "${output_dir}"

    if [[ "${DRY_RUN}" == "1" ]]; then
      run_task "${task}" "${gpu}" "${output_dir}" "${log_file}"
    else
      run_task "${task}" "${gpu}" "${output_dir}" "${log_file}" &
      pids+=("$!")
      pid_tasks+=("${task}")
      pid_logs+=("${log_file}")
    fi
  done

  if [[ "${DRY_RUN}" == "1" ]]; then
    echo
    echo "[dry-run] no commands were executed."
    return 0
  fi

  local failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[done] task=${pid_tasks[$i]} log=${pid_logs[$i]}"
    else
      echo "[fail] task=${pid_tasks[$i]} log=${pid_logs[$i]}" >&2
      failed=1
    fi
  done

  if [[ "${failed}" -ne 0 ]]; then
    echo "[error] one or more benchmarks failed. Check logs under ${log_dir}." >&2
    exit 1
  fi

  echo "[ok] all benchmarks finished. Results: ${run_dir}"
}

main "$@"
