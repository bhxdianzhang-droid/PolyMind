#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

STAGE="${1:-all}"
GPU_TRAIN="${GPU_TRAIN:-0}"
GPU_EVAL="${GPU_EVAL:-1}"
TRAIN_PY="${TRAIN_PY:-python3}"
EVAL_PY="${EVAL_PY:-python3}"
MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
DATA_DIRS="${DATA_DIRS:-data}"
LIMIT="${LIMIT:-80}"

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_NO_USAGE_STATS=1
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID

mkdir -p logs runs results figures cache

run_prepare() {
  "$EVAL_PY" scripts/load_datasets.py --out data --split all --train-limit 240 --test-limit 164
}

run_deepseek() {
  "$EVAL_PY" -m polymind.eval \
    --backend deepseek-flash --model deepseek-flash --model-id DeepSeek-V4.1-Flash \
    --data-dirs $DATA_DIRS \
    --datasets humaneval mbpp gsm8k math hotpotqa 2wiki \
    --methods vanilla cot sc self_refine reflexion retroformer dot parammem \
              parallel_union parallel_summary parallel_vote polymind_prompt polymind \
              wo_scope_matrix wo_polybrief wo_verify \
    --limit "${DS_LIMIT:-60}" --batch 20 --api-workers 24 \
    --out runs/deepseek_main
}

run_synth() {
  CUDA_VISIBLE_DEVICES="$GPU_EVAL" "$EVAL_PY" -m polymind.synth \
    --data-dirs $DATA_DIRS \
    --datasets mbpp gsm8k math hotpotqa 2wiki \
    --limit-per-dataset 240 --max-verified 650 --batch 24 --workers 24 \
    --student-model "$MODEL" \
    --out runs/sft_data
}

run_sft() {
  CUDA_VISIBLE_DEVICES="$GPU_TRAIN" "$TRAIN_PY" -m polymind.trainer sft \
    --model "$MODEL" --sft-data runs/sft_data/sft_roles.jsonl --sft-variant standard \
    --init-memory runs/sft_data/width_memory_init.json \
    --epochs 2 --sft-lr 1.5e-4 --out runs/llama_sft_std

  CUDA_VISIBLE_DEVICES="$GPU_TRAIN" "$TRAIN_PY" -m polymind.trainer sft \
    --model "$MODEL" --sft-data runs/sft_data/sft_roles.jsonl --sft-variant evidence \
    --init-memory runs/sft_data/width_memory_init.json \
    --epochs 2 --sft-lr 1.5e-4 --out runs/llama_sft_full

  CUDA_VISIBLE_DEVICES="$GPU_TRAIN" "$TRAIN_PY" -m polymind.trainer sft \
    --model "$MODEL" --sft-data runs/sft_data/sft_depth.jsonl --depth-rl \
    --epochs 2 --sft-lr 1.5e-4 --out runs/llama_depth_sft
}

run_rl() {
  CUDA_VISIBLE_DEVICES="$GPU_EVAL" "$EVAL_PY" -m polymind.rollout_worker \
    --model "$MODEL" --host 127.0.0.1 --port 18451 --max-length 4096 --gpu-mem 0.80 \
    > logs/rollout_worker.log 2>&1 &
  WPID=$!
  trap 'kill "$WPID" 2>/dev/null || true' EXIT
  for _ in $(seq 1 120); do
    if curl -sf http://127.0.0.1:18451/health >/dev/null 2>&1; then break; fi
    sleep 2
  done

  CUDA_VISIBLE_DEVICES="$GPU_TRAIN" "$TRAIN_PY" -m polymind.trainer rl \
    --model "$MODEL" --resume runs/llama_sft_std/sft_final \
    --data-dirs $DATA_DIRS --datasets mbpp gsm8k math hotpotqa 2wiki --limit-per-dataset 240 \
    --rl-algo grpo --method polymind_t3 --rollout-url http://127.0.0.1:18451 \
    --steps 90 --epochs 2 --group 8 --batch 4 --lr 3e-5 --save-every 15 \
    --out runs/llama_rl_polymind_t3

  CUDA_VISIBLE_DEVICES="$GPU_TRAIN" "$TRAIN_PY" -m polymind.trainer rl \
    --model "$MODEL" --resume runs/llama_sft_full/sft_final \
    --data-dirs $DATA_DIRS --datasets mbpp gsm8k math hotpotqa 2wiki --limit-per-dataset 240 \
    --rl-algo poly_grpo --method polymind --rollout-url http://127.0.0.1:18451 \
    --steps 45 --epochs 2 --group 8 --batch 4 --lr 3e-5 --save-every 15 \
    --out runs/llama_rl_polymind

  CUDA_VISIBLE_DEVICES="$GPU_TRAIN" "$TRAIN_PY" -m polymind.trainer rl \
    --model "$MODEL" --resume runs/llama_depth_sft/sft_final --depth-rl \
    --data-dirs $DATA_DIRS --datasets mbpp gsm8k math hotpotqa 2wiki --limit-per-dataset 240 \
    --rl-algo grpo --method depth_rl --rollout-url http://127.0.0.1:18451 \
    --steps 45 --epochs 2 --group 8 --batch 4 --lr 3e-5 --save-every 15 \
    --out runs/llama_rl_depth

  CUDA_VISIBLE_DEVICES="$GPU_TRAIN" "$TRAIN_PY" -m polymind.trainer rl \
    --model "$MODEL" --resume runs/llama_sft_std/sft_final --no-role-balance \
    --data-dirs $DATA_DIRS --datasets mbpp gsm8k math hotpotqa 2wiki --limit-per-dataset 240 \
    --rl-algo grpo --method polymind_t3 --rollout-url http://127.0.0.1:18451 \
    --steps 30 --epochs 1 --group 8 --batch 4 --lr 3e-5 --save-every 15 \
    --out runs/llama_rl_norb

  kill "$WPID" 2>/dev/null || true
  trap - EXIT
}

run_eval() {
  PM_T3_CKPT=$("$TRAIN_PY" -c "import json; print(json.load(open('runs/llama_rl_polymind_t3/latest.json'))['path'])")
  PM_CKPT=$("$TRAIN_PY" -c "import json; print(json.load(open('runs/llama_rl_polymind/latest.json'))['path'])")
  DEPTH_CKPT=$("$TRAIN_PY" -c "import json; print(json.load(open('runs/llama_rl_depth/latest.json'))['path'])")
  NORB_CKPT=$("$TRAIN_PY" -c "import json; print(json.load(open('runs/llama_rl_norb/latest.json'))['path'])")

  CUDA_VISIBLE_DEVICES="$GPU_TRAIN" "$EVAL_PY" -m polymind.eval \
    --backend vllm --model "$MODEL" --model-id Llama-3.1-8B-Instruct \
    --data-dirs $DATA_DIRS --datasets humaneval mbpp gsm8k math hotpotqa 2wiki \
    --parammem-traj runs/sft_data/verified_trajectories.jsonl \
    --methods vanilla cot sc self_refine reflexion retroformer dot parammem \
              parallel_union parallel_summary parallel_vote polymind_prompt \
    --limit "$LIMIT" --batch 48 --gpu-mem 0.80 --enforce-eager \
    --out runs/llama_eval_baselines > logs/eval_baselines.log 2>&1 &
  P1=$!

  (
    CUDA_VISIBLE_DEVICES="$GPU_EVAL" "$EVAL_PY" -m polymind.eval \
      --backend vllm --model "$MODEL" --model-id Llama-3.1-8B-Instruct \
      --adapters runs/llama_sft_std/sft_final --data-dirs $DATA_DIRS \
      --methods polymind_sft --limit "$LIMIT" --batch 48 --gpu-mem 0.80 --enforce-eager --out runs/llama_eval_sft
    CUDA_VISIBLE_DEVICES="$GPU_EVAL" "$EVAL_PY" -m polymind.eval \
      --backend vllm --model "$MODEL" --model-id Llama-3.1-8B-Instruct \
      --adapters "$PM_T3_CKPT" --data-dirs $DATA_DIRS \
      --methods polymind_t3 wo_scope_matrix wo_isolation wo_polybrief wo_verify wo_width_memory fixed_kl \
      --limit "$LIMIT" --batch 48 --gpu-mem 0.80 --enforce-eager --out runs/llama_eval_polymind_t3
    CUDA_VISIBLE_DEVICES="$GPU_EVAL" "$EVAL_PY" -m polymind.eval \
      --backend vllm --model "$MODEL" --model-id Llama-3.1-8B-Instruct \
      --adapters "$PM_CKPT" --data-dirs $DATA_DIRS \
      --methods polymind --cycles-override 4 --width 4 --max-width 8 \
      --limit "$LIMIT" --batch 48 --gpu-mem 0.80 --enforce-eager --out runs/llama_eval_polymind
    CUDA_VISIBLE_DEVICES="$GPU_EVAL" "$EVAL_PY" -m polymind.eval \
      --backend vllm --model "$MODEL" --model-id Llama-3.1-8B-Instruct \
      --adapters "$DEPTH_CKPT" --data-dirs $DATA_DIRS \
      --methods depth_rl --limit "$LIMIT" --batch 48 --gpu-mem 0.80 --enforce-eager --out runs/llama_eval_depth
    CUDA_VISIBLE_DEVICES="$GPU_EVAL" "$EVAL_PY" -m polymind.eval \
      --backend vllm --model "$MODEL" --model-id Llama-3.1-8B-Instruct \
      --adapters "$NORB_CKPT" --data-dirs $DATA_DIRS \
      --methods wo_role_balance --limit "$LIMIT" --batch 48 --gpu-mem 0.80 --enforce-eager --out runs/llama_eval_norb
  ) > logs/eval_trained.log 2>&1 &
  P2=$!

  wait "$P1" "$P2"
}

run_sweeps() {
  PM_T3_CKPT=$("$TRAIN_PY" -c "import json; print(json.load(open('runs/llama_rl_polymind_t3/latest.json'))['path'])")
  CUDA_VISIBLE_DEVICES="$GPU_EVAL" "$EVAL_PY" scripts/run_sweeps.py \
    --backend vllm --model "$MODEL" --adapters "$PM_T3_CKPT" \
    --data-dirs $DATA_DIRS --limit 30 --out results/evals/llama31_8b/sweeps.json
}

case "$STAGE" in
  prepare)  run_prepare ;;
  deepseek) run_deepseek ;;
  synth)    run_synth ;;
  sft)      run_sft ;;
  rl)       run_rl ;;
  eval)     run_eval ;;
  sweeps)   run_sweeps ;;
  all)      run_prepare; run_deepseek; run_synth; run_sft; run_rl; run_eval; run_sweeps ;;
  *)        echo "Unknown stage: $STAGE"; exit 2 ;;
esac
