#!/usr/bin/env bash
# Run from Linux/Colab with a CUDA PyTorch installation.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATA_PATH="${DATA_PATH:-/content/CLIPKG4Vid_Mamba/datasets/MSRVTT/msrvtt_data}"
: "${FRAMES_PATH:?Set FRAMES_PATH to the root containing videoXXXX/*.jpg}"
: "${INIT_MODEL:?Set INIT_MODEL to your CLIP4Clip checkpoint, e.g. best_result.bin}"
AUG_JSON_PATH="${AUG_JSON_PATH-${DATA_PATH}/MSRVTT_query_augmentation_haveKG_k_6_captions.json}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

aug_args=()
if [[ -n "${AUG_JSON_PATH}" ]]; then
  aug_args=(
    --aug_json_path "${AUG_JSON_PATH}"
    --fqs_k "${FQS_K:-6}"
    --aggregation_strategy "${AGGREGATION_STRATEGY:-1}"
  )
fi

python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
  main_task_retrieval.py \
  --do_eval \
  --datatype msrvtt \
  --val_csv "${VAL_CSV:-${DATA_PATH}/MSRVTT_JSFUSION_test.csv}" \
  --features_path "${FRAMES_PATH}" \
  --video_data_type frames \
  --init_model "${INIT_MODEL}" \
  --output_dir "${OUTPUT_DIR:-ckpts/eval_msrvtt_igsa}" \
  --num_thread_reader "${NUM_WORKERS:-2}" \
  --batch_size_val "${BATCH_SIZE_VAL:-16}" \
  --max_words "${MAX_WORDS:-32}" \
  --max_frames "${MAX_FRAMES:-12}" \
  --feature_framerate 1 \
  --slice_framepos 2 \
  --loose_type \
  --linear_patch "${LINEAR_PATCH:-2d}" \
  --sim_header "${SIM_HEADER:-meanP}" \
  --pretrained_clip_name "${CLIP_NAME:-ViT-B/32}" \
  "${aug_args[@]}"
