#!/usr/bin/env bash
# Configuration defaults for Qwen4-35B-A3B on RTX PRO 6000 (96 GB GDDR7, sm_120)
# Overridable via ./.env or environment variables.

[[ -f ./.env ]] && { set -a; source ./.env; set +a; }

export GPU_ID="${GPU_ID:-1}"
export IMAGE="${IMAGE:-tensorfold:source}"
export CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b}"

# Optional Cyber-Frost variant: 0 (default, Qwen4-35B-A3B) | 1 (Blackfrost-AI/Cyber-Frost-35B-FP8)
export CYBER="${CYBER:-0}"
# Model precision: fp8 (default) | bf16 (opt-in, ignored when CYBER=1)
export MODEL_PRECISION="${MODEL_PRECISION:-fp8}"
if [[ "$CYBER" == "1" ]]; then
  export MODEL_ID="${MODEL_ID:-Blackfrost-AI/Cyber-Frost-35B-FP8}"
  export MODEL_NAME="${MODEL_NAME:-Cyber-Frost-35B-FP8}"
  export DFLASH_MODEL="${DFLASH_MODEL:-Blackfrost-AI/Cyber-Frost-35B-DFlash2}"
else
  case "$MODEL_PRECISION" in
    fp8)
      export MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}"
      export MODEL_NAME="${MODEL_NAME:-Qwen4-35B-FP8}"
      ;;
    bf16)
      export MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B}"
      export MODEL_NAME="${MODEL_NAME:-Qwen4-35B-BF16}"
      ;;
    *)
      printf '[%s] ERROR: Unsupported MODEL_PRECISION=%s (expected: fp8 | bf16)\n' "$(date +%H:%M:%S)" "$MODEL_PRECISION" >&2
      exit 1
      ;;
  esac
fi

export HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
export LOCAL_MODEL_DIR="${LOCAL_MODEL_DIR:-}"
export AUTO_DOWNLOAD="${AUTO_DOWNLOAD:-1}"

export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-8888}"

export CONTEXT="${CONTEXT:-1048576}"
export KV_DTYPE="${KV_DTYPE:-fp8}"
export PARALLEL="${PARALLEL:-16}"
export MEMORY_RESERVE_GIB="${MEMORY_RESERVE_GIB:-2}"
export KV_PAGES="${KV_PAGES:-256}"
export KV_PAGES_ALL="${KV_PAGES_ALL:-0}"
export PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-0}"
export VISION="${VISION:-1}"
export VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-50}"
export MAX_TOKENS="${MAX_TOKENS:-8192}"
export TEMPERATURE="${TEMPERATURE:-0.6}"
export TOP_P="${TOP_P:-0.95}"
export TOP_K="${TOP_K:-20}"
export THINKING="${THINKING:-1}"
export DRAFTS="${DRAFTS:-1}"

# Tuned FlashNext / MTP / CUDA graph / prefill / DFlash2 / Looped parameters (Blackwell sm_120)
export MTP_CONFIDENCE="${MTP_CONFIDENCE:--0.35}"
export MTP_DRAFTS="${MTP_DRAFTS:-6}"
export MTP_DRAFTS_GREEDY="${MTP_DRAFTS_GREEDY:-8}"
export GRAPH_TAIL="${GRAPH_TAIL:-1}"
export DECODE_GRAPH="${DECODE_GRAPH:-1}"
export WINDOW_GRAPH_PARITY="${WINDOW_GRAPH_PARITY:-1}"
export GATHER_EARLY="${GATHER_EARLY:-1}"
export PREFILL_MTP_LEAN="${PREFILL_MTP_LEAN:-1}"
export GDN_CHAIN_TPR="${GDN_CHAIN_TPR:-0}"
export WARM_AHEAD="${WARM_AHEAD:-1}"
export TABLE_WARM="${TABLE_WARM:-0}"
export FUSED_SPLIT="${FUSED_SPLIT:-1}"
export ATTN_LANES="${ATTN_LANES:-1}"
export DENSE_FP8="${DENSE_FP8:-1}"
export HC_FP8="${HC_FP8:-1}"
export HEAD_FP8="${HEAD_FP8:-1}"
export POOLED_FP8="${POOLED_FP8:-1}"
export MOE_DECODE_FP8="${MOE_DECODE_FP8:-1}"
export QMMF_HALF_BN="${QMMF_HALF_BN:-1}"
export CHUNK="${CHUNK:-4352}"
export PREFILL_SHARE="${PREFILL_SHARE:-0.68}"
export PREFILL_BUDGET="${PREFILL_BUDGET:-}"
export EXTRA_EOS="${EXTRA_EOS:-}"

# Opt-in Looped recurrent depth
export LOOP_PASSES="${LOOP_PASSES:-}"
export LOOP_DIR="${LOOP_DIR:-}"
export LOOP_CD_OMEGA="${LOOP_CD_OMEGA:-}"

# DFlash2 speculative drafter (default on)
export DFLASH="${DFLASH:-1}"
export DFLASH_MODEL="${DFLASH_MODEL:-RadixArk/Qwen4-35B-A3B-Dflash2}"
export DFLASH_DIR="${DFLASH_DIR:-}"
export DFLASH_TAP="${DFLASH_TAP:-6}"
export DFLASH_GRAPH="${DFLASH_GRAPH:-1}"
export DFLASH_ABSORB_BATCH="${DFLASH_ABSORB_BATCH:-1}"

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '[%s] WARN: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '[%s] ERROR: %s\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }
