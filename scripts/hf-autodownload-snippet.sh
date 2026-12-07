#!/usr/bin/env bash
# Drop-in snippet for scripts/prepare.sh: auto-download a Hugging Face checkpoint into $MODEL_DIR when missing or incomplete.
# Requires: HF_REPO, MODEL_DIR, IMAGE, AUTO_DOWNLOAD (default 1), and CHECK_PY / log / warn / die / free_gb helpers.

if ! info=$(python3 -I -c "$CHECK_PY" "$MODEL_DIR" 2>&1); then
  if [[ "${AUTO_DOWNLOAD:-1}" == 1 && -n "${HF_REPO:-}" ]]; then
    log "Checkpoint missing or incomplete at $MODEL_DIR ($info)"
    log "Downloading $HF_REPO -> $MODEL_DIR..."
    mkdir -p "$MODEL_DIR"
    if command -v hf >/dev/null 2>&1; then
      hf download "$HF_REPO" --local-dir "$MODEL_DIR"
    elif command -v huggingface-cli >/dev/null 2>&1; then
      huggingface-cli download "$HF_REPO" --local-dir "$MODEL_DIR"
    else
      log "Host hf CLI not found; downloading via $IMAGE's huggingface_hub..."
      docker run --rm --network host \
        -u "$(id -u):$(id -g)" \
        -e HF_REPO="$HF_REPO" \
        ${HF_TOKEN:+-e HF_TOKEN} \
        -v "$MODEL_DIR:/dl" \
        --entrypoint python3 "$IMAGE" -c \
        "import os; from huggingface_hub import snapshot_download; snapshot_download(repo_id=os.environ['HF_REPO'], local_dir='/dl')"
    fi
    chmod -R a+rX "$MODEL_DIR" 2>/dev/null || true
    info=$(python3 -I -c "$CHECK_PY" "$MODEL_DIR" 2>&1) || die "checkpoint at $MODEL_DIR still not ready after download: $info"
  else
    die "checkpoint at $MODEL_DIR is not ready: $info (set AUTO_DOWNLOAD=1 or download $HF_REPO manually)"
  fi
fi
