Set up and serve `Qwen/Qwen4-35B-A3B` (**BF16 default**, with opt-in `MODEL_PRECISION=fp8` for `Qwen/Qwen4-35B-A3B-FP8`) using `ashhart/TensorFold` on this **RTX PRO 6000 (96 GB GDDR7, `sm_120`, x86_64)** server on `0.0.0.0:8888`.

### Target Configuration
- **Model**: `Qwen/Qwen4-35B-A3B` (BF16, default) served as `--name Qwen4-35B-BF16` (opt-in `MODEL_PRECISION=fp8` for `Qwen/Qwen4-35B-A3B-FP8` -> `Qwen4-35B-FP8`).
  - On 96 GB GDDR7: ~69–70 GiB BF16 weights (with the 19 GiB Engram/PLE table off VRAM on SSD/host RAM) + 5 GiB reserve leaves ~21 GiB VRAM for FP8 KV cache (~1.5M total tokens across 8 paged streams).
- **Context**: `1048576` (1M tokens)
- **KV Cache**: `--kv-cache fp8` (inline 272-byte/head E4M3 + FP32 scale) with shared paged KV pool (`TF_FLASHNEXT_KV_PAGES=256`, `TF_FLASHNEXT_KV_PAGES_ALL=1`), `TENSORFOLD_MEMORY_RESERVE_GIB=5`.
- **Concurrency**: `PARALLEL=8`.
- **Speculative Decoding**: Built-in **MTP + copies** (`DRAFTS=1`, FP8 draft KV).
- **Vision**: `--vision` enabled (`libturbojpeg`, `libwebp7`, `libwebpdecoder3`).
- **Engram / PLE**: Enabled by default off VRAM (`0 B` in VRAM; Linux `pread` from SSD by default; optionally set `TF_FLASHNEXT_WARM_AHEAD=1` or `TF_FLASHNEXT_TABLE_WARM=1` since host RAM is separate from discrete 96 GB VRAM on RTX PRO 6000).

### Steps to Execute

1. **Download Models & Fix Tokenizer Symlinks**
   - `hf download Qwen/Qwen4-35B-A3B` (BF16 default)
   - (Optional) `hf download Qwen/Qwen4-35B-A3B-FP8`
   - In each Qwen4 snapshot root, symlink:
     - `ln -sf tokenizer-compat/tokenizer.json tokenizer.json`
     - `ln -sf tokenizer-compat/chat_template.jinja chat_template.jinja`

2. **Clone `ashhart/TensorFold` & Apply Qwen4-35B-A3B Patches (`zig/src/families/flashnext/` & `zig/kernels/cuda/`)**
   - **`cuda_config.zig`**:
     - Accept unquantized BF16 checkpoints (when both `quantization` and `quantization_config` are absent, return `geometry(text)` in `mode = .modelopt`), AND accept `quantization_config.quant_method == "fp8"` for opt-in FP8.
   - **`cuda_prompt_wt.zig`**: Update geometry to `layers_n=40`, `linear_n=30`, `attn_n=10`, `dims=2048`, `low=256`, `experts_n=256`, `slots=9`, `moe_w=512`, `q_heads=16`, `proj_n=9856`, `out_k=4096`, `window=1048576`.
   - **`cuda_gdn.zig` & `cuda_heads.zig`**: Update `nv=32`, `Heads.full` (`nk=16, nv=32, q=16, kv=2`), `Heads.half` (`nk=8, nv=16, q=8, kv=1`), and `h.nv == 2 * h.nk`.
   - **`cuda_fp8_experts_load.zig`**: Change `core.quant.fp8.read` scale dtype from `.bf16` to `.f32` (for FP8 routed experts).
   - **`cuda_rank_memory.zig` & `cuda_modelopt_experts.zig`**:
     - Inspect `Qwen/Qwen4-35B-A3B` safetensors dtypes for `.mlp.experts.` (BF16) and `.ple_embedding.ngram_embedding.` (BF16 or FP8).
     - Support `.bf16` (and `.f8_e4m3`) routed experts in `cuda_rank_memory.zig` and `cuda_modelopt_experts.zig` (wire BF16 routed experts to TensorFold's BF16 expert kernel, or add a BF16 expert loader/kernel if `flashnext` only has `.nvfp4` and `.fp8g`). Also handle BF16 n-gram shards in `cuda_ple.zig` / `cuda_ple_fp8.zig` if the BF16 checkpoint stores them in BF16.
   - **CUDA Kernels (fix hardcoded 48-head / 2560-dim / 320-lowrank constants)**:
     - `flashnext_batch.cu`, `flashnext_gdn.cu`, `flashnext_gdn_fused.cuh`, `flashnext_gdn_tpr.cuh`: Change `NV=48` -> `32`, `<16, 48>` -> `<16, 32>`, `<8, 24>` -> `<8, 16>`.
     - `hybrid_sources.zig`: Update the `flashnext_gdn.cu` template match string from `NV = 48` to `NV = 32`.
     - `flashnext_hc.cu`: Change `hc_writeback_norm<..., 10, 4>` -> `<..., 8, 4>` (`D = 8 * 256 = 2048`).
     - `flashnext_hcn.cu`: Change `hcn::upmix_body<3, 5>` -> `<3, 4>` (`low = 4 * 64 = 256`).

3. **Add `--kv-cache fp8` Support to `flashnext`**
   - **`flashnext_attn.cu` & `flashnext_attn_lanes.cuh`**: Include `<cuda_fp8.h>`, add inline 272-byte/head (`256B` E4M3 + `4B` FP32 scale + `12B` pad = `136` bf16-units) quantization in `fn_attn_prep_body<PAGED, KV8>` and register dequant in `attn_chunks<NB, ONE, FUSE, PAGED, KV8>`, exporting `_fp8` kernel variants for prep/media/paged/lanes/chunks/fused.
   - **`cuda_heads.zig`, `cuda_pages.zig`, `cuda_snap.zig`, `cuda_disk.zig`, `cuda_glue.zig`, `cuda_lanes.zig`, `cuda_lanes_load.zig`**: Add `pub var kv8: bool = false` in `cuda_heads.zig` (`kvHeadBytes() = if (kv8) 272 else 512`), expose `kv8: bool = false` in `Options`, dispatch `_fp8` kernels in `Glue.loadWith(driver, o.kv8)`, and set `facts.draft_kv.dtype = if (o.kv8) .fp8 else .bf16`.

4. **Build for x86_64 + RTX PRO 6000 (`sm_120`)**
   - Build a cached `tensorfold:builder` image (`nvidia/cuda:13.0.2-devel-ubuntu24.04` + `zig-x86_64-linux-0.17.0.tar.xz` — **x86_64**, not aarch64!).
   - Compile with persistent `.zig-cache`:
     `/opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast --cache-dir /tensorfold/.zig-cache --prefix /tensorfold/zig-out native`
   - Package `tensorfold:source` from `nvidia/cuda:13.0.2-base-ubuntu24.04` with `libcublas-13-0 libnccl2 libturbojpeg libwebp7 libwebpdecoder3` and env vars:
     - `TENSORFOLD_LIBTURBOJPEG=/lib/x86_64-linux-gnu/libturbojpeg.so.0`
     - `TENSORFOLD_LIBWEBP=/lib/x86_64-linux-gnu/libwebpdecoder.so.3`

5. **Create `scripts/config.sh`, `start.sh`, `stop.sh` & Verify**
   - Configure `0.0.0.0:8888`, `MODEL_PRECISION=bf16` (`bf16 | fp8`, default `bf16` -> `Qwen4-35B-BF16`), `CONTEXT=1048576`, `KV_DTYPE=fp8`, `PARALLEL=8`, `MEMORY_RESERVE_GIB=5`, `KV_PAGES=256`, `KV_PAGES_ALL=1`, `VISION=1`, `DRAFTS=1` (built-in MTP + copies).
   - Launch `./start.sh`, verify `/v1/models` (`Qwen4-35B-BF16`, `1048576`, `vision: true`), test `/v1/chat/completions`, 4K needle recall, vision PNG, and 8-way concurrency.
