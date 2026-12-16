# LingBot-VA on Cloud TPU v7x (TorchTPU)

This branch (`torchtpu-v7x`, based on `Robbyant/lingbot-va@7c6ffa9`) adds native **PyTorch / TorchTPU** training support for **LingBot-VA** (~5.09B Wan2.2-TI2V-5B shared video-action transformer) on **Cloud TPU v7x (Ironwood)** (`2x2x1` single-host 4 chips / 8 TensorCores and `2x4x4` multi-host 32 chips / 64 TensorCores), with all TPU paths strictly guarded behind `device_type() == "tpu"` or `attn_mode == "tpu_df"` (zero behavioral change to the CUDA path).

## Key Components Added

*   **Diffusion-Forcing Attention (`wan_va/modules/tpu_attention*.py`, `wan_va/modules/tokamax_splash_attention/`):**
    *   `L > 4,096`: **Tokamax Splash Attention** (vendored Apache-2.0 Pallas TPU kernel using a 1D dynamic active-block grid and fused single-pass `dq/dk/dv` backward with a 3-slot `dq_reduction_steps=3` ring buffer, selectable via `LBVA_TPU_SPLASH_BACKEND=tokamax|jax_splash`, default `tokamax`) bridged via `torch.tpu.pallas.jax_op` with on-TPU `jax.vmap` partial-block mask materialization (<1 ms) and fixed per-shape `MaskInfo` caps (1 static compile key across randomized `chunk_size` / `window_size`). Falls back cleanly to standard JAX Splash Attention when `LBVA_TPU_SPLASH_BACKEND=jax_splash`.
    *   `L <= 4,096`: On-device FP32 upcast dense Diffusion-Forcing attention (prevents 7-bit BF16 MXU truncation on pretrained Wan2.2 frame-0 attention-sink tokens).
    *   Cross-attention (`L_kv = 512`) and FP32 I/O: Custom `Precision.HIGHEST` Pallas block-sparse kernel.
    *   Exact `0.0` padded-token output and gradient isolation (`seq_id == -1`).
*   **Real FP32 3D RoPE (`wan_va/modules/tpu_rope.py`):** Host FP64 angles rounded to FP32 `cos`/`sin` with real-valued rotation (no complex tensors on TPU).
*   **Compact Per-Frame AdaLN & Tail Checkpointing (`wan_va/modules/tpu_adaln.py`):** Computes `condition_embedder` per frame (`[1, 2*B*F]`) and broadcasts over `[1, N_f, S, C]` views, plus inner selective checkpointing of `norm2` and 4-way chunked `norm3+FFN` for `L > 110,000`, fitting sequences up to `159,744` tokens resident in `94.74 GiB/TC` HBM.
*   **Adaptive Activation Checkpointing & FSDP2 (`wan_va/distributed/{fsdp.py,tpu_ac.py}`):**
    *   Per-block `torch.compile(backend="tpu", fullgraph=True, dynamic=False)` (`LBVA_TPU_COMPILE=inside_ac`).
    *   `LBVA_TPU_AC_MODE=adaptive`: `no_ac` (`4,096 < L <= 8,448`), **SaveSplash** selective AC saving only attention `(out, lse)` (`16,384 <= L <= 106,496`), full outer AC otherwise (fits `159,744` tokens at ~`94.17 GiB/TC`).
    *   `LBVA_TPU_RESHARD_AFTER_FWD=auto`: FSDP2 ZeRO-2 (`reshard_after_forward=False`) for `L <= 65,536` (rank-synchronized via `int32` `MAX` all-reduce; always resharded under `no_grad()` eval), ZeRO-3 above.
    *   `AdamW(fused=False, foreach=True)` with exact FP32 master weights, FP32 gradient reduction, and FP32 optimizer moments.
*   **Async Checkpointing & Unmodified GPU Reload (`wan_va/distributed/tpu_checkpoint.py`):**
    *   Snapshots sharded FP32 weights, AdamW state, RNG, and rank-0 BF16 `diffusion_pytorch_model.safetensors` (exact 839 upstream keys, wrapper prefixes stripped) to CPU RAM in ~4 s (`blocking_save_s`), flushing asynchronously in the background.
    *   Bit-exact (`0.0` diff) kill-and-resume on TPU and `strict=True` reload into unmodified upstream `WanTransformer3DModel` on NVIDIA GPU.
*   **Multi-Host TPU Launcher (`tpu_scripts/train_tpu.py`):** Sets `TORCH_TPU_TOPOLOGY` (`2,2,1,2` for 4 chips / 8 TCs; `2,4,4,2` for 32 chips / 64 TCs) before child workers import `torch_tpu`, using `/dev/shm` `FileStore` (single-host) or POSIX IPv6 `TCPStore(use_libuv=False)` (multi-host).

## Verified Environment

*   **TPU v7x:** Python 3.13, `torch==2.11.0+cpu`, `torch_tpu==0.3.0`, `libtpu==0.0.50`, `jax==0.11.2` (`--no-deps`), `diffusers==0.36.0`, `transformers==4.55.2`, `safetensors`.
*   **Usage (Single-Host `2x2x1` or Multi-Host `2x4x4`):**
    ```bash
    # Single-host 2x2x1 (4 chips / 8 TensorCores)
    python tpu_scripts/train_tpu.py --nproc 8 -- \
      --config-name robotwin_harness \
      --set attn_mode=tpu_df \
      --set wan22_pretrained_model_name_or_path=/path/to/lingbot-va-base \
      --set pack_root=/path/to/packs \
      --set num_steps=300

    # Multi-host 2x4x4 (32 chips / 64 TensorCores, 8 hosts x 8 TCs)
    LBVA_TOPOLOGY=2x4x4 LBVA_NNODES=8 \
    TPU_WORKER_HOSTNAMES="host-0,host-1,...,host-7" NODE_RANK=$HOST_IDX \
    python tpu_scripts/train_tpu.py --nproc 8 -- \
      --config-name robotwin_harness \
      --set attn_mode=tpu_df \
      --set wan22_pretrained_model_name_or_path=/path/to/lingbot-va-base \
      --set pack_root=/path/to/packs \
      --set num_steps=300
    ```
*   **Unit Tests:**
    ```bash
    python tests/test_tpu_attention_mask.py
    python tests/test_tokamax_mask.py
    python tests/rope_real_check.py
    python tests/test_tpu_hardening.py
    ```
