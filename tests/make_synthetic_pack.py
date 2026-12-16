"""Write a synthetic pack with real LingBot-VA tensor shapes (random values) for timing runs.

Step time depends only on shapes, so P0 throughput can be measured before real packs exist.
Never use these packs for loss parity.

  python tests/make_synthetic_pack.py --out DIR --frames 24 --clips 1 --rows 16 --eval-rows 8
RoboTwin geometry: latents [48,F,24,20], actions [30,F,16,1]; self-attn tokens = 272*F*clips.
"""
import argparse
import hashlib
import json
import os

import torch
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--clips", type=int, default=1)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--eval-rows", type=int, default=8)
    ap.add_argument("--height", type=int, default=24)
    ap.add_argument("--width", type=int, default=20)
    ap.add_argument("--action-per-frame", type=int, default=16)
    ap.add_argument("--text-dim", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    g = torch.Generator().manual_seed(a.seed)
    os.makedirs(os.path.join(a.out, "rows"), exist_ok=True)
    save_file({"text_emb": torch.randn(512, a.text_dim, generator=g).bfloat16()},
              os.path.join(a.out, "empty_emb.safetensors"))
    F = a.frames
    tokens = 2 * F * ((a.height // 2) * (a.width // 2) + a.action_per_frame) * a.clips
    with open(os.path.join(a.out, "MANIFEST.jsonl"), "w") as man:
        for i in range(a.rows + a.eval_rows):
            files, shas = [], []
            for c in range(a.clips):
                clip = {
                    "latents": torch.randn(48, F, a.height, a.width, generator=g).bfloat16(),
                    "text_emb": torch.randn(512, a.text_dim, generator=g).bfloat16(),
                    "actions": torch.rand(30, F, a.action_per_frame, 1, generator=g) * 2 - 1,
                    "actions_mask": torch.ones(30, F, a.action_per_frame, 1, dtype=torch.bool),
                }
                rel = f"rows/syn{i:04d}_{c}.safetensors"
                path = os.path.join(a.out, rel)
                save_file(clip, path)
                with open(path, "rb") as f:
                    shas.append(hashlib.sha256(f.read()).hexdigest())
                files.append(rel)
            man.write(json.dumps({
                "row_id": f"syn{i:04d}", "split": "train" if i < a.rows else "eval", "files": files,
                "bucket": f"synthetic_F{F}_B{a.clips}", "latent_shape": [48, F, a.height, a.width],
                "action_shape": [30, F, a.action_per_frame, 1], "seq_len_unpadded": tokens,
                "sha256": shas, "synthetic": True}) + "\n")
    print(f"wrote {a.rows}+{a.eval_rows} rows, {tokens} tokens/row to {a.out}")


if __name__ == "__main__":
    main()
