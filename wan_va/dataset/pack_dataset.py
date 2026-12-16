# Pre-built cached-latent packs: a lerobot-free alternative to MultiLatentLeRobotDataset.
#
# Layout under `root`:
#   MANIFEST.jsonl          one JSON object per row: {row_id, split, files: [rel paths], bucket,
#                           latent_shape, action_shape, seq_len_unpadded, sha256: [per file]}
#   empty_emb.safetensors   key `text_emb`, the empty-caption embedding used for cfg dropout
#   <files>                 safetensors with keys latents [C,F,H,W], text_emb [512,D],
#                           actions [C,F,N,1], actions_mask [C,F,N,1] (bool or uint8)
# A row with several files is a multi-clip row; its clips must share shapes and are returned
# stacked on a leading clip dim, which plays the role of the upstream batch dim.
# CFG text dropout is NOT applied here: the trainer draws it from the keyed generator.
import hashlib
import json
import os

import torch
from safetensors.torch import load_file

PACK_KEYS = ("latents", "text_emb", "actions", "actions_mask")


def read_manifest(root, manifest="MANIFEST.jsonl"):
    path = manifest if os.path.isabs(manifest) else os.path.join(root, manifest)
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def manifest_sha256(root, manifest="MANIFEST.jsonl"):
    path = manifest if os.path.isabs(manifest) else os.path.join(root, manifest)
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_empty_emb(root):
    return load_file(os.path.join(root, "empty_emb.safetensors"))["text_emb"]


class PackDataset(torch.utils.data.Dataset):

    def __init__(self, root, split="train", manifest="MANIFEST.jsonl", verify_sha256=False):
        self.root = root
        self.split = split
        self.rows = [r for r in read_manifest(root, manifest) if r["split"] == split]
        if not self.rows:
            raise ValueError(f"no rows with split={split!r} in {root}/{manifest}")
        self.row_id_to_index = {r["row_id"]: i for i, r in enumerate(self.rows)}
        self.verify_sha256 = verify_sha256

    def __len__(self):
        return len(self.rows)

    def _load_clip(self, rel, expected_sha):
        path = os.path.join(self.root, rel)
        if self.verify_sha256 and expected_sha:
            with open(path, "rb") as f:
                got = hashlib.sha256(f.read()).hexdigest()
            if got != expected_sha:
                raise ValueError(f"sha256 mismatch for {path}: {got} != {expected_sha}")
        t = load_file(path)
        missing = [k for k in PACK_KEYS if k not in t]
        if missing:
            raise KeyError(f"{path} lacks keys {missing}")
        clip = {k: t[k] for k in PACK_KEYS}
        clip["actions_mask"] = clip["actions_mask"].bool()
        return clip

    def __getitem__(self, idx):
        row = self.rows[idx]
        shas = row.get("sha256") or [None] * len(row["files"])
        if isinstance(shas, str):
            shas = [shas]
        if len(shas) != len(row["files"]):
            raise ValueError(
                f"row {row.get('row_id')!r} has {len(row['files'])} files but {len(shas)} sha256 entries"
            )
        clips = [self._load_clip(rel, sha) for rel, sha in zip(row["files"], shas, strict=True)]
        out = {k: torch.stack([c[k] for c in clips]) for k in PACK_KEYS}
        # Index into self.rows (row ids may be strings); one entry per clip.
        out["index"] = torch.full((len(clips),), idx, dtype=torch.int64)
        return out


def pack_collate(items):
    """Concatenates rows along the clip dim (so batch_size=1 keeps the row's clips as the batch)."""
    out = {}
    for k in items[0]:
        out[k] = torch.cat([it[k] for it in items], dim=0)
    return out
