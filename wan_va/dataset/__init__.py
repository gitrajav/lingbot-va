# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from .pack_dataset import PackDataset, pack_collate

__all__ = [
    'MultiLatentLeRobotDataset', 'PackDataset', 'pack_collate'
]


def __getattr__(name):
    # Imported lazily so pack-based training does not require lerobot.
    if name == 'MultiLatentLeRobotDataset':
        from .lerobot_latent_dataset import MultiLatentLeRobotDataset
        return MultiLatentLeRobotDataset
    raise AttributeError(name)
