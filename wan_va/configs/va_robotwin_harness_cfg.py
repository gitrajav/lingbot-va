# Harness config shared by the GPU reference and TPU arms: upstream robotwin_train recipe with
# deterministic inputs, cached-latent packs, JSONL metrics and wandb off. Per-run paths and
# step counts are set with `--set key=value` on the train.py command line.
from easydict import EasyDict

from .va_robotwin_train_cfg import va_robotwin_train_cfg

__all__ = ['va_robotwin_harness_cfg', 'va_robotwin_train_cfg']

va_robotwin_harness_cfg = EasyDict(__name__='Config: VA robotwin harness')
va_robotwin_harness_cfg.update(va_robotwin_train_cfg)

va_robotwin_harness_cfg.enable_wandb = False
va_robotwin_harness_cfg.attn_mode = 'flex'

va_robotwin_harness_cfg.data_source = 'pack'
va_robotwin_harness_cfg.pack_root = '/path/to/packs'
va_robotwin_harness_cfg.pack_manifest = 'MANIFEST.jsonl'
va_robotwin_harness_cfg.load_worker = 4

va_robotwin_harness_cfg.seed = 0
va_robotwin_harness_cfg.deterministic_inputs = True
va_robotwin_harness_cfg.chunk_window_schedule = 'det_v1'
va_robotwin_harness_cfg.force_window_size = None
va_robotwin_harness_cfg.sample_order = 'det_v1'   # 'stream' + stream_file for parity runs
va_robotwin_harness_cfg.stream_file = None
va_robotwin_harness_cfg.distinct_buckets = None

va_robotwin_harness_cfg.eval_seed = 0
va_robotwin_harness_cfg.eval_interval = None
va_robotwin_harness_cfg.eval_at_start = False

va_robotwin_harness_cfg.save_training_state = True
va_robotwin_harness_cfg.save_interval = 100
va_robotwin_harness_cfg.stop_after_steps = None
va_robotwin_harness_cfg.num_steps = 300
