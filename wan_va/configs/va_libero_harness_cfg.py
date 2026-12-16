# LIBERO counterpart of va_robotwin_harness_cfg (same harness knobs on the libero_train recipe).
from easydict import EasyDict

from .va_libero_train_cfg import va_libero_train_cfg
from .va_robotwin_harness_cfg import va_robotwin_harness_cfg, va_robotwin_train_cfg

va_libero_harness_cfg = EasyDict(__name__='Config: VA libero harness')
va_libero_harness_cfg.update(va_libero_train_cfg)
# Copy only the harness knobs, never the robotwin recipe fields.
for _k, _v in va_robotwin_harness_cfg.items():
    if _k not in va_robotwin_train_cfg or _k in ('enable_wandb', 'load_worker', 'save_interval',
                                                  'num_steps'):
        va_libero_harness_cfg[_k] = _v
va_libero_harness_cfg['__name__'] = 'Config: VA libero harness'
