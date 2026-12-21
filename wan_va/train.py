# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import argparse
import ast
import copy
import math
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
    StateDictOptions,
)
from safetensors.torch import save_file, load_file
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from configs import VA_CONFIGS
from distributed.fsdp import shard_model, apply_ac
from distributed.device import get_device, synchronize, empty_cache
from distributed.util import (
    _configure_model, 
    init_distributed, 
    dist_mean, 
    dist_max
)
from einops import rearrange
from modules.utils import (
    load_transformer,
)
from utils import (
    init_logger, 
    logger, 
    get_mesh_id, 
    sample_timestep_id,
    data_seq_to_patch,
    warmup_constant_lambda,
    FlowMatchScheduler
)

from dataset import PackDataset, pack_collate
from dataset.pack_dataset import load_empty_emb
from utils.det import (
    StepSampler,
    StreamSampler,
    det_v1_eval_schedule,
    det_v1_schedule,
    eval_sample_generator,
    key_to_seed,
    sample_timestep_id_keyed,
    train_sample_generator,
)
from utils import metrics as lbva_metrics
from distributed.device import (
    device_type,
    max_memory_allocated_gib,
    reset_peak_memory_stats,
)
import time
import statistics
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import set_model_state_dict
import gc


class Trainer:
    def __init__(self, config, eval_only=False):
        self.eval_only = bool(eval_only)
        if config.enable_wandb and config.rank == 0 and not self.eval_only:
            import wandb
            wandb.login(host=os.environ['WANDB_BASE_URL'], key=os.environ['WANDB_API_KEY'])
            self.wandb = wandb
            self.wandb.init(
                entity=os.environ["WANDB_TEAM_NAME"],
                project=os.getenv("WANDB_PROJECT", "va_robotwin"),
                # dir=log_dir,
                config=config,
                mode="online",
                name='test_lln'
                # name=os.path.basename(os.path.normpath(job_config.job.dump_folder))
            )
            logger.info("WandB logging enabled")
        self.step = 0
        self.config = config
        self.device = get_device(config.local_rank)
        self.dtype = config.param_dtype
        self.patch_size = config.patch_size
        self.attn_mode = getattr(config, 'attn_mode', 'flex')
        # Load models
        logger.info("Loading models...")

        # Load and shard transformer with FSDP
        logger.info("Loading transformer...")

        if hasattr(config, 'resume_from') and config.resume_from:
            transformer_path = os.path.join(config.resume_from, 'transformer')
            if config.rank == 0:
                logger.info(f"Resuming from checkpoint: {transformer_path}")
        else:
            transformer_path = os.path.join(config.wan22_pretrained_model_name_or_path, 'transformer')

        self.transformer = load_transformer(
            transformer_path,
            torch_dtype=torch.float32,
            torch_device='cpu',
            attn_mode=self.attn_mode
        )

        logger.info("Setting up activation checkpointing ...")
        apply_ac(self.transformer)

        logger.info("Setting up FSDP...")
        shard_fn = shard_model
        self.transformer = _configure_model(
            model=self.transformer,
            shard_fn=shard_fn,
            param_dtype=self.dtype,
            device=self.device,
            eval_mode=self.eval_only,
        )
        if not self.eval_only:
            self.transformer.train()
            self.transformer.requires_grad_(True)

        # Optimizer
        if self.eval_only:
            self.optimizer = None
            self.lr_scheduler = None
        elif self.device.type == "tpu":
            self.optimizer = torch.optim.AdamW(
                [p for p in self.transformer.parameters() if p.requires_grad],
                lr=config.learning_rate,
                betas=(config.beta1, config.beta2),
                eps=1e-8,
                weight_decay=config.weight_decay,
                fused=False,  # torch fused AdamW has no TPU kernel; same math with foreach=True
                foreach=True,
            )
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lr_lambda=lambda step: warmup_constant_lambda(step, warmup_steps=config.warmup_steps),
            )
        else:
            self.optimizer = torch.optim.AdamW(
                [p for p in self.transformer.parameters() if p.requires_grad],
                lr=config.learning_rate,
                betas=(config.beta1, config.beta2),
                eps=1e-8,
                weight_decay=config.weight_decay,
                fused=True,
                foreach=False,
            )
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lr_lambda=lambda step: warmup_constant_lambda(step, warmup_steps=config.warmup_steps),
            )

        # Setup dataloaders
        logger.info("Setting up datasets...")
        # Determinism knobs; defaults reproduce upstream behaviour.
        self.seed = getattr(config, 'seed', 42)
        self.deterministic_inputs = getattr(config, 'deterministic_inputs', False)
        self.chunk_window_schedule = getattr(config, 'chunk_window_schedule', 'upstream_random')
        self.force_window_size = getattr(config, 'force_window_size', None)
        self.sample_order = getattr(config, 'sample_order', 'upstream')
        self.gradient_accumulation_steps = getattr(config, 'gradient_accumulation_steps', 1)
        if self.chunk_window_schedule == 'upstream_random' and self.force_window_size is not None:
            raise ValueError('upstream_random requires force_window_size=None')
        if self.deterministic_inputs:
            torch.manual_seed(self.seed)
            if self.chunk_window_schedule == 'upstream_random':
                # Upstream draws from the CPU RNG on every microbatch. Avoid
                # identical streams across ranks without changing device seeds
                # or the keyed noise generator. Resume restores CPU RNG below.
                torch.default_generator.manual_seed(
                    key_to_seed('lbva-upstream', self.seed, config.rank))
        self.data_source = getattr(config, 'data_source', 'lerobot')
        collate_fn = None
        self.train_dataset = None
        self.train_sampler = None
        self.train_loader = None
        self.train_loader_iter = None
        if self.data_source == 'pack':
            self.empty_emb = load_empty_emb(config.pack_root)
            collate_fn = pack_collate
            if not self.eval_only:
                train_dataset = PackDataset(config.pack_root, split='train',
                                            manifest=getattr(config, 'pack_manifest', 'MANIFEST.jsonl'))
        elif self.data_source == 'lerobot':
            if not self.eval_only:
                from dataset import MultiLatentLeRobotDataset
                train_dataset = MultiLatentLeRobotDataset(config=config)
        else:
            raise ValueError(f"unknown data_source {self.data_source!r}")
        self.collate_fn = collate_fn
        if not self.eval_only:
            self.train_dataset = train_dataset

        self.train_scheduler_latent = FlowMatchScheduler(shift=self.config.snr_shift, sigma_min=0.0, extra_one_step=True)
        self.train_scheduler_latent.set_timesteps(1000, training=True)
        self.train_scheduler_action = FlowMatchScheduler(shift=self.config.action_snr_shift, sigma_min=0.0, extra_one_step=True)
        self.train_scheduler_action.set_timesteps(1000, training=True)

        self.save_dir = Path(config.save_root) / "checkpoints"
        if not self.eval_only:
            self.save_dir.mkdir(parents=True, exist_ok=True)

        self.start_step = 0
        self.resumed_checkpoint_sha256 = None
        if getattr(config, 'resume_from', None):
            if self.eval_only:
                meta_path = Path(config.resume_from) / "meta.json"
                if meta_path.exists():
                    with open(meta_path) as f:
                        self.step = int(json.load(f).get("step", 0))
            else:
                self._load_training_state(config.resume_from)
        if not self.eval_only and self.train_loader is None:
            self._build_loader(start_step=0)
        self._init_metrics()

    def _build_loader(self, start_step):
        """(Re)builds the train loader so the first batch it yields belongs to `start_step`."""
        config = self.config
        train_dataset = self.train_dataset
        per_step = config.world_size * config.batch_size * self.gradient_accumulation_steps
        if self.sample_order == 'stream':
            train_sampler = StreamSampler(
                config.stream_file, train_dataset.row_id_to_index, self.seed, config.rank,
                config.world_size, batch_size=config.batch_size,
                grad_accum=self.gradient_accumulation_steps, start_step=start_step)
            stop_after = getattr(config, 'stop_after_steps', None)
            end_step = config.num_steps if stop_after is None else min(config.num_steps, start_step + int(stop_after))
            missing = [s for s in range(start_step, end_step) if s not in train_sampler.steps]
            if missing:
                raise ValueError(
                    f"stream {config.stream_file!r} missing steps {missing[:5]} "
                    f"(required [{start_step}, {end_step}))"
                )
        elif self.sample_order == 'det_v1':
            # Resumable keyed order; the cursor is the global sample position.
            train_sampler = StepSampler(
                len(train_dataset), self.seed, config.rank, config.world_size,
                batch_size=config.batch_size, start=start_step * per_step)
        elif self.sample_order == 'upstream':
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=config.world_size,
                rank=config.rank,
                shuffle=True,
                seed=42
            ) if config.world_size > 1 else None
        else:
            raise ValueError(f"unknown sample_order {self.sample_order!r}")
        self.train_sampler = train_sampler
        num_workers = int(config.load_worker)
        dl_kwargs = {}
        if self.device.type == "tpu":
            env_workers = os.environ.get("LBVA_TPU_DATALOADER_WORKERS")
            if env_workers is not None:
                num_workers = int(env_workers)
            # Never fork() after libtpu initialization; use spawn when multi-worker loading is enabled.
            if num_workers > 0:
                dl_kwargs["multiprocessing_context"] = "spawn"
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=(train_sampler is None),
            num_workers=num_workers,
            sampler=train_sampler,
            collate_fn=self.collate_fn,
            **dl_kwargs,
        )
        self.train_loader_iter = None
    
    def _get_next_batch(self):
        """Get next batch from iterator, reset if epoch is finished."""
        if self.train_loader_iter is None:
            self.train_loader_iter = iter(self.train_loader)
        
        try:
            batch = next(self.train_loader_iter)
        except StopIteration:
            if self.sample_order == 'stream':
                raise RuntimeError(
                    f"stream {self.config.stream_file!r} exhausted at step {self.step}"
                ) from None
            # Reset sampler and iterator when epoch finishes
            if hasattr(self.train_loader.sampler, 'set_epoch'):
                self.train_loader.sampler.set_epoch(self.train_loader.sampler.epoch + 1)
            self.train_loader_iter = iter(self.train_loader)
            batch = next(self.train_loader_iter)
        
        return batch

    def _randn_like(self, x, g):
        # Keyed mode draws fp32 normals on CPU (portable across devices) then casts.
        if g is None:
            return torch.zeros_like(x).normal_()
        return torch.randn(x.shape, generator=g, dtype=torch.float32).to(device=x.device, dtype=x.dtype)

    def _timestep_id(self, g, **kwargs):
        if g is None:
            return sample_timestep_id(**kwargs)
        return sample_timestep_id_keyed(generator=g, **kwargs)

    @torch.no_grad()
    def _add_noise(self, latent, train_scheduler, action_mask=False, action_mode=False, noisy_cond_prob=0., generator=None):
        B, C, F, H, W = latent.shape

        timestep_ids = self._timestep_id(generator, batch_size=F, num_train_timesteps=train_scheduler.num_train_timesteps)
        noise = self._randn_like(latent, generator)
        timesteps = train_scheduler.timesteps[timestep_ids].to(device=self.device)
        noisy_latents =train_scheduler.add_noise(latent, noise, timesteps, t_dim=2)
        targets =train_scheduler.training_target(latent, noise, timesteps)

        patch_f, patch_h, patch_w = self.patch_size
        if action_mode:
            patch_f = patch_h = patch_w = 1
        
        latent_grid_id = get_mesh_id(
            latent.shape[-3] // patch_f,  # F
            latent.shape[-2] // patch_h,  # H
            latent.shape[-1] // patch_w,  # W
            t=1 if action_mode else 0,  # 1 for action mode (0 for latent), not used
            f_w=1,
            f_shift=0,
            action=action_mode
        )
        # On TPU, real-valued RoPE computes cos/sin on host CPU; keep grid_id on CPU to avoid
        # an H2D upload immediately followed by a synchronous D2H copy.
        if self.device.type != "tpu":
            latent_grid_id = latent_grid_id.to(self.device)  # shape: [4, seq_len]
        latent_grid_id = latent_grid_id[None].repeat(B, 1, 1)

        if torch.rand(1, generator=generator).item() < noisy_cond_prob:
            cond_timestep_ids = self._timestep_id(
                    generator,
                    batch_size=F,
                    min_timestep_bd=0.5, 
                    max_timestep_bd=1.0, 
                    num_train_timesteps=train_scheduler.num_train_timesteps,
                )
            noise = self._randn_like(latent, generator)
            cond_timesteps = train_scheduler.timesteps[cond_timestep_ids].to(device=self.device)
            latent = train_scheduler.add_noise(latent, noise, cond_timesteps, t_dim=2)
        else:
            cond_timesteps = torch.zeros_like(timesteps)

        if action_mask is not None:
            noisy_latents *= action_mask.float()
            targets *= action_mask.float()
            latent *= action_mask.float()

        return dict(
            timesteps=timesteps[None].repeat(B, 1),
            noisy_latents=noisy_latents,
            targets=targets,
            latent=latent,
            cond_timesteps=cond_timesteps[None].repeat(B, 1),
            grid_id=latent_grid_id,
        )

    @torch.no_grad()
    def _prepare_input_dict(self, batch_dict, generator=None, chunk_window=None, cfg_dropout=True):
        """Prepare input dict following infer code pattern from wan_va_server.py.

        generator: keyed CPU generator for this micro batch (None = upstream global RNG).
        chunk_window: (chunk_size, window_size) from the configured schedule (None = upstream draw).
        Draw order with a generator: cfg coin, latent timestep ids, latent noise, latent cond coin
        [, cond timestep ids, cond noise], action timestep ids, action noise, action cond coin.
        """
        if self.data_source == 'pack':
            # Packs store the caption embedding; apply the dataset's cfg dropout here.
            drop = torch.rand(batch_dict['text_emb'].shape[0], generator=generator) < self.config.cfg_prob
            if not cfg_dropout:
                drop = torch.zeros_like(drop)
            batch_dict['text_emb'] = torch.where(
                drop.to(self.device)[:, None, None],
                self.empty_emb.to(device=self.device, dtype=batch_dict['text_emb'].dtype)[None],
                batch_dict['text_emb'])
        # Generate grid_id following infer code (no batch dimension yet)
        # For action mode: get_mesh_id(shape[-3], shape[-2], shape[-1], t=1, f_w=1, f_shift, action=True)
        latent_dict = self._add_noise(
            latent=batch_dict['latents'], 
            train_scheduler=self.train_scheduler_latent, 
            action_mask=None, 
            action_mode=False,
            noisy_cond_prob=0.5,
            generator=generator)
        
        action_dict = self._add_noise(
            latent=batch_dict['actions'], 
            train_scheduler=self.train_scheduler_action, 
            action_mask=batch_dict['actions_mask'], 
            action_mode=True,
            noisy_cond_prob=0.0,
            generator=generator)

        latent_dict['text_emb'] = batch_dict['text_emb']
        action_dict['text_emb'] = batch_dict['text_emb']
        action_dict['actions_mask'] = batch_dict['actions_mask']

        if chunk_window is None:
            chunk_window = (torch.randint(1, 5, (1,)).item(), torch.randint(4, 65, (1,)).item())
        input_dict = {
            'latent_dict': latent_dict,
            'action_dict': action_dict,
            'chunk_size': chunk_window[0],
            'window_size': chunk_window[1],
        }
        return input_dict

    def convert_input_format(self, input_dict):
        """Convert input dict to match transformer input format if needed."""
        for key, value in input_dict.items():
            # Keep dataset row index on CPU on TPU so _sample_info does not force a D2H sync.
            if key == 'index' and self.device.type == 'tpu':
                continue
            input_dict[key] = value.to(self.device)#.to(self.dtype)
        return input_dict

    def compute_loss(self,
        input_dict,
        pred,
        grad_accum_scale=True,
    ):
        latent_pred, action_pred = pred
        action_pred = rearrange(action_pred, 'b (f n) c -> b c f n 1', f=input_dict['action_dict']['targets'].shape[-3])
        latent_pred = data_seq_to_patch(
                        self.patch_size, latent_pred,
                        input_dict['latent_dict']['targets'].shape[-3], input_dict['latent_dict']['targets'].shape[-2],
                        input_dict['latent_dict']['targets'].shape[-1], batch_size=latent_pred.shape[0])
        Bn, Fn = input_dict['latent_dict']['timesteps'].shape
        latent_loss_weight = self.train_scheduler_latent.training_weight(input_dict['latent_dict']['timesteps'].flatten()).reshape(Bn, Fn)
        action_loss_weight = self.train_scheduler_action.training_weight(input_dict['action_dict']['timesteps'].flatten()).reshape(Bn, Fn)

        # Frame-wise video loss calculation
        latent_loss = F.mse_loss(latent_pred.float(), input_dict['latent_dict']['targets'].float().detach(), reduction='none')
        latent_loss = latent_loss * latent_loss_weight[:, None, :, None, None]
        # Permute to (B, F, H, W, C) and flatten to (B*F, H*W*C)
        latent_loss = latent_loss.permute(0, 2, 3, 4, 1)  # (B, C, F, H, W) -> (B, F, H, W, C)
        latent_loss = latent_loss.flatten(0, 1).flatten(1)  # (B, F, H, W, C) -> (B*F, H*W*C)
        # Sum per frame and compute mask per frame
        latent_loss_per_frame = latent_loss.sum(dim=1)  # (B*F,)
        latent_mask_per_frame = torch.ones_like(latent_loss).sum(dim=1)  # (B*F,)
        latent_loss = (latent_loss_per_frame / (latent_mask_per_frame + 1e-6)).mean()

        # Frame-wise action loss calculation
        action_loss = F.mse_loss(action_pred.float(), input_dict['action_dict']['targets'].float().detach(), reduction='none')
        action_loss = action_loss * action_loss_weight[:, None, :, None, None]
        action_loss = action_loss * input_dict['action_dict']['actions_mask'].float()
        # Permute to (B, F, H, W, C) and flatten to (B*F, H*W*C)
        action_loss = action_loss.permute(0, 2, 3, 4, 1)  # (B, C, F, H, W) -> (B, F, H, W, C)
        action_mask = input_dict['action_dict']['actions_mask'].float().permute(0, 2, 3, 4, 1)  # (B, C, F, H, W) -> (B, F, H, W, C)
        action_loss = action_loss.flatten(0, 1).flatten(1)  # (B, F, H, W, C) -> (B*F, H*W*C)
        action_mask = action_mask.flatten(0, 1).flatten(1)  # (B, F, H, W, C) -> (B*F, H*W*C)
        # Sum per frame and normalize by mask per frame
        action_loss_per_frame = action_loss.sum(dim=1)  # (B*F,)
        action_mask_per_frame = action_mask.sum(dim=1)  # (B*F,)
        action_loss = (action_loss_per_frame / (action_mask_per_frame + 1e-6)).mean()

        if not grad_accum_scale:
            return latent_loss, action_loss
        return latent_loss / self.gradient_accumulation_steps, action_loss / self.gradient_accumulation_steps

    def _micro_position(self, batch_idx):
        """Index of this rank's micro batch within the optimizer step, in global (micro, rank)
        order. Matches StepSampler, so the same sample gets the same key on any world size."""
        return batch_idx * self.config.world_size + self.config.rank

    def _step_chunk_window(self):
        if self.chunk_window_schedule == 'det_v1':
            return det_v1_schedule(self.seed, self.step, self.force_window_size)
        if self.chunk_window_schedule == 'upstream_random':
            return None
        raise ValueError(f"unknown chunk_window_schedule {self.chunk_window_schedule!r}")

    def _train_step(self, batch, batch_idx):
        """Train a single batch, returns losses for logging."""
        batch = self.convert_input_format(batch)
        generator = (train_sample_generator(self.seed, self.step, self._micro_position(batch_idx))
                     if self.deterministic_inputs else None)
        input_dict = self._prepare_input_dict(batch, generator=generator,
                                              chunk_window=self._step_chunk_window())
        
        should_sync = (batch_idx + 1) % self.gradient_accumulation_steps == 0
        
        if not should_sync:
            self.transformer.set_requires_gradient_sync(False)
        else:
            self.transformer.set_requires_gradient_sync(True)

        output = self.transformer(input_dict, train_mode=True)
        latent_loss, action_loss = self.compute_loss(input_dict, output)
        loss = latent_loss + action_loss

        loss.backward()

        losses = {'latent_loss': latent_loss.detach(), 'action_loss': action_loss.detach()}
        if self.attn_mode == 'tpu_df':
            pad_sq = getattr(self.transformer, '_pad_grad_sq', None)
            if pad_sq is not None:
                prev = getattr(self, '_pad_grad_sq_acc', None)
                self._pad_grad_sq_acc = pad_sq.detach() if prev is None else prev + pad_sq.detach()
                self.transformer._pad_grad_sq = None
        losses['info'] = self._sample_info(input_dict, batch)
        
        # Only update weights after accumulating gradients
        if should_sync:
            total_norm = torch.nn.utils.clip_grad_norm_(self.transformer.parameters(), 2.0)
            losses['lr_applied'] = self.lr_scheduler.get_last_lr()[0]
            self.optimizer.step()
            self.lr_scheduler.step()
            if self.step == self.start_step:
                self._dtype_audit()
            self.optimizer.zero_grad()
            
            losses['total_norm'] = total_norm
            losses['should_log'] = True
        else:
            losses['should_log'] = False

        return losses

    # ------------------------------------------------------------------ metrics

    def _sample_info(self, input_dict, batch):
        B, _, L_F, L_H, L_W = input_dict['latent_dict']['noisy_latents'].shape
        _, _, A_F, A_H, A_W = input_dict['action_dict']['noisy_latents'].shape
        p = self.patch_size
        latent_tokens = B * (L_F // p[0]) * (L_H // p[1]) * (L_W // p[2])
        action_tokens = B * A_F * A_H * A_W
        unpadded = 2 * (latent_tokens + action_tokens)
        if self.attn_mode == 'tpu_df':
            from modules import tpu_attention
            align = tpu_attention.ALIGN
        else:
            align = 128
        info = {
            'seq_len_unpadded': unpadded,
            'seq_len': unpadded + (align - unpadded % align) % align,
            'chunk_size': int(input_dict['chunk_size']),
            'window_size': int(input_dict['window_size']),
        }
        if 'index' in batch:
            idx_list = batch['index'].tolist()
            info['_row_indices'] = idx_list
            if self.train_dataset is not None:
                info['sample_ids'] = [self.train_dataset.rows[i]['row_id'] for i in idx_list]
        return info

    def _dtype_audit(self):
        params = [p for p in self.transformer.parameters()]
        grads = [p.grad for p in params if p.grad is not None]
        moments, others = [], []
        for st in self.optimizer.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    (moments if k in ('exp_avg', 'exp_avg_sq') else others).append(v)
        n_float8 = sum(lbva_metrics.is_fp8(t.dtype) for t in params + grads + moments + others)
        self.metrics_writer.write({
            'record': 'dtype_audit',
            'step': self.step,
            'compute_dtype': lbva_metrics.dtype_name(self.dtype),
            'master_param_dtypes': lbva_metrics.dtype_histogram(params),
            'grad_dtypes': lbva_metrics.dtype_histogram(grads),
            'optim_moment_dtypes': lbva_metrics.dtype_histogram(moments),
            'optim_state_dtypes': lbva_metrics.dtype_histogram(moments + others),
            'fp8_tensor_count': int(n_float8),
        })

    def _init_metrics(self):
        config = self.config
        is_rank0 = config.rank == 0
        lbva_metrics.raise_compile_metrics_limit()
        run_id = [lbva_metrics.new_run_id() if is_rank0 else None]
        if dist.is_initialized():
            dist.broadcast_object_list(run_id, src=0)
        self.run_id = run_id[0]
        self.metrics_dir = Path(config.save_root) / 'metrics'
        self.metrics_writer = lbva_metrics.JsonlWriter(
            str(self.metrics_dir / 'train_metrics.jsonl'), enabled=(is_rank0 and not self.eval_only))
        repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.git_sha, git_dirty = lbva_metrics.git_info(repo_dir)
        if self.eval_only:
            return
        master_dtypes = sorted({lbva_metrics.dtype_name(p.dtype) for p in self.transformer.parameters()})
        manifest_sha = None
        if self.data_source == 'pack':
            from dataset.pack_dataset import manifest_sha256
            manifest_sha = manifest_sha256(config.pack_root, getattr(config, 'pack_manifest', 'MANIFEST.jsonl'))
        distinct_buckets = getattr(config, 'distinct_buckets', None)
        if distinct_buckets is None and self.data_source == 'pack':
            if self.sample_order == 'stream' and hasattr(self.train_sampler, 'steps'):
                distinct_buckets = len({rec.get('bucket') for rec in self.train_sampler.steps.values()
                                        if rec.get('bucket') is not None})
            else:
                distinct_buckets = len({r.get('bucket') for r in self.train_dataset.rows
                                        if r.get('bucket') is not None})
        env_lock_sha = os.environ.get('LBVA_ENV_LOCK_SHA256') or getattr(config, 'env_lock_sha256', None)
        self.metrics_writer.write({
            'record': 'meta',
            'schema_version': lbva_metrics.SCHEMA_VERSION,
            'run_id': self.run_id,
            'git_sha': self.git_sha,
            'git_dirty': git_dirty,
            'config_name': getattr(config, 'config_name', None),
            'seed': self.seed,
            'harness_nonce': os.environ.get('CAMPAIGN_HARNESS_NONCE') or os.environ.get('HARNESS_NONCE'),
            'env_lock_sha256': env_lock_sha,
            'world_size': config.world_size,
            'device_type': device_type(),
            'torch_version': torch.__version__,
            'attn_mode': self.attn_mode,
            'param_dtype': lbva_metrics.dtype_name(self.dtype),
            'reduce_dtype': 'float32',
            'master_param_dtype': master_dtypes[0] if len(master_dtypes) == 1 else master_dtypes,
            'patch_size': list(self.patch_size),
            'batch_size': config.batch_size,
            'gradient_accumulation_steps': self.gradient_accumulation_steps,
            'global_batch': config.world_size * config.batch_size * self.gradient_accumulation_steps,
            'learning_rate': config.learning_rate,
            'warmup_steps': config.warmup_steps,
            'weight_decay': config.weight_decay,
            'deterministic_inputs': self.deterministic_inputs,
            'data_source': self.data_source,
            'pack_root': getattr(config, 'pack_root', None),
            'pack_manifest_sha256': manifest_sha,
            'sample_order': self.sample_order,
            'stream_file': getattr(config, 'stream_file', None),
            'schedule': self.chunk_window_schedule,
            'force_window_size': self.force_window_size,
            'distinct_buckets': distinct_buckets,
            'num_steps': config.num_steps,
            'start_step': self.start_step,
            'resume_from': getattr(config, 'resume_from', None),
            'resumed_checkpoint_sha256': self.resumed_checkpoint_sha256,
        })

    # ------------------------------------------------------------------ eval

    @torch.no_grad()
    def evaluate(self):
        """Video and action loss on the fixed held-out split with step-independent keyed noise.

        Rows are split round robin over ranks (all ranks run the same number of forwards, as
        FSDP requires); cfg dropout is off; (chunk, window) comes from det_v1 keyed by row."""
        config = self.config
        if self.data_source != 'pack':
            raise ValueError("evaluate() requires data_source='pack'")
        eval_seed = getattr(config, 'eval_seed', 0)
        eval_set = PackDataset(config.pack_root, split='eval',
                               manifest=getattr(config, 'pack_manifest', 'MANIFEST.jsonl'))
        n = len(eval_set)
        ws, rank = config.world_size, config.rank
        per_rank = (n + ws - 1) // ws
        local = []
        if self.device.type == "tpu":
            for blk in self.transformer.blocks:
                if hasattr(blk, "set_reshard_after_forward"):
                    blk.set_reshard_after_forward(True)
        try:
            for j in range(per_rank):
                idx = j * ws + rank
                real = idx < n
                idx = idx if real else idx % n
                row = eval_set.rows[idx]
                batch = self.convert_input_format(pack_collate([eval_set[idx]]))
                input_dict = self._prepare_input_dict(
                    batch, generator=eval_sample_generator(eval_seed, row['row_id']),
                    chunk_window=det_v1_eval_schedule(eval_seed, row['row_id'], self.force_window_size),
                    cfg_dropout=False)
                if self.device.type == "tpu":
                    with torch.compiler.set_stance("force_eager"):
                        output = self.transformer(input_dict, train_mode=True)
                else:
                    output = self.transformer(input_dict, train_mode=True)
                latent_loss, action_loss = self.compute_loss(input_dict, output, grad_accum_scale=False)
                if real:
                    info = self._sample_info(input_dict, {})
                    local.append({'row_id': row['row_id'], 'idx': idx,
                                  'latent_loss': lbva_metrics.to_float(latent_loss),
                                  'action_loss': lbva_metrics.to_float(action_loss),
                                  'chunk_size': info['chunk_size'], 'window_size': info['window_size'],
                                  'seq_len_unpadded': info['seq_len_unpadded']})
        finally:
            if self.device.type == "tpu":
                restore_reshard = os.environ.get("LBVA_TPU_RESHARD_AFTER_FWD", "auto") != "0"
                for blk in self.transformer.blocks:
                    if hasattr(blk, "set_reshard_after_forward"):
                        blk.set_reshard_after_forward(restore_reshard)
                if self.attn_mode == "tpu_df":
                    from modules.tpu_attention_torch import TpuDfAttnFunc
                    TpuDfAttnFunc.self_mask = None
                    TpuDfAttnFunc.cross_mask = None
        gathered = [None] * ws if dist.is_initialized() else [local]
        if dist.is_initialized():
            dist.all_gather_object(gathered, local)
        if rank == 0:
            rows = sorted((r for g in gathered for r in g), key=lambda r: r.pop('idx'))
            lat = sum(r['latent_loss'] for r in rows) / len(rows)
            act = sum(r['action_loss'] for r in rows) / len(rows)
            from dataset.pack_dataset import manifest_sha256
            record = {
                'record': 'eval', 'schema_version': lbva_metrics.SCHEMA_VERSION,
                'step': self.step, 'run_id': self.run_id, 'git_sha': self.git_sha,
                'device_type': device_type(), 'seed': self.seed, 'eval_seed': eval_seed,
                'n_rows': len(rows),
                'manifest_sha256': manifest_sha256(config.pack_root, getattr(config, 'pack_manifest', 'MANIFEST.jsonl')),
                'latent_loss': lat, 'action_loss': act, 'loss': lat + act,
                'per_row': rows,
            }
            self.metrics_dir.mkdir(parents=True, exist_ok=True)
            with open(self.metrics_dir / f'eval_step{self.step:06d}.json', 'w') as f:
                json.dump(record, f, indent=1)
            logger.info(f"Eval step {self.step}: latent_loss={lat:.6f} action_loss={act:.6f} rows={len(rows)}")
        if dist.is_initialized():
            dist.barrier()

    # ------------------------------------------------------------------ checkpointing

    def _training_state_dicts(self):
        return {
            'model': get_model_state_dict(self.transformer),
            'optim': get_optimizer_state_dict(self.transformer, self.optimizer),
        }

    def save_checkpoint(self,):
        """Save model checkpoint in the same format as pretrained model."""
        if self.device.type == 'tpu':
            from distributed.tpu_checkpoint import save_checkpoint_tpu
            return save_checkpoint_tpu(self, lbva_metrics, logger)
        t0 = time.perf_counter()
        checkpoint_dir = self.save_dir / f"checkpoint_step_{self.step}"
        try:
            state_dict = get_model_state_dict(
                self.transformer,
                options=StateDictOptions(full_state_dict=True, cpu_offload=True),
            )
            state_dict_bf16 = {k: v.to(torch.bfloat16) for k, v in state_dict.items()}

            # Only rank 0 saves the checkpoint
            if self.config.rank == 0:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

                # Save transformer in the same format as pretrained model
                transformer_dir = checkpoint_dir / "transformer"
                transformer_dir.mkdir(parents=True, exist_ok=True)

                logger.info(f"Saving transformer to {transformer_dir}")

                # Manually save in diffusers format (outside FSDP context to avoid deadlock)
                # Save model weights
                model_file = transformer_dir / "diffusion_pytorch_model.safetensors"
                save_file(state_dict_bf16, model_file)

                # Save config (copy from original transformer config and update _name_or_path)
                config_file = transformer_dir / "config.json"
                config_dict = dict(self.transformer.config)
                config_dict.pop('_name_or_path', None)
                with open(config_file, 'w') as f:
                    json.dump(config_dict, f, indent=2)

                logger.info(f"Checkpoint saved successfully at step {self.step}")

            # Synchronize all processes after saving
            if dist.is_initialized():
                dist.barrier()

        except Exception as e:
            if self.config.rank == 0:
                logger.error(f"Failed to save checkpoint: {e}")
                import traceback
                logger.error(traceback.format_exc())
            # Ensure all processes stay synchronized even on error
            if dist.is_initialized():
                dist.barrier()

        if getattr(self.config, 'save_training_state', True):
            # Sharded fp32 model + AdamW state, LR schedule, step, data cursor and RNG, so a
            # resumed run reproduces the uninterrupted one. Errors here must not be swallowed.
            dcp.save(self._training_state_dicts(), checkpoint_id=str(checkpoint_dir / "training_state"))
            rng_dir = checkpoint_dir / "rng"
            rng_dir.mkdir(parents=True, exist_ok=True)
            rng = {'cpu': torch.get_rng_state()}
            if device_type() == 'cuda':
                rng['cuda'] = torch.cuda.get_rng_state()
            torch.save(rng, rng_dir / f"rank{self.config.rank}.pt")
            if self.config.rank == 0:
                meta = {
                    'step': self.step,
                    'data_cursor_step': self.step,
                    'seed': self.seed,
                    'lr_scheduler': self.lr_scheduler.state_dict(),
                    'world_size': self.config.world_size,
                    'sample_order': self.sample_order,
                    'run_id': self.run_id,
                    'git_sha': self.git_sha,
                }
                with open(checkpoint_dir / "meta.json", 'w') as f:
                    json.dump(meta, f, indent=2, default=str)
            if dist.is_initialized():
                dist.barrier()
        total = time.perf_counter() - t0
        ckpt_sha = lbva_metrics.checkpoint_sha256(checkpoint_dir) if self.config.rank == 0 else None
        self.metrics_writer.write({'record': 'checkpoint', 'step': self.step, 'path': str(checkpoint_dir),
                                   'checkpoint_sha256': ckpt_sha,
                                   'blocking_save_s': total, 'total_save_s': total})

    def _load_training_state(self, checkpoint_path):
        """Restore model + optimizer + LR schedule + step + data cursor + RNG from save_checkpoint."""
        if self.device.type == 'tpu':
            from distributed.tpu_checkpoint import load_training_state_tpu
            return load_training_state_tpu(self, checkpoint_path, lbva_metrics, logger)
        checkpoint_dir = Path(checkpoint_path)
        meta_path = checkpoint_dir / "meta.json"
        if not meta_path.exists():
            if self.config.rank == 0:
                logger.warning(f"Training state not found: {meta_path}, starting from step 0 "
                               f"with weights from {checkpoint_dir / 'transformer'}")
            return
        with open(meta_path) as f:
            meta = json.load(f)
        self.resumed_checkpoint_sha256 = lbva_metrics.checkpoint_sha256(checkpoint_dir)
        if self.config.rank == 0:
            logger.info(f"Loading training state from {checkpoint_dir}")

        state = self._training_state_dicts()
        ckpt_path = str(checkpoint_dir / "training_state")
        # Parameters that never receive a gradient (condition_embedder_action.text_embedder is
        # unused by forward_train) have no AdamW state in the saved run, but the load template
        # initializes one for every parameter. Those entries are never read (AdamW skips params
        # with grad None), so they may stay at their template values; any other missing key is
        # a real error.
        saved_keys = set(dcp.FileSystemReader(ckpt_path).read_metadata().state_dict_metadata)

        def _flat(d, prefix):
            for k, v in d.items():
                key = f"{prefix}.{k}"
                if isinstance(v, dict):
                    yield from _flat(v, key)
                else:
                    yield key
        stateless = set()
        for fqn, st in state['optim']['state'].items():
            prefix = f"optim.state.{fqn}"
            if not any(s.startswith(prefix + ".") for s in saved_keys):
                stateless.add(fqn)
        missing = [k[1:] for k in _flat({'model': state['model'], 'optim': {'state': state['optim']['state']}}, '')
                   if k[1:] not in saved_keys]
        bad = [k for k in missing
               if not any(k.startswith(f"optim.state.{fqn}.") for fqn in stateless)]
        if bad:
            raise RuntimeError(f"checkpoint {ckpt_path} lacks keys: {bad[:10]}")
        dcp.load(state, checkpoint_id=ckpt_path,
                 planner=dcp.DefaultLoadPlanner(allow_partial_load=bool(missing)))
        set_model_state_dict(self.transformer, state['model'])
        set_optimizer_state_dict(self.transformer, self.optimizer, optim_state_dict=state['optim'])
        self.lr_scheduler.load_state_dict(meta['lr_scheduler'])
        self.step = int(meta['step'])
        self.start_step = self.step

        rng_file = checkpoint_dir / "rng" / f"rank{self.config.rank}.pt"
        if rng_file.exists() and meta.get('world_size') == self.config.world_size:
            rng = torch.load(rng_file, weights_only=False)
            torch.set_rng_state(rng['cpu'])
            if 'cuda' in rng and device_type() == 'cuda':
                torch.cuda.set_rng_state(rng['cuda'])

        if self.sample_order == 'upstream' and self.config.rank == 0:
            logger.warning("sample_order='upstream' cannot restore the data cursor exactly")
        self._build_loader(start_step=int(meta['data_cursor_step']))

        if self.config.rank == 0:
            logger.info(f"Training state loaded, resuming from step {self.step}")

        # Synchronize all ranks
        if dist.is_initialized():
            dist.barrier()

    # ------------------------------------------------------------------ loop

    def train(self):
        """Main training loop - train by steps instead of epochs."""
        logger.info(f"Starting training for {self.config.num_steps} steps...")
        self.transformer.train()
        stop_after = getattr(self.config, 'stop_after_steps', None)
        eval_interval = getattr(self.config, 'eval_interval', None)
        wall_t0 = time.perf_counter()
        step_times = {}
        seq_lens_seen = set()

        progress_bar = tqdm(
            total=self.config.num_steps,
            desc="Training",
            disable=(self.config.rank != 0),
            leave=True,
            dynamic_ncols=True,
            initial=self.step
        )

        if getattr(self.config, 'eval_at_start', False):
            self.evaluate()

        self.optimizer.zero_grad()
        accumulated_latent_losses = []
        accumulated_action_losses = []
        accumulated_info = []
        step_in_accumulation = 0
        data_time = 0.0
        steps_this_run = 0
        reset_peak_memory_stats()
        step_t0 = time.perf_counter()

        try:
            while self.step < self.config.num_steps:
                # Get next batch (handles epoch reset automatically)
                t_data = time.perf_counter()
                batch = self._get_next_batch()
                data_time += time.perf_counter() - t_data
                
                losses = self._train_step(batch, step_in_accumulation)
                
                # Accumulate losses for logging
                accumulated_latent_losses.append(losses['latent_loss'])
                accumulated_action_losses.append(losses['action_loss'])
                accumulated_info.append(losses['info'])
                step_in_accumulation += 1

                # Log and checkpoint when optimizer steps
                if losses['should_log']:
                    lr = self.lr_scheduler.get_last_lr()[0]

                    # Average accumulated losses
                    latent_loss_show = dist_mean(torch.stack(accumulated_latent_losses).sum()).detach().cpu().item()
                    action_loss_show = dist_mean(torch.stack(accumulated_action_losses).sum()).detach().cpu().item()
                    max_latent_loss_show = dist_max(torch.stack(accumulated_latent_losses).sum()).detach().cpu().item()
                    max_action_loss_show = dist_max(torch.stack(accumulated_action_losses).sum()).detach().cpu().item()

                    synchronize()
                    step_time = time.perf_counter() - step_t0
                    info_all = [accumulated_info]
                    if dist.is_initialized():
                        if (
                            self.device.type == 'tpu'
                            and self.config.batch_size == 1
                            and self.data_source == 'pack'
                        ):
                            # Fixed-shape int32 gather avoids per-step pickle + variable-length all_gather_object.
                            n_m = len(accumulated_info)
                            packed = []
                            for inf in accumulated_info:
                                idxs = inf.get('_row_indices') or []
                                r_idx = int(idxs[0]) if idxs else -1
                                packed.extend([
                                    int(inf['seq_len_unpadded']),
                                    int(inf['seq_len']),
                                    int(inf['chunk_size']),
                                    int(inf['window_size']),
                                    r_idx,
                                    len(idxs),
                                ])
                            loc_t = torch.tensor(packed, dtype=torch.int32, device=self.device)
                            gat_t = torch.empty(self.config.world_size * len(packed), dtype=torch.int32, device=self.device)
                            dist.all_gather_into_tensor(gat_t, loc_t)
                            vals_g = gat_t.cpu().tolist()
                            info_all = []
                            stride = n_m * 6
                            for r in range(self.config.world_size):
                                r_list = []
                                base = r * stride
                                for m in range(n_m):
                                    off = base + m * 6
                                    su, sl, cs, ws_v, r_idx, n_clips = vals_g[off:off + 6]
                                    rec = {
                                        'seq_len_unpadded': su,
                                        'seq_len': sl,
                                        'chunk_size': cs,
                                        'window_size': ws_v,
                                    }
                                    if r_idx >= 0 and n_clips > 0 and self.train_dataset is not None:
                                        rid = self.train_dataset.rows[r_idx]['row_id']
                                        rec['sample_ids'] = [rid] * n_clips
                                    r_list.append(rec)
                                info_all.append(r_list)
                        else:
                            info_all = [None] * self.config.world_size
                            dist.all_gather_object(info_all, accumulated_info)
                    peak_mem = max_memory_allocated_gib()

                    # Clear accumulated losses
                    accumulated_latent_losses = []
                    accumulated_action_losses = []
                    rank0_info = accumulated_info[0]
                    accumulated_info = []
                    step_in_accumulation = 0

                    if self.step % self.config.gc_interval == 0:
                        empty_cache()
                        gc.collect()

                    total_norm_f = lbva_metrics.to_float(losses['total_norm'])
                    if self.config.rank == 0:
                        progress_bar.n += 1
                        progress_bar.set_postfix({
                            'latent_loss': f'{latent_loss_show:.4f}',
                            'action_loss': f'{action_loss_show:.4f}',
                            'step': self.step,
                            'grad_norm': f'{total_norm_f:.2f}',
                            'lr': f'{lr:.2e}'
                        })
                        if self.config.enable_wandb:
                            self.wandb.log({
                                'loss_metrics/global_avg_video_loss': latent_loss_show,
                                'loss_metrics/global_avg_action_loss': action_loss_show,
                                'loss_metrics/global_max_video_loss': max_latent_loss_show,
                                'loss_metrics/global_max_action_loss': max_action_loss_show,
                                'grad_norm': total_norm_f,
                                'lr': lr,
                            }, step=self.step)

                    # Global (micro, rank) order, matching the keyed noise positions.
                    micro = [info_all[r][m] for m in range(len(info_all[0])) for r in range(len(info_all))]
                    sampling = {}
                    if self.chunk_window_schedule == 'upstream_random' and self.deterministic_inputs:
                        sampling['chunk_window_by_micro_rank'] = [
                            [[i['chunk_size'], i['window_size']] for i in group] for group in zip(*info_all)]
                    tokens = sum(i['seq_len_unpadded'] for i in micro)
                    recompiles, graph_breaks = lbva_metrics.compile_stats()
                    seq_lens_seen.update(i['seq_len'] for i in micro)
                    step_times[self.step] = step_time
                    vals = [latent_loss_show, action_loss_show, total_norm_f]
                    if self.attn_mode == 'tpu_df':
                        # Sum of squared pad row grads over micro batches and ranks; 0.0 when no padding.
                        acc = getattr(self, '_pad_grad_sq_acc', None)
                        acc = torch.zeros((), device=self.device) if acc is None else acc.reshape(())
                        if dist.is_initialized():
                            dist.all_reduce(acc, op=dist.ReduceOp.SUM)
                        pad_region_grad_norm = float(acc.sqrt().cpu())
                        self._pad_grad_sq_acc = None
                        self.metrics_writer.write({
                            'record': 'train_step',
                            'step': self.step,
                            'latent_loss': latent_loss_show,
                            'action_loss': action_loss_show,
                            'loss': latent_loss_show + action_loss_show,
                            'latent_loss_max': max_latent_loss_show,
                            'action_loss_max': max_action_loss_show,
                            'grad_norm': total_norm_f,
                            'lr': losses['lr_applied'],
                            'step_time_s': step_time,
                            'data_time_s': data_time,
                            'seq_len': rank0_info['seq_len'],
                            'seq_len_unpadded': rank0_info['seq_len_unpadded'],
                            'seq_len_max': max(i['seq_len'] for i in micro),
                            'tokens': tokens,
                            'tokens_per_s': tokens / step_time if step_time > 0 else None,
                            'chunk_size': rank0_info['chunk_size'],
                            'window_size': rank0_info['window_size'],
                            **sampling,
                            'sample_ids': [s for i in micro for s in i.get('sample_ids', [])],
                            'actions_mask_applied': True,
                            'nonfinite': sum(not math.isfinite(v) for v in vals),
                            'peak_mem_gib': peak_mem,
                            'recompiles': recompiles,
                            'graph_breaks': graph_breaks,
                            'pad_region_grad_norm': pad_region_grad_norm,
                        })
                    elif self.attn_mode != 'tpu_df':
                        self.metrics_writer.write({
                            'record': 'train_step',
                            'step': self.step,
                            'latent_loss': latent_loss_show,
                            'action_loss': action_loss_show,
                            'loss': latent_loss_show + action_loss_show,
                            'latent_loss_max': max_latent_loss_show,
                            'action_loss_max': max_action_loss_show,
                            'grad_norm': total_norm_f,
                            'lr': losses['lr_applied'],
                            'step_time_s': step_time,
                            'data_time_s': data_time,
                            'seq_len': rank0_info['seq_len'],
                            'seq_len_unpadded': rank0_info['seq_len_unpadded'],
                            'seq_len_max': max(i['seq_len'] for i in micro),
                            'tokens': tokens,
                            'tokens_per_s': tokens / step_time if step_time > 0 else None,
                            'chunk_size': rank0_info['chunk_size'],
                            'window_size': rank0_info['window_size'],
                            **sampling,
                            'sample_ids': [s for i in micro for s in i.get('sample_ids', [])],
                            'actions_mask_applied': True,
                            'nonfinite': sum(not math.isfinite(v) for v in vals),
                            'peak_mem_gib': peak_mem,
                            'recompiles': recompiles,
                            'graph_breaks': graph_breaks,
                            'pad_region_grad_norm': None,
                        })
                    
                    self.step += 1
                    steps_this_run += 1
                    
                    save_steps = getattr(self.config, 'save_steps', None)
                    should_save = (self.step in save_steps) if save_steps is not None else (self.step % self.config.save_interval == 0)
                    if should_save:
                        if self.config.rank == 0:
                            logger.info(f"Starting save model at step {self.step}")
                        self.save_checkpoint()
                    if self.device.type == 'tpu':
                        from distributed.tpu_checkpoint import poll_async_saves
                        poll_async_saves(self, wait=False)
                    if eval_interval and self.step % eval_interval == 0:
                        self.evaluate()

                    if stop_after is not None and steps_this_run >= stop_after:
                        if self.config.rank == 0:
                            logger.info(f"stop_after_steps={stop_after} reached at step {self.step}")
                        break

                    data_time = 0.0
                    reset_peak_memory_stats()

                if dist.is_initialized():
                    dist.barrier()
                if step_in_accumulation == 0:
                    step_t0 = time.perf_counter()
        finally:
            if self.device.type == 'tpu':
                from distributed.tpu_checkpoint import poll_async_saves
                poll_async_saves(self, wait=True)
            progress_bar.close()
        window = [t for s, t in step_times.items() if 5 <= s <= 20]
        recompiles, graph_breaks = lbva_metrics.compile_stats()
        self.metrics_writer.write({
            'record': 'summary',
            'steps_done': steps_this_run,
            'final_step': self.step,
            'median_step_time_s_5_20': statistics.median(window) if window else None,
            'median_step_time_s_all_after_5': (statistics.median([t for s, t in step_times.items() if s >= 5])
                                               if any(s >= 5 for s in step_times) else None),
            'distinct_buckets_seen': len(seq_lens_seen),
            'seq_lens_seen': sorted(seq_lens_seen),
            'recompiles': recompiles,
            'graph_breaks': graph_breaks,
            'oom_events': 0,
            'wall_s': time.perf_counter() - wall_t0,
        })
        self.metrics_writer.close()
        logger.info("Training completed!")


def _parse_override(text):
    key, sep, raw = text.partition('=')
    if not sep:
        raise argparse.ArgumentTypeError(f"--set expects key=value, got {text!r}")
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        value = raw
    return key.strip(), value


def run(args):
    """Main entry point."""
    config = copy.deepcopy(VA_CONFIGS[args.config_name])
    config.config_name = args.config_name
    for key, value in args.set or []:
        config[key] = value

    rank = int(os.getenv("RANK", 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    init_distributed(world_size, local_rank, rank)

    config.rank = rank
    config.local_rank = local_rank
    config.world_size = world_size

    if args.save_root is not None:
        config.save_root = args.save_root

    if rank == 0:
        logger.info(f"Using config: {args.config_name}")
        logger.info(f"World size: {world_size}, Local rank: {local_rank}")

    trainer = Trainer(config, eval_only=args.eval_only)
    if args.eval_only:
        trainer.evaluate()
    else:
        trainer.train()
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def main():
    """Parse arguments and run training."""
    parser = argparse.ArgumentParser(description="Train WAN model for robotics")
    parser.add_argument(
        "--config-name",
        type=str,
        default='robotwin_train',
        help="Config name",
    )
    parser.add_argument(
        "--save-root",
        type=str,
        default=None,
        help="Root directory for saving checkpoints",
    )
    parser.add_argument(
        "--set",
        type=_parse_override,
        action="append",
        help="Override a config field, e.g. --set num_steps=20 --set pack_root=/data/packs (repeatable)",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Run the held-out evaluation once (honours --set resume_from=...) and exit",
    )

    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    init_logger()
    main()
