"""
Finetuning script for PI0/PI05 models. No config.py editing needed.

Usage:
  uv run scripts/finetune.py \
      --repo-id omni_simulation/freightfranka_water2trash_perturbed_540 \
      --robot-type freightfranka \
      --checkpoint-path checkpoints/.../30000 \
      --exp-name my_finetune

  # Multi-GPU
  uv run torchrun --standalone --nproc_per_node=2 scripts/finetune.py ...

  # Resume
  uv run scripts/finetune.py ... --resume
"""

import dataclasses
import gc
import logging
import os
import pathlib
import platform
import shutil
import time
from typing import Literal

import jax
import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist
import torch.nn.parallel
import tqdm
import tyro
import wandb

import openpi.models.model as _model
import openpi.models.pi0_config
import openpi.models_pytorch.pi0_pytorch
import openpi.shared.normalize as _normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data


ROBOT_TYPES = {
    "freightfranka": "FreightFrankaMomagenDataConfig",
    "franka": "FrankaMomagenDataConfig",
    "agilex": "LeRobotAgileXDataConfig",
    "aloha": "LeRobotAlohaDataConfig",
    "libero": "LeRobotLiberoDataConfig",
    "droid": "LeRobotDROIDDataConfig",
}


@dataclasses.dataclass
class FinetuneConfig:
    """CLI arguments for finetuning."""

    # Dataset repo id (e.g. omni_simulation/freightfranka_water2trash_perturbed_540).
    repo_id: str

    # Robot type. Determines data transforms.
    robot_type: str

    # Path to checkpoint directory containing model.safetensors.
    checkpoint_path: str

    # Name for this finetuning experiment.
    exp_name: str

    # Asset id for norm stats lookup. Defaults to repo_id if not set.
    asset_id: str | None = None

    # Action horizon.
    action_horizon: int = 50

    # Training hyperparameters.
    num_train_steps: int = 10_000
    batch_size: int = 16
    learning_rate: float = 5e-5
    warmup_steps: int = 1_000
    save_interval: int = 2_000
    log_interval: int = 100
    max_grad_norm: float = 1.0
    seed: int = 42
    precision: Literal["bfloat16", "float32"] = "bfloat16"

    # Output.
    checkpoint_base_dir: str = "./checkpoints_finetune"
    wandb_enabled: bool = True
    resume: bool = False


def init_logging():
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        logger.handlers[0].setFormatter(formatter)


def setup_ddp():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world_size > 1
    if use_ddp and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend, init_method="env://")

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    return use_ddp, local_rank, device


def cleanup_ddp():
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def load_norm_stats_from_checkpoint(checkpoint_path: pathlib.Path) -> dict | None:
    """Load norm stats from a checkpoint's assets/ directory."""
    assets_dir = checkpoint_path / "assets"
    if not assets_dir.exists():
        return None
    for sub in assets_dir.iterdir():
        if sub.is_dir() and (sub / "norm_stats.json").exists():
            norm_stats = _normalize.load(sub)
            logging.info(f"Loaded norm stats from checkpoint: {sub}")
            return norm_stats
    return None


def build_data_config(args: FinetuneConfig, model_config: _model.BaseModelConfig) -> _config.DataConfig:
    """Build a DataConfig from CLI args. Loads norm stats from checkpoint if needed."""
    if args.robot_type not in ROBOT_TYPES:
        raise ValueError(f"Unknown robot_type '{args.robot_type}'. Supported: {list(ROBOT_TYPES.keys())}")

    effective_asset_id = args.asset_id or args.repo_id
    assets_config = _config.AssetsConfig(asset_id=effective_asset_id)
    factory_cls = getattr(_config, ROBOT_TYPES[args.robot_type])
    factory = factory_cls(repo_id=args.repo_id, assets=assets_config)
    data_config = factory.create(pathlib.Path("./assets"), model_config)

    # If no norm stats found in assets dir, load from the source checkpoint.
    if data_config.norm_stats is None:
        ckpt_norm_stats = load_norm_stats_from_checkpoint(pathlib.Path(args.checkpoint_path))
        if ckpt_norm_stats is not None:
            data_config = dataclasses.replace(data_config, norm_stats=ckpt_norm_stats)
        else:
            logging.warning("No norm stats found in assets/ or checkpoint. Training may fail.")

    return data_config


def save_checkpoint(model, optimizer, global_step, ckpt_dir, data_config, wandb_enabled):
    """Save checkpoint with model, optimizer, and metadata."""
    final_dir = ckpt_dir / f"{global_step}"
    tmp_dir = ckpt_dir / f"tmp_{global_step}"

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    model_to_save = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    safetensors.torch.save_model(model_to_save, tmp_dir / "model.safetensors")
    torch.save(optimizer.state_dict(), tmp_dir / "optimizer.pt")
    torch.save({"global_step": global_step, "timestamp": time.time()}, tmp_dir / "metadata.pt")

    if data_config.norm_stats is not None and data_config.asset_id is not None:
        _normalize.save(tmp_dir / "assets" / data_config.asset_id, data_config.norm_stats)

    if final_dir.exists():
        shutil.rmtree(final_dir)
    tmp_dir.rename(final_dir)

    logging.info(f"Saved checkpoint at step {global_step} -> {final_dir}")
    if wandb_enabled:
        wandb.log({"checkpoint_step": global_step}, step=global_step)


def load_finetune_checkpoint(model, optimizer, ckpt_dir, device):
    """Load latest checkpoint from a finetuning run for resume."""
    steps = [int(d.name) for d in ckpt_dir.iterdir() if d.is_dir() and d.name.isdigit()]
    if not steps:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")

    latest_step = max(steps)
    ckpt = ckpt_dir / f"{latest_step}"

    model_to_load = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    safetensors.torch.load_model(model_to_load, ckpt / "model.safetensors", device=str(device))

    opt_state = torch.load(ckpt / "optimizer.pt", map_location=device, weights_only=False)
    optimizer.load_state_dict(opt_state)
    del opt_state

    metadata = torch.load(ckpt / "metadata.pt", map_location=device, weights_only=False)
    global_step = metadata.get("global_step", latest_step)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    logging.info(f"Resumed from step {global_step}")
    return global_step


def finetune(args: FinetuneConfig):
    use_ddp, local_rank, device = setup_ddp()
    is_main = (not use_ddp) or (dist.get_rank() == 0)

    torch.manual_seed(args.seed + local_rank)
    np.random.seed(args.seed + local_rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + local_rank)

    # Build model config.
    model_cfg = openpi.models.pi0_config.Pi0Config(
        dtype=args.precision,
        pi05=True,
        action_horizon=args.action_horizon,
    )

    # Build data config and loader.
    data_config = build_data_config(args, model_cfg)
    dataset = _data.create_torch_dataset(data_config, model_cfg.action_horizon, model_cfg)
    dataset = _data.transform_dataset(dataset, data_config)

    sampler = None
    local_batch_size = args.batch_size
    if torch.distributed.is_initialized():
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset,
            num_replicas=torch.distributed.get_world_size(),
            rank=torch.distributed.get_rank(),
            shuffle=True,
            drop_last=True,
        )
        local_batch_size = args.batch_size // torch.distributed.get_world_size()

    torch_loader = _data.TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        seed=args.seed,
        framework="pytorch",
    )
    loader = _data.DataLoaderImpl(data_config, torch_loader)

    # Checkpoint directory.
    ckpt_dir = pathlib.Path(args.checkpoint_base_dir) / args.exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Init wandb.
    if is_main:
        if not args.wandb_enabled:
            wandb.init(mode="disabled")
        elif args.resume and (ckpt_dir / "wandb_id.txt").exists():
            run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
            wandb.init(id=run_id, resume="must", project="openpi-finetune")
        else:
            wandb.init(name=args.exp_name, project="openpi-finetune")
            (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    # Build model and load pre-trained weights.
    model = openpi.models_pytorch.pi0_pytorch.PI0Pytorch(model_cfg).to(device)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        logging.info("Enabled gradient checkpointing")

    checkpoint_model_path = pathlib.Path(args.checkpoint_path) / "model.safetensors"
    if not checkpoint_model_path.exists():
        raise FileNotFoundError(f"model.safetensors not found at {checkpoint_model_path}")
    safetensors.torch.load_model(model, str(checkpoint_model_path), device=str(device))
    logging.info(f"Loaded pre-trained weights from {checkpoint_model_path}")

    # DDP.
    if use_ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
        )

    # Optimizer.
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=1e-10,
    )

    # Resume.
    global_step = 0
    if args.resume:
        global_step = load_finetune_checkpoint(model, optim, ckpt_dir, device)

    # LR schedule: warmup then cosine decay.
    decay_steps = args.num_train_steps
    end_lr = args.learning_rate * 0.1

    def lr_schedule(step):
        if step < args.warmup_steps:
            init_lr = args.learning_rate / (args.warmup_steps + 1)
            return init_lr + (args.learning_rate - init_lr) * step / args.warmup_steps
        progress = min(1.0, (step - args.warmup_steps) / max(1, decay_steps - args.warmup_steps))
        cos = 0.5 * (1 + np.cos(np.pi * progress))
        return end_lr + (args.learning_rate - end_lr) * cos

    model.train()
    start_time = time.time()
    infos = []

    world_size = dist.get_world_size() if use_ddp else 1
    if is_main:
        logging.info(f"Host: {platform.node()} | GPUs: {world_size}")
        logging.info(f"Data: {args.repo_id} | Robot: {args.robot_type} | Batch: {args.batch_size}")
        logging.info(f"Steps: {args.num_train_steps} | LR: {args.learning_rate:.2e} | Warmup: {args.warmup_steps}")
        logging.info(f"Checkpoint: {args.checkpoint_path}")
        logging.info(f"Output: {ckpt_dir}")

    pbar = tqdm.tqdm(total=args.num_train_steps, initial=global_step, desc="Finetuning") if is_main else None

    while global_step < args.num_train_steps:
        if use_ddp and hasattr(loader, "set_epoch"):
            loader.set_epoch(global_step)

        for observation, actions in loader:
            if global_step >= args.num_train_steps:
                break

            observation = jax.tree.map(lambda x: x.to(device), observation)
            actions = actions.to(torch.float32).to(device)

            for pg in optim.param_groups:
                pg["lr"] = lr_schedule(global_step)

            losses = model(observation, actions)
            if isinstance(losses, (list, tuple)):
                losses = torch.stack(losses)
            elif not isinstance(losses, torch.Tensor):
                losses = torch.tensor(losses, device=device, dtype=torch.float32)
            loss = losses.mean()

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
            optim.step()
            optim.zero_grad(set_to_none=True)

            if is_main:
                infos.append({
                    "loss": loss.item(),
                    "lr": optim.param_groups[0]["lr"],
                    "grad_norm": float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm,
                })

            if is_main and global_step % args.log_interval == 0 and infos:
                elapsed = time.time() - start_time
                avg_loss = sum(i["loss"] for i in infos) / len(infos)
                avg_lr = sum(i["lr"] for i in infos) / len(infos)
                avg_gn = sum(i["grad_norm"] for i in infos) / len(infos)
                logging.info(
                    f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} grad_norm={avg_gn:.2f} time={elapsed:.1f}s"
                )
                if args.wandb_enabled:
                    wandb.log({"loss": avg_loss, "learning_rate": avg_lr, "grad_norm": avg_gn}, step=global_step)
                start_time = time.time()
                infos = []

            global_step += 1

            if is_main and (
                (global_step % args.save_interval == 0 and global_step > 0)
                or global_step == args.num_train_steps
            ):
                save_checkpoint(model, optim, global_step, ckpt_dir, data_config, args.wandb_enabled)

            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optim.param_groups[0]['lr']:.2e}")

    if pbar is not None:
        pbar.close()
    if is_main and args.wandb_enabled:
        wandb.finish()
    cleanup_ddp()


def main():
    init_logging()
    args = tyro.cli(FinetuneConfig)
    finetune(args)


if __name__ == "__main__":
    main()
