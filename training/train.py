#!/usr/bin/env python3
"""
OpenMythos — Production Training Script

Designed for RunPod (PyTorch notebook, latest CUDA/PyTorch).

Single GPU:
    python training/train.py

Multi-GPU:
    torchrun --nproc_per_node=$(python -c "import torch; print(torch.cuda.device_count())") training/train.py

Environment variables (all optional):
    MYTHOS_VARIANT      - "1b" or "3b" (default "3b")
    MYTHOS_SEQ_LEN      - context length (default 2048)
    MYTHOS_MICRO_BATCH   - per-GPU batch size (default 4)
    MYTHOS_TARGET_TOKENS - total tokens to train on (default 50_000_000_000)
    MYTHOS_LR           - peak learning rate (default 3e-4)
    MYTHOS_CKPT_DIR     - checkpoint directory (default "checkpoints")
    MYTHOS_STAGE        - training stage: "warmup", "main", "polish" (default "main")
    MYTHOS_WANDB        - set to "1" to enable Weights & Biases logging
    MYTHOS_RESUME       - path to checkpoint to resume from (or "auto" for latest)
"""

import os
import math
import time
import json
from dataclasses import asdict

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    MixedPrecision,
    FullStateDictConfig,
    StateDictType,
)
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
from contextlib import nullcontext

from datasets import load_dataset, interleave_datasets

from open_mythos import OpenMythos
from open_mythos.main import TransformerBlock, RecurrentBlock
from open_mythos.variants import mythos_1b, mythos_3b
from open_mythos.tokenizer import MythosTokenizer

try:
    import wandb

    _HAS_WANDB = True
except ImportError:
    _HAS_WANDB = False


# ---------------------------------------------------------------------------
# Configuration — all training settings in one place
# ---------------------------------------------------------------------------


def get_config() -> dict:
    """
    Build training configuration from environment variables with sane defaults.

    Every hyperparameter is configurable via environment variable so you can
    tune from RunPod's web terminal without editing code. Defaults are set for
    the 3B variant on a single RTX PRO 6000 Blackwell (96GB).
    """
    variant = os.environ.get("MYTHOS_VARIANT", "3b")
    stage = os.environ.get("MYTHOS_STAGE", "main")

    return {
        # Model
        "variant": variant,
        # Training
        "seq_len": int(os.environ.get("MYTHOS_SEQ_LEN", "2048")),
        "micro_batch": int(os.environ.get("MYTHOS_MICRO_BATCH", "4")),
        "target_tokens": int(os.environ.get("MYTHOS_TARGET_TOKENS", "50000000000")),
        "lr": float(os.environ.get("MYTHOS_LR", "3e-4")),
        "min_lr_ratio": 0.1,  # min_lr = lr * min_lr_ratio
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.95,
        "grad_clip": 1.0,
        "warmup_steps": 2000,
        # Logging & checkpoints
        "log_every": 10,
        "ckpt_every": 1000,
        "ckpt_dir": os.environ.get("MYTHOS_CKPT_DIR", "checkpoints"),
        "keep_last_ckpts": 3,
        "use_wandb": os.environ.get("MYTHOS_WANDB", "0") == "1",
        "resume": os.environ.get("MYTHOS_RESUME", "auto"),
        # Data
        "stage": stage,
        "num_workers": 4,
    }


# ---------------------------------------------------------------------------
# Dataset Mixtures — code-and-reasoning-heavy
# ---------------------------------------------------------------------------


# Each stage defines a dict of {dataset_id: (config_name, text_field, weight)}
# config_name is None for datasets without sub-configs
# text_field is the column containing the text to tokenize

STAGE_MIXTURES = {
    # Phase 1: Clean English warmup (~50M-1B tokens)
    # Teaches basic grammar and sentence structure before complexity
    "warmup": {
        "HuggingFaceTB/cosmopedia-v2": (None, "text", 0.80),
        "roneneldan/TinyStories": (None, "text", 0.20),
    },
    # Phase 2: Main pretraining — code + reasoning heavy
    # 40% code, 15% math, 30% science/edu, 15% general
    "main": {
        "bigcode/the-stack-v2-dedup": ("default", "content", 0.30),
        "HuggingFaceTB/stack-edu": (None, "text", 0.10),
        "open-web-math/open-web-math": (None, "text", 0.10),
        "EleutherAI/proof-pile-2": ("default", "text", 0.05),
        "HuggingFaceFW/fineweb-edu": ("sample-10BT", "text", 0.20),
        "HuggingFaceTB/cosmopedia-v2": (None, "text", 0.10),
        "mlfoundations/dclm-baseline-1.0": (None, "text", 0.10),
        "teknium/OpenHermes-2.5": (None, "conversations", 0.05),
    },
    # Phase 3: Quality polish — highest quality subsets only
    "polish": {
        "bigcode/the-stack-v2-dedup": ("default", "content", 0.35),
        "HuggingFaceTB/stack-edu": (None, "text", 0.15),
        "open-web-math/open-web-math": (None, "text", 0.15),
        "HuggingFaceFW/fineweb-edu": ("sample-10BT", "text", 0.15),
        "EleutherAI/proof-pile-2": ("default", "text", 0.10),
        "HuggingFaceTB/cosmopedia-v2": (None, "text", 0.10),
    },
}


# ---------------------------------------------------------------------------
# Streaming Dataset with Interleaved Mixtures
# ---------------------------------------------------------------------------


class MixedStreamingDataset(IterableDataset):
    """
    Streaming multi-dataset loader yielding fixed-length (input, target) pairs.

    Interleaves multiple HuggingFace streaming datasets according to
    configurable weights. Each (rank, worker_id) pair gets a deterministic
    shard of every dataset for disjoint coverage without coordination.

    Documents are concatenated into a rolling buffer and sliced into
    fixed-length chunks for uniform batch shapes under FSDP.
    """

    def __init__(
        self,
        encoding,
        seq_len: int,
        stage: str,
        rank: int,
        world_size: int,
    ):
        """
        Args:
            encoding    -- tokenizer with .encode(str) -> list[int]
            seq_len     -- context length per sample
            stage       -- "warmup", "main", or "polish"
            rank        -- distributed rank
            world_size  -- total distributed processes
        """
        self.encoding = encoding
        self.seq_len = seq_len
        self.stage = stage
        self.rank = rank
        self.world_size = world_size
        self.mixture = STAGE_MIXTURES[stage]

    def _extract_text(self, sample: dict, text_field: str) -> str:
        """Extract text from a sample, handling different field formats."""
        value = sample.get(text_field, "")
        if isinstance(value, list):
            # Handle conversation-format datasets (e.g., OpenHermes)
            parts = []
            for turn in value:
                if isinstance(turn, dict):
                    parts.append(turn.get("value", turn.get("content", "")))
                elif isinstance(turn, str):
                    parts.append(turn)
            return "\n".join(parts)
        return str(value)

    def __iter__(self):
        """
        Yield (input_ids, target_ids) tensors of length seq_len forever.

        Inputs and targets are shifted by one for next-token prediction.
        Documents are packed into a rolling buffer and sliced into fixed chunks.
        """
        worker = get_worker_info()
        num_workers = worker.num_workers if worker else 1
        worker_id = worker.id if worker else 0

        total_shards = self.world_size * num_workers
        shard_index = self.rank * num_workers + worker_id

        # Build interleaved stream from all datasets in the mixture
        streams = []
        weights = []

        for dataset_id, (config_name, text_field, weight) in self.mixture.items():
            try:
                kwargs = {"split": "train", "streaming": True}
                if config_name is not None:
                    kwargs["name"] = config_name
                ds = load_dataset(dataset_id, **kwargs)
                ds = ds.shard(num_shards=total_shards, index=shard_index)
                streams.append((ds, text_field))
                weights.append(weight)
            except Exception as e:
                # Skip unavailable datasets rather than crashing
                print(f"[WARN] Skipping {dataset_id}: {e}")
                continue

        if not streams:
            raise RuntimeError("No datasets could be loaded!")

        # Normalise weights after potential skips
        total_w = sum(weights)
        weights = [w / total_w for w in weights]

        # Create iterators
        iters = [(iter(ds), field) for ds, field in streams]

        # Round-robin with weighted probability
        import random

        rng = random.Random(42 + shard_index)
        buf = []

        while True:
            # Pick a dataset according to weights
            idx = rng.choices(range(len(iters)), weights=weights, k=1)[0]
            ds_iter, text_field = iters[idx]

            try:
                sample = next(ds_iter)
            except StopIteration:
                # Restart exhausted dataset
                ds, _ = streams[idx]
                iters[idx] = (iter(ds), text_field)
                continue

            text = self._extract_text(sample, text_field)
            if not text.strip():
                continue

            tokens = self.encoding.encode(text)
            buf.extend(tokens)

            while len(buf) >= self.seq_len + 1:
                chunk = buf[: self.seq_len + 1]
                buf = buf[self.seq_len + 1 :]
                yield (
                    torch.tensor(chunk[:-1], dtype=torch.long),
                    torch.tensor(chunk[1:], dtype=torch.long),
                )


# ---------------------------------------------------------------------------
# LR schedule: linear warmup → cosine decay
# ---------------------------------------------------------------------------


def get_lr(step: int, warmup: int, total: int, max_lr: float, min_lr: float) -> float:
    """
    Linear warmup → half-cosine decay to min_lr.

    Args:
        step    -- current global optimizer step (0-indexed)
        warmup  -- warmup steps before cosine decay
        total   -- step at which cosine reaches min_lr
        max_lr  -- peak learning rate
        min_lr  -- floor learning rate

    Returns:
        Learning rate for this step.
    """
    if step < warmup:
        return max_lr * step / max(warmup, 1)
    if step >= total:
        return min_lr
    decay = (step - warmup) / (total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * decay))


# ---------------------------------------------------------------------------
# Checkpointing (atomic save, auto-resume, pruning)
# ---------------------------------------------------------------------------


def _list_ckpts(ckpt_dir: str) -> list[str]:
    """Return checkpoint paths sorted oldest → newest."""
    if not os.path.isdir(ckpt_dir):
        return []
    return sorted(
        os.path.join(ckpt_dir, f)
        for f in os.listdir(ckpt_dir)
        if f.startswith("step_") and f.endswith(".pt")
    )


def save_checkpoint(
    model, optimizer, step, loss, cfg, vocab_size,
    ckpt_dir, ddp, master, keep_last=3, stage="main",
    diagnostics_summary=None,
):
    """
    Gather full state, write atomically, prune old checkpoints.

    Uses temp-file + os.replace so a kill mid-save leaves the previous
    checkpoint intact. Saves training metadata (stage, loss, diagnostics)
    alongside model state for easy inspection.
    """
    if ddp:
        with FSDP.state_dict_type(
            model,
            StateDictType.FULL_STATE_DICT,
            FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
        ):
            model_state = model.state_dict()
            optim_state = FSDP.optim_state_dict(model, optimizer)
    else:
        model_state = model.state_dict()
        optim_state = optimizer.state_dict()

    if not master:
        return

    os.makedirs(ckpt_dir, exist_ok=True)
    final_path = os.path.join(ckpt_dir, f"step_{step:07d}.pt")
    tmp_path = final_path + ".tmp"
    torch.save(
        {
            "step": step,
            "model": model_state,
            "optimizer": optim_state,
            "cfg": cfg,
            "vocab_size": vocab_size,
            "stage": stage,
            "loss": loss,
            "diagnostics": diagnostics_summary,
        },
        tmp_path,
    )
    os.replace(tmp_path, final_path)

    for old in _list_ckpts(ckpt_dir)[:-keep_last]:
        try:
            os.remove(old)
        except OSError:
            pass

    print(f"✅ Checkpoint saved → {final_path}")


def load_checkpoint(model, optimizer, path, ddp):
    """Restore model + optimizer from disk, returning the step to resume at."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    if ddp:
        with FSDP.state_dict_type(
            model,
            StateDictType.FULL_STATE_DICT,
            FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
        ):
            model.load_state_dict(ckpt["model"])
            optim_state = FSDP.optim_state_dict_to_load(
                model=model,
                optim=optimizer,
                optim_state_dict=ckpt["optimizer"],
            )
            optimizer.load_state_dict(optim_state)
    else:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])

    return int(ckpt["step"])


# ---------------------------------------------------------------------------
# Diagnostics helpers
# ---------------------------------------------------------------------------


def format_diagnostics(model) -> dict:
    """
    Extract turbulence and action diagnostics from the last forward pass.

    Returns a dict suitable for logging to wandb or printing.
    """
    diag = model.last_diagnostics
    if diag is None:
        return {}

    result = {"loop/n_iters": diag.n_iters}

    if diag.turbulence_ema:
        last_turb = diag.turbulence_ema[-1]
        result["loop/turbulence_mean"] = float(last_turb.mean())
        result["loop/turbulence_max"] = float(last_turb.max())

    if diag.action_probs:
        last_act = diag.action_probs[-1]  # (B, T, n_classes)
        if last_act.shape[-1] >= 3:
            result["loop/action_continue"] = float(last_act[:, :, 0].mean())
            result["loop/action_halt"] = float(last_act[:, :, 1].mean())
            result["loop/action_request"] = float(last_act[:, :, 2].mean())

    return result


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------


def main():
    """
    End-to-end pretraining with curriculum stages and diagnostics logging.

    Lifecycle:
        1. Init distributed (NCCL) if launched under torchrun
        2. Build tokenizer
        3. Construct OpenMythos from variant config
        4. Wrap in FSDP (multi-GPU) or autocast (single-GPU)
        5. Build AdamW optimizer
        6. Auto-resume from latest checkpoint if available
        7. Stream dataset through grad-accumulation microbatches
        8. Log turbulence, action signals, and loss to wandb/stdout
        9. Checkpoint periodically with atomic writes
    """
    config = get_config()

    # ------------------------------------------------------------------
    # Distributed init
    # ------------------------------------------------------------------
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        dist.init_process_group("nccl")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(device)
    else:
        rank = local_rank = 0
        world_size = 1
        device = "cuda" if torch.cuda.is_available() else "cpu"

    master = rank == 0

    if master:
        print(f"╔══════════════════════════════════════════════╗")
        print(f"║         OpenMythos Training Script           ║")
        print(f"╠══════════════════════════════════════════════╣")
        print(f"║  GPUs: {torch.cuda.device_count():<5}  World size: {world_size:<5}          ║")
        print(f"║  Device: {device:<36} ║")
        print(f"║  Stage: {config['stage']:<37} ║")
        print(f"║  Variant: {config['variant']:<35} ║")
        print(f"╚══════════════════════════════════════════════╝")

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    encoding = MythosTokenizer()
    vocab_size = encoding.vocab_size
    if master:
        print(f"Tokenizer vocab size: {vocab_size:,}")

    # ------------------------------------------------------------------
    # Hyperparameters
    # ------------------------------------------------------------------
    seq_len = config["seq_len"]
    micro_batch = config["micro_batch"]
    target_tokens = config["target_tokens"]
    grad_accum = max(1, 256 // (world_size * micro_batch))
    global_batch_tok = world_size * micro_batch * grad_accum * seq_len
    total_steps = target_tokens // global_batch_tok
    warmup_steps = config["warmup_steps"]
    lr = config["lr"]
    min_lr = lr * config["min_lr_ratio"]

    if master:
        print(f"\n{'='*50}")
        print(f"  seq_len:           {seq_len}")
        print(f"  micro_batch:       {micro_batch}")
        print(f"  grad_accum:        {grad_accum}")
        print(f"  global_batch_tok:  {global_batch_tok:,}")
        print(f"  total_steps:       {total_steps:,}")
        print(f"  target_tokens:     {target_tokens / 1e9:.1f}B")
        print(f"  peak_lr:           {lr}")
        print(f"  warmup_steps:      {warmup_steps}")
        print(f"{'='*50}\n")

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    variant_fn = {"1b": mythos_1b, "3b": mythos_3b}[config["variant"]]
    cfg = variant_fn()
    cfg.vocab_size = vocab_size
    cfg.max_seq_len = seq_len

    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16

    model = OpenMythos(cfg)

    if ddp:
        mp_policy = MixedPrecision(
            param_dtype=amp_dtype,
            reduce_dtype=amp_dtype,
            buffer_dtype=amp_dtype,
        )
        wrap_policy = ModuleWrapPolicy({TransformerBlock, RecurrentBlock})
        model = FSDP(
            model,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=mp_policy,
            auto_wrap_policy=wrap_policy,
            device_id=local_rank,
        )
        amp_ctx = nullcontext()
    else:
        model = model.to(device)
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
            if "cuda" in device
            else nullcontext()
        )

    if master:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {n_params:,}  |  AMP: {amp_dtype}")

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=config["weight_decay"],
        betas=(config["beta1"], config["beta2"]),
        fused=torch.cuda.is_available(),
    )

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------
    start_step = 0
    resume_path = config["resume"]
    if resume_path == "auto":
        existing = _list_ckpts(config["ckpt_dir"])
        if existing:
            resume_path = existing[-1]
        else:
            resume_path = None

    if resume_path and os.path.exists(resume_path):
        if master:
            print(f"Resuming from: {resume_path}")
        start_step = load_checkpoint(model, optimizer, resume_path, ddp)
        if master:
            print(f"✅ Resumed at step {start_step}")

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    dataset = MixedStreamingDataset(
        encoding, seq_len, config["stage"], rank, world_size
    )
    loader = DataLoader(
        dataset,
        batch_size=micro_batch,
        num_workers=config["num_workers"],
        pin_memory=True,
    )

    # ------------------------------------------------------------------
    # Wandb
    # ------------------------------------------------------------------
    if master and config["use_wandb"] and _HAS_WANDB:
        wandb.init(
            project="open-mythos",
            name=f"{config['variant']}_{config['stage']}",
            config={**config, "model_config": asdict(cfg)},
        )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    if master:
        os.makedirs(config["ckpt_dir"], exist_ok=True)
        print(f"\n🚀 Starting training from step {start_step}...\n")

    model.train()
    data_iter = iter(loader)
    t0 = time.perf_counter()
    step = start_step
    running_loss = 0.0

    while step < total_steps:
        cur_lr = get_lr(step, warmup_steps, total_steps, lr, min_lr)
        for g in optimizer.param_groups:
            g["lr"] = cur_lr

        optimizer.zero_grad()
        loss_accum = 0.0

        for micro_step in range(grad_accum):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                x, y = next(data_iter)

            target_device = device if not ddp else f"cuda:{local_rank}"
            x = x.to(target_device, non_blocking=True)
            y = y.to(target_device, non_blocking=True)

            sync = (
                nullcontext()
                if (not ddp or micro_step == grad_accum - 1)
                else model.no_sync()
            )
            with sync, amp_ctx:
                logits = model(x)
                loss = nn.functional.cross_entropy(
                    logits.view(-1, vocab_size), y.view(-1)
                )
                loss = loss / grad_accum

            loss.backward()
            loss_accum += loss.item()

        # Gradient clipping
        if ddp:
            grad_norm = model.clip_grad_norm_(config["grad_clip"])
        else:
            grad_norm = nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=config["grad_clip"]
            )
        optimizer.step()
        step += 1
        running_loss = 0.99 * running_loss + 0.01 * loss_accum if running_loss else loss_accum

        # ----------------------------------------------------------
        # Logging
        # ----------------------------------------------------------
        if master and step % config["log_every"] == 0:
            dt = time.perf_counter() - t0
            tok_per_sec = global_batch_tok * config["log_every"] / dt
            tokens_seen = step * global_batch_tok

            # Get diagnostics from the model
            unwrapped = model.module if ddp else model
            diag_dict = format_diagnostics(unwrapped)
            n_iters = diag_dict.get("loop/n_iters", "?")
            turb = diag_dict.get("loop/turbulence_mean", 0)

            print(
                f"step {step:6d}/{total_steps} │ loss {loss_accum:.4f} "
                f"│ ema {running_loss:.4f} │ gnorm {float(grad_norm):.2f} "
                f"│ lr {cur_lr:.2e} │ {tok_per_sec / 1e6:.2f}M tok/s "
                f"│ {tokens_seen / 1e9:.2f}B seen │ loops {n_iters} "
                f"│ turb {turb:.4f}"
            )

            # Wandb logging
            if config["use_wandb"] and _HAS_WANDB:
                log_dict = {
                    "train/loss": loss_accum,
                    "train/loss_ema": running_loss,
                    "train/grad_norm": float(grad_norm),
                    "train/lr": cur_lr,
                    "train/tokens_seen": tokens_seen,
                    "train/tok_per_sec": tok_per_sec,
                    **diag_dict,
                }
                wandb.log(log_dict, step=step)

            t0 = time.perf_counter()

        # ----------------------------------------------------------
        # Checkpointing
        # ----------------------------------------------------------
        if step % config["ckpt_every"] == 0:
            unwrapped = model.module if ddp else model
            diag_dict = format_diagnostics(unwrapped)
            save_checkpoint(
                model, optimizer, step, loss_accum, cfg, vocab_size,
                config["ckpt_dir"], ddp, master, config["keep_last_ckpts"],
                config["stage"], diag_dict,
            )

    # Final checkpoint
    if step > start_step and step % config["ckpt_every"] != 0:
        save_checkpoint(
            model, optimizer, step, loss_accum, cfg, vocab_size,
            config["ckpt_dir"], ddp, master, config["keep_last_ckpts"],
            config["stage"],
        )

    if ddp:
        dist.barrier()
        dist.destroy_process_group()

    if master:
        print("\n✅ Training complete!")
        if config["use_wandb"] and _HAS_WANDB:
            wandb.finish()


if __name__ == "__main__":
    main()
