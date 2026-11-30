"""Train one WePM task adapter with torchrun and verl FSDP2."""

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler

from finetune import _runtime  # noqa: F401

# isort: split

from model_source import resolve_model_path

from finetune.train.adapters import (
    DEFAULT_TARGET_MODULES,
    PUBLIC_TASK_NAMES,
    TASK_ALIASES,
    adapter_metadata,
    canonical_task,
    export_adapter,
    fingerprint,
)
from finetune.train.dataset import load_jsonl


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASK_ALIASES, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        help="task JSON profile; defaults to train/configs/<task>.json",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="public WePM model ID or local complete checkpoint",
    )
    parser.add_argument("--revision", help="pin the Hub model revision")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new run directory; never overwritten",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=None,
        help="positive rank; default 16, or saved rank on resume",
    )
    parser.add_argument(
        "--lora-alpha", type=float, default=None, help="default 2 * rank"
    )
    parser.add_argument("--lora-dropout", type=float, default=None)
    parser.add_argument(
        "--target-modules",
        help="comma-separated language-block module name patterns; overrides the task profile",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--batch-size", type=int, default=1, help="examples per rank and microbatch"
    )
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument(
        "--max-steps",
        type=int,
        help="stop early without changing the full epoch schedule",
    )
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument(
        "--resume",
        type=Path,
        help="completed checkpoint directory from this code; trusted local files only",
    )
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument(
        "--embedding-dims",
        help="comma-separated MRL dimensions; default full checkpoint dimension",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    args = parser.parse_args(argv)
    args.task = canonical_task(args.task)
    profile = (
        args.config
        or Path(__file__).parent / "configs" / f"{PUBLIC_TASK_NAMES[args.task]}.json"
    )
    try:
        defaults = json.loads(profile.read_text())
        keys = {
            "task",
            "lora_rank",
            "lora_alpha",
            "lora_dropout",
            "target_modules",
            "lr",
            "epochs",
        }
        if not isinstance(defaults, dict) or set(defaults) != keys:
            raise ValueError(
                f"config must contain exactly these fields: {', '.join(sorted(keys))}"
            )
        if canonical_task(defaults.pop("task")) != args.task:
            raise ValueError("config task does not match --task")
    except (OSError, ValueError) as exc:
        parser.error(f"{profile}: {exc}")
    if args.lora_rank is None and args.resume:
        args.lora_rank = adapter_metadata(args.resume / "adapter")["rank"]
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if isinstance(args.target_modules, str):
        args.target_modules = [item.strip() for item in args.target_modules.split(",")]
    if (
        not isinstance(args.target_modules, list)
        or not args.target_modules
        or any(not isinstance(item, str) or not item for item in args.target_modules)
    ):
        parser.error("target-modules must be a nonempty list of name patterns")
    for name in (
        "lora_rank",
        "epochs",
        "batch_size",
        "gradient_accumulation",
        "max_length",
        "save_every",
    ):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            parser.error(f"{name.replace('_', '-')} must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    if args.lora_alpha is None:
        args.lora_alpha = 2 * args.lora_rank
    for name in ("lr", "temperature", "lora_alpha", "lora_dropout", "warmup_ratio"):
        value = getattr(args, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            parser.error(f"{name.replace('_', '-')} must be a finite number")
    if min(args.lr, args.temperature, args.lora_alpha) <= 0:
        parser.error("lr, temperature and lora-alpha must be positive")
    if not 0 <= args.lora_dropout < 1 or not 0 <= args.warmup_ratio < 1:
        parser.error("lora-dropout and warmup-ratio must be in [0, 1)")
    if args.embedding_dims is not None:
        try:
            args.embedding_dims = list(
                dict.fromkeys(int(x) for x in args.embedding_dims.split(","))
            )
        except ValueError:
            parser.error("embedding-dims must be comma-separated positive integers")
        if any(x < 1 for x in args.embedding_dims):
            parser.error("embedding-dims must be positive")
    return args


def dataset_digest(rows):
    from common import sha256

    media_hashes = {}

    def canonical(obj):
        if isinstance(obj, bytes):
            return {"sha256": hashlib.sha256(obj).hexdigest()}
        if isinstance(obj, list):
            return [canonical(item) for item in obj]
        if isinstance(obj, dict):
            if obj.get("type") == "image" and "path" in obj:
                path = obj["path"]
                if path not in media_hashes:
                    media_hashes[path] = sha256(Path(path))
                return {"type": "image", "sha256": media_hashes[path]}
            return {key: canonical(value) for key, value in obj.items()}
        return obj

    return hashlib.sha256(
        json.dumps(canonical(rows), sort_keys=True).encode()
    ).hexdigest()


def save_checkpoint(
    engine, output, *, step, epoch, next_batch, run_config, base_fingerprint
):
    path = output / "checkpoints" / f"step-{step:06d}"
    if dist.get_rank() == 0:
        path.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    export_adapter(
        engine.module.backbone,
        path / "adapter",
        task=engine.args.task,
        base_fingerprint=base_fingerprint,
        base_model=engine.args.model,
    )
    # Per-rank sharded optimizer state; resumption requires the same world size.
    state = {
        "optimizer": engine.optimizer.state_dict(),
        "scheduler": engine.lr_scheduler.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
        "python_rng": random.getstate(),
    }
    torch.save(state, path / f"rank-{dist.get_rank()}.pt")
    dist.barrier()
    if dist.get_rank() == 0:
        progress = {
            "step": step,
            "epoch": epoch,
            "next_batch": next_batch,
            "world_size": dist.get_world_size(),
            "run_config": run_config,
        }
        (path / "trainer.json").write_text(json.dumps(progress, indent=2) + "\n")
        (path / "complete.json").write_text('{"complete": true}\n')
    dist.barrier()
    return path


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "training requires CUDA; CPU is supported for inference and unit tests"
        )
    if "LOCAL_RANK" not in os.environ:
        raise RuntimeError(
            "launch with torchrun --standalone --nproc_per_node=1 -m finetune.train ..."
        )
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        run(args)
    finally:
        dist.destroy_process_group()


def run(args):
    from finetune.train.engine import WePMEngine

    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    args.model = str(
        resolve_model_path(
            args.model, revision=args.revision, local_files_only=args.local_files_only
        )
    )
    rows = load_jsonl(args.data, args.task)
    validation = (
        load_jsonl(args.validation_data, args.task) if args.validation_data else None
    )
    base_ids = [fingerprint(args.model) if rank == 0 else None]
    dist.broadcast_object_list(base_ids)
    base_fingerprint = base_ids[0]
    sampler = DistributedSampler(
        rows, num_replicas=world, rank=rank, shuffle=True, seed=args.seed
    )
    microbatches = math.ceil(len(sampler) / args.batch_size)
    steps_per_epoch = math.ceil(microbatches / args.gradient_accumulation)
    total_steps = steps_per_epoch * args.epochs
    run_config = {
        key: getattr(args, key)
        for key in (
            "task",
            "lora_rank",
            "lora_alpha",
            "lora_dropout",
            "target_modules",
            "epochs",
            "batch_size",
            "gradient_accumulation",
            "lr",
            "warmup_ratio",
            "max_length",
            "temperature",
            "embedding_dims",
            "seed",
            "no_gradient_checkpointing",
        )
    }
    run_config.update(
        data_digest=dataset_digest(rows), base_fingerprint=base_fingerprint
    )
    progress = {"step": 0, "epoch": 0, "next_batch": 0}
    if args.resume:
        if not (args.resume / "complete.json").is_file():
            raise ValueError("resume checkpoint is incomplete")
        adapter_metadata(
            args.resume / "adapter", task=args.task, base_fingerprint=base_fingerprint
        )
        progress = json.loads((args.resume / "trainer.json").read_text())
        saved_config = dict(progress["run_config"])
        # Earlier adapters used the same all-language-linear default before task profiles.
        saved_config.setdefault("target_modules", list(DEFAULT_TARGET_MODULES))
        if progress["world_size"] != world or saved_config != run_config:
            raise ValueError(
                "resume requires identical training configuration, data and world size"
            )
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "run_config.json").write_text(
            json.dumps(run_config, indent=2) + "\n"
        )
    dist.barrier()
    engine = WePMEngine(args, total_steps)
    engine.initialize()
    if args.resume:
        # Only load checkpoints created by this training code, never untrusted pickle files.
        state = torch.load(
            args.resume / f"rank-{rank}.pt", map_location="cpu", weights_only=False
        )
        engine.optimizer.load_state_dict(state["optimizer"])
        engine.lr_scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
    step = progress["step"]
    step_limit = min(args.max_steps or total_steps, total_steps)
    if step >= step_limit:
        raise ValueError("resume is already at the requested step limit")
    last_saved = -1
    started = time.monotonic()
    engine.module.train()
    for epoch in range(progress["epoch"], args.epochs):
        sampler.set_epoch(epoch)
        indices = list(sampler)
        batches = [
            indices[i : i + args.batch_size]
            for i in range(0, len(indices), args.batch_size)
        ]
        offset = progress["next_batch"] if epoch == progress["epoch"] else 0
        for start in range(offset, len(batches), args.gradient_accumulation):
            group = batches[start : start + args.gradient_accumulation]
            count = sum(map(len, group))
            engine.optimizer_zero_grad()
            mean_loss = 0.0
            for batch in group:
                weight = len(batch) / count
                metrics = engine.forward_backward_batch(
                    [rows[i] for i in batch], scale=weight
                )
                mean_loss += metrics["loss"] * weight
            grad_norm = engine.optimizer_step()
            if not math.isfinite(grad_norm):
                raise FloatingPointError(
                    "nonfinite gradients; optimizer step was skipped"
                )
            lr = engine.lr_scheduler_step()
            step += 1
            reduced = torch.tensor(mean_loss, device=torch.cuda.current_device())
            dist.all_reduce(reduced)
            report = {
                "step": step,
                "loss": float(reduced) / world,
                "grad_norm": grad_norm,
                "lr": lr,
                "seconds": time.monotonic() - started,
            }
            if rank == 0:
                print(json.dumps(report), flush=True)
                with (args.output / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(report) + "\n")
            next_batch = start + len(group)
            next_epoch = epoch
            if next_batch == len(batches):
                next_epoch, next_batch = epoch + 1, 0
            if step % args.save_every == 0 or step == step_limit:
                save_checkpoint(
                    engine,
                    args.output,
                    step=step,
                    epoch=next_epoch,
                    next_batch=next_batch,
                    run_config=run_config,
                    base_fingerprint=base_fingerprint,
                )
                last_saved = step
            if step >= step_limit:
                break
        if step >= step_limit:
            break
    if validation:
        engine.module.eval()
        # Every rank sees the same validation batches, keeping FSDP collectives aligned.
        loss_sum = 0.0
        for i in range(0, len(validation), args.batch_size):
            batch = validation[i : i + args.batch_size]
            loss_sum += engine.forward_backward_batch(batch, forward_only=True)[
                "loss"
            ] * len(batch)
        if rank == 0:
            (args.output / "validation.json").write_text(
                json.dumps({"loss": loss_sum / len(validation)}) + "\n"
            )
    export_adapter(
        engine.module.backbone,
        args.output / "adapter",
        task=args.task,
        base_fingerprint=base_fingerprint,
        base_model=args.model,
    )
    dist.barrier()
    if rank == 0:
        (args.output / "complete.json").write_text(
            json.dumps({"steps": step, "last_checkpoint": last_saved}) + "\n"
        )
        print(f"Adapter saved to {args.output / 'adapter'}", flush=True)


if __name__ == "__main__":
    main()
