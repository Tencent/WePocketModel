"""Train one WePM task adapter with torchrun and verl FSDP2."""

import argparse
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
    PUBLIC_TASK_NAMES,
    TASK_ALIASES,
    canonical_task,
    export_adapter,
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
        help="positive rank; default 16",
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
        defaults = json.loads(profile.read_text(encoding="utf-8"))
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


def validate_run_preflight(args, rows, world):
    """Check deterministic run failures before model initialization or output writes."""
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    if args.embedding_dims is not None:
        config = json.loads((Path(args.model) / "config.json").read_text(encoding="utf-8"))
        if not set(args.embedding_dims) <= set(config["unimodel_embedding_mrl_dims"]):
            raise ValueError("embedding dimensions must be supported by the checkpoint")
    if args.task != "embedding":
        return
    for rank in range(world):
        sampler = DistributedSampler(
            rows, num_replicas=world, rank=rank, shuffle=True, seed=args.seed
        )
        microbatches = math.ceil(len(sampler) / args.batch_size)
        steps_per_epoch = math.ceil(microbatches / args.gradient_accumulation)
        total_steps = steps_per_epoch * args.epochs
        step_limit = min(args.max_steps or total_steps, total_steps)
        step = 0
        for epoch in range(args.epochs):
            sampler.set_epoch(epoch)
            indices = list(sampler)
            batches = [
                indices[i : i + args.batch_size]
                for i in range(0, len(indices), args.batch_size)
            ]
            for start in range(0, len(batches), args.gradient_accumulation):
                group = batches[start : start + args.gradient_accumulation]
                for offset, batch in enumerate(group):
                    examples = [rows[i] for i in batch]
                    candidates = {
                        key
                        for row in examples
                        for key in row["positive_keys"] + row["negative_keys"]
                    }
                    if any(not candidates.difference(row["positive_keys"]) for row in examples):
                        raise ValueError(
                            f"embedding epoch {epoch} rank {rank} microbatch {start + offset}: "
                            "each query needs a non-positive candidate; add negatives or change batch-size"
                        )
                step += 1
                if step >= step_limit:
                    break
            if step >= step_limit:
                break


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("training requires CUDA")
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
    validate_run_preflight(args, rows, world)
    sampler = DistributedSampler(
        rows, num_replicas=world, rank=rank, shuffle=True, seed=args.seed
    )
    microbatches = math.ceil(len(sampler) / args.batch_size)
    steps_per_epoch = math.ceil(microbatches / args.gradient_accumulation)
    total_steps = steps_per_epoch * args.epochs
    engine = WePMEngine(args, total_steps)
    engine.initialize()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "run_config.json").write_text(
            json.dumps(vars(args), indent=2, default=str) + "\n", encoding="utf-8"
        )
    dist.barrier()
    step = 0
    step_limit = min(args.max_steps or total_steps, total_steps)
    started = time.monotonic()
    engine.module.train()
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        indices = list(sampler)
        batches = [
            indices[i : i + args.batch_size]
            for i in range(0, len(indices), args.batch_size)
        ]
        for start in range(0, len(batches), args.gradient_accumulation):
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
                with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(report) + "\n")
            if step >= step_limit:
                break
        if step >= step_limit:
            break
    export_adapter(
        engine.module.backbone,
        args.output / "adapter",
        task=args.task,
        base_model=args.model,
    )
    dist.barrier()
    if rank == 0:
        print(f"Adapter saved to {args.output / 'adapter'}", flush=True)


if __name__ == "__main__":
    main()
