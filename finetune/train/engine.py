"""WePM's native objectives on verl's FSDP2 model/optimizer engine."""

from contextlib import nullcontext
from types import SimpleNamespace

import torch
from peft import set_peft_model_state_dict
from peft.utils.save_and_load import load_peft_weights
from verl.trainer.config import CheckpointConfig
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

from finetune.train.model import WePMTrainModel


class WePMEngine(FSDPEngine):
    def __init__(self, args, total_steps):
        self.args = args
        model_config = SimpleNamespace(
            lora_rank=args.lora_rank,
            use_remove_padding=False,
            enable_gradient_checkpointing=not args.no_gradient_checkpointing,
            enable_activation_offload=False,
        )
        engine_config = FSDPEngineConfig(
            strategy="fsdp2",
            use_torch_compile=False,
            ulysses_sequence_parallel_size=1,
            forward_only=False,
            seed=args.seed,
        )
        optim_config = FSDPOptimizerConfig(
            lr=args.lr,
            total_training_steps=total_steps,
            lr_warmup_steps_ratio=args.warmup_ratio,
            lr_scheduler_type="cosine",
            weight_decay=0.0,
            clip_grad=1.0,
        )
        super().__init__(model_config, engine_config, optim_config, CheckpointConfig())

    def initialize(self):
        # The base engine owns FSDP wrapping, optimizer and scheduling. Checkpoints below
        # contain adapter/optimizer state only, so the frozen 2B/4B base is never re-exported.
        self._build_model_optimizer()

    def _build_module(self):
        model = WePMTrainModel.from_directory(
            self.args.model,
            rank=self.args.lora_rank,
            alpha=self.args.lora_alpha,
            dropout=self.args.lora_dropout,
            target_modules=self.args.target_modules,
            max_length=self.args.max_length,
            temperature=self.args.temperature,
            embedding_dims=self.args.embedding_dims,
            gradient_checkpointing=not self.args.no_gradient_checkpointing,
        )
        if self.args.resume:
            state = load_peft_weights(str(self.args.resume / "adapter"), device="cpu")
            result = set_peft_model_state_dict(model.backbone, state)
            if result.unexpected_keys:
                raise ValueError(
                    f"unexpected resumed adapter keys: {result.unexpected_keys}"
                )
        return model

    def _build_lora_module(self, module):
        # The native WePM wrapper already injected PEFT into its language backbone.
        return module

    def _build_optimizer(self, module):
        from verl.workers.config.optimizer import build_optimizer

        return build_optimizer(
            (p for p in module.parameters() if p.requires_grad), self.optimizer_config
        )

    def forward_step(self, rows, loss_function=None, forward_only=False):
        with torch.no_grad() if forward_only else nullcontext():
            loss = self.module(rows, task=self.args.task)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        return loss, {"loss": float(loss.detach())}

    def forward_backward_batch(self, rows, *, scale=1.0, forward_only=False):
        loss, metrics = self.forward_step(rows, forward_only=forward_only)
        if not forward_only:
            (loss * scale).backward()
        return metrics
