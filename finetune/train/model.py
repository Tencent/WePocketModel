"""Differentiable G/E/J forwards sharing the public WePM input preparation."""

import inspect
from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional as F

from finetune import _runtime  # noqa: F401

# isort: split

from runtime import UniModelTransformers

from finetune.train.adapters import attach_lora


class WePMTrainModel(nn.Module):
    _no_split_modules: ClassVar[list[str]] = ["Qwen3_5DecoderLayer"]

    def __init__(
        self,
        runtime,
        *,
        rank=16,
        alpha=None,
        dropout=0.0,
        target_modules=None,
        max_length=2048,
        temperature=0.05,
        embedding_dims=None,
    ):
        super().__init__()
        self.runtime = runtime
        self.config = runtime.model.config
        self.backbone = attach_lora(
            runtime.model,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            targets=target_modules,
        )
        runtime.model = self.backbone.get_base_model()
        self.mgvb = runtime.mgvb.requires_grad_(False)
        self.register_buffer("embedding_slot", runtime.slots["embedding"])
        self.register_buffer("decision_slot", runtime.slots["decision"])
        self.register_buffer("embedding_head", runtime.head)
        self.register_buffer("decision_head", runtime.decision_head)
        self.max_length = max_length
        self.temperature = temperature
        self.embedding_dims = embedding_dims or [
            runtime.config["unimodel_embedding_dim"]
        ]
        if not set(self.embedding_dims) <= set(
            runtime.config["unimodel_embedding_mrl_dims"]
        ):
            raise ValueError("embedding dimensions must be supported by the checkpoint")

    @classmethod
    def from_directory(
        cls, model_dir, *, dtype=torch.bfloat16, gradient_checkpointing=True, **kwargs
    ):
        # Stage on CPU. verl shards/moves the model; do not allocate a full GPU replica first.
        runtime_kwargs = {"device": "cpu"}
        if "dtype" in inspect.signature(UniModelTransformers.__init__).parameters:
            runtime_kwargs["dtype"] = dtype
        runtime = UniModelTransformers(model_dir, **runtime_kwargs)
        runtime.model.to(dtype=dtype)
        runtime.mgvb.to(dtype=dtype)
        runtime.dtype = dtype
        runtime.slots = {k: v.to(dtype=dtype) for k, v in runtime.slots.items()}
        runtime.head = runtime.head.to(dtype=dtype)
        runtime.decision_head = runtime.decision_head.to(dtype=dtype)
        model = cls(runtime, **kwargs)
        if gradient_checkpointing:
            runtime.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        return model

    def train(self, mode=True):
        super().train(mode)
        self.mgvb.eval()
        self.runtime.model.model.visual.eval()
        return self

    def _prepare(self, content, task):
        runtime = self.runtime
        runtime.device = self.embedding_slot.device
        runtime.slots = {
            "embedding": self.embedding_slot,
            "decision": self.decision_slot,
        }
        runtime.head, runtime.decision_head = self.embedding_head, self.decision_head
        result = runtime._prepare_inputs(content, task=task)
        if result[0].shape[1] > self.max_length:
            raise ValueError(
                "input exceeds max-length; shorten it explicitly (images/slots are never truncated)"
            )
        return result

    def _hidden(self, embeddings, positions):
        return self.runtime.model.model.language_model(
            inputs_embeds=embeddings,
            position_ids=positions,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state

    def generation_loss(self, row):
        ids, embeddings, positions, _ = self._prepare(row["content"], "generate")
        tokenizer = self.runtime.processor.tokenizer
        answer = tokenizer.encode(row["answer"], add_special_tokens=False)
        eos = tokenizer.eos_token_id
        if eos is None:
            raise ValueError("generation training requires tokenizer.eos_token_id")
        if not answer or answer[-1] != eos:
            answer.append(eos)
        if len(answer) + ids.shape[1] > self.max_length:
            raise ValueError("prompt plus answer exceeds max-length")
        targets = torch.tensor([answer], device=embeddings.device)
        answer_embeddings = self.runtime.model.get_input_embeddings()(targets)
        start = int(positions[1:].max()) + 1
        continuation = torch.arange(len(answer), device=embeddings.device).view(
            1, 1, -1
        )
        continuation = continuation.expand(4, 1, -1).clone() + start
        continuation[0] = torch.arange(
            ids.shape[1], ids.shape[1] + len(answer), device=embeddings.device
        )
        hidden = self._hidden(
            torch.cat((embeddings, answer_embeddings), dim=1),
            torch.cat((positions, continuation), dim=-1),
        )
        # The last prompt position predicts the first answer token; never supervise the prompt.
        logits = self.runtime.model.lm_head(hidden[:, ids.shape[1] - 1 : -1]).float()
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
        )

    def encode(self, items):
        _, embeddings, positions, _ = self._prepare(items, "embedding")
        hidden = self._hidden(embeddings, positions)[:, -1]
        return F.linear(hidden, self.embedding_head).float()[0]

    def embedding_loss(self, rows):
        candidates = {}
        for row in rows:
            for key, item in zip(
                row["positive_keys"] + row["negative_keys"],
                row["positives"] + row["negatives"],
                strict=True,
            ):
                candidates.setdefault(key, item)
        keys = list(candidates)
        positive = torch.tensor(
            [[key in row["positive_keys"] for key in keys] for row in rows],
            device=self.embedding_slot.device,
        )
        if positive.all(dim=1).any():
            raise ValueError(
                "each embedding query needs a non-positive candidate; add negatives or increase batch-size"
            )
        queries = torch.stack([self.encode(row["query"]) for row in rows])
        items = list(candidates.values())
        # Different ranks may have different candidate counts. Equalize the number
        # of sharded forwards/backwards; padding participates with exactly zero loss.
        size = torch.tensor(len(items), device=self.embedding_slot.device)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(size, op=torch.distributed.ReduceOp.MAX)
        padded = int(size) - len(items)
        documents = torch.stack(
            [self.encode(item) for item in items + [items[-1]] * padded]
        )
        if padded:
            positive = F.pad(positive, (0, padded), value=False)
        losses = []
        for dim in self.embedding_dims:
            scores = (
                F.normalize(queries[:, :dim], dim=-1)
                @ F.normalize(documents[:, :dim], dim=-1).T
            )
            scores = scores / self.temperature
            if padded:
                scores[:, len(items) :] = -torch.inf
            numerator = scores.masked_fill(~positive, -torch.inf).logsumexp(dim=-1)
            losses.append((scores.logsumexp(dim=-1) - numerator).mean())
        return torch.stack(losses).mean()

    def decision_loss(self, row):
        count = len(row["target"])
        if count > self.runtime.decision_config.max_candidates:
            raise ValueError("candidate count exceeds checkpoint capacity")
        _, embeddings, positions, _ = self._prepare(row["content"], "decision")
        hidden = self._hidden(embeddings, positions)[:, -1]
        logits = F.linear(hidden, self.decision_head).float()[0, :count]
        target = torch.tensor(row["target"], device=logits.device, dtype=logits.dtype)
        return -(target * logits.log_softmax(dim=-1)).sum()

    def forward(self, rows, task):
        if task == "embedding":
            return self.embedding_loss(rows)
        loss_fn = {"generation": self.generation_loss, "jev": self.decision_loss}[task]
        return torch.stack([loss_fn(row) for row in rows]).mean()
