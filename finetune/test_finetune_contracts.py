"""Fast CPU contracts for finetuning; no checkpoints, CUDA, or verl required."""

import base64
import contextlib
import copy
import io
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig

from finetune.infer.runtime import AdapterRuntime
from finetune.train import __main__ as cli
from finetune.train import adapters, dataset
from finetune.train import model as train_model
from finetune.train.model import WePMTrainModel

DATA = Path(__file__).parent / "train" / "data"
TARGET = "model.language_model.layers.0.proj"


class TinyLanguage(nn.Module):
    def __init__(self):
        super().__init__()
        layer = nn.Module()
        layer.proj = nn.Linear(4, 4, bias=False)
        self.layers = nn.ModuleList([layer])

    def forward(self, inputs_embeds, position_ids=None, **kwargs):
        return SimpleNamespace(last_hidden_state=self.layers[0].proj(inputs_embeds))


class TinyQwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = PretrainedConfig()
        self.config.model_type = "qwen3_5"
        self.model = nn.Module()
        self.model.language_model = TinyLanguage()
        self.model.visual = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5))
        self.embeddings = nn.Embedding(7, 4)
        self.lm_head = nn.Linear(4, 7, bias=False)
        self.checkpointing = None

    def get_input_embeddings(self):
        return self.embeddings

    def gradient_checkpointing_enable(self, **kwargs):
        self.checkpointing = kwargs

    def forward(self, value):
        return self.model.language_model(inputs_embeds=value).last_hidden_state


class TinyRuntime:
    def __init__(self, model=None):
        self.model = model if model is not None else TinyQwen()
        self.mgvb = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5))
        self.slots = {"embedding": torch.zeros(4), "decision": torch.ones(4)}
        self.head = torch.eye(4)
        self.decision_head = torch.tensor([[1., 0, 0, 0], [0, 1., 0, 0], [100., 100, 100, 100]])
        self.config = {"unimodel_embedding_dim": 4, "unimodel_embedding_mrl_dims": [2, 4]}
        self.decision_config = SimpleNamespace(max_candidates=2)
        self.processor = SimpleNamespace(tokenizer=SimpleNamespace(
            eos_token_id=6, encode=lambda text, **kwargs: [3, 4]))
        self.dtype = torch.float32
        self.device = torch.device("cpu")

    def _prepare_inputs(self, content, task):
        ids = torch.tensor([[0, 1, 2]])
        positions = torch.tensor([[[0, 1, 2]], [[5, 6, 7]], [[8, 9, 10]], [[3, 4, 5]]])
        return ids, self.model.get_input_embeddings()(ids), positions, None

    def generate(self, content, max_new_tokens=64):
        return self.model(content)

    def embed(self, content, dims=None):
        return self.model(content)[..., :dims]

    def decide(self, content, images=()):
        return self.model(content)


def make_adapter(directory, task="generate", strength=0.2, targets=None, model=None):
    peft = adapters.attach_lora(model if model is not None else TinyQwen(), rank=2, targets=targets)
    with torch.no_grad():
        for name, value in peft.named_parameters():
            if "lora_A" in name:
                value.fill_(0.25)
            elif "lora_B" in name:
                value.fill_(strength)
    adapters.export_adapter(peft, directory, task=task, base_model="微型模型")
    return peft


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


class DatasetContracts(unittest.TestCase):
    def test_bundled_aliases_and_canonical_names(self):
        for public, canonical in (("generate", "generation"), ("embed", "embedding"), ("decision", "jev")):
            with self.subTest(task=public):
                expected = dataset.load_jsonl(DATA / f"{public}.jsonl", canonical)
                self.assertEqual(len(expected), 20)
                self.assertEqual(dataset.load_jsonl(DATA / f"{public}.jsonl", public), expected)
                raw = json.loads((DATA / f"{public}.jsonl").read_text(encoding="utf-8").splitlines()[0])
                self.assertEqual(dataset.normalize_record(raw, public, DATA), expected[0])

    def test_content_key_nfkc_and_image_bytes(self):
        self.assertEqual(dataset.content_key(dataset.content("Ａ\u3000 café\n你好", DATA)),
                         dataset.content_key(dataset.content("A café 你好", DATA)))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a.png", "b.png"):
                (root / name).write_bytes(b"same image bytes")
            a = dataset.content([{"type": "image", "path": "a.png"}], root)
            b = dataset.content([{"type": "image", "path": "b.png"}], root)
            self.assertEqual(dataset.content_key(a), dataset.content_key(b))
            (root / "b.png").write_bytes(b"different bytes")
            self.assertNotEqual(dataset.content_key(a), dataset.content_key(b))

    def test_embedding_overlap_and_utf8(self):
        with self.assertRaisesRegex(ValueError, "both positive and negative"):
            dataset.normalize_record({"query": "q", "positives": ["Ａ 你好"], "negatives": ["A\n你好"]}, "embedding", DATA)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "数据.jsonl"
            write_json(path, {"content": "你好 café 🐼", "answer": "世界 résumé"})
            row = dataset.load_jsonl(path, "generation")[0]
            self.assertEqual(row["content"][0]["text"], "你好 café 🐼")
            self.assertEqual(row["answer"], "世界 résumé")

    @staticmethod
    def decision(kind):
        question = {"type": kind, "instructions": "请选择 café"}
        if kind == "choice":
            question["criteria"] = {"a": "甲", "b": "乙"}
        elif kind == "score":
            question["criteria"] = ["低", "高"]
        return {"state": "上下文", "questions": {"q": question}}

    def test_jev_hard_and_soft_all_kinds(self):
        for kind, label, ids in (("choice", "b", ["a", "b"]), ("score", 1, ["0", "1"]), ("noul", True, ["false", "true"])):
            with self.subTest(kind=kind):
                request = self.decision(kind)
                row = dataset.normalize_record({"request": request, "label": label}, "jev", DATA)
                self.assertEqual(row["target"], [0., 1.])
                self.assertEqual(row["kind"], kind)
                self.assertIn("上下文", row["content"][-1]["text"])
                row = dataset.normalize_record({"request": request, "target": dict(zip(ids, [0.3, 0.7]))}, "jev", DATA)
                self.assertEqual(row["target"], [0.3, 0.7])
                for invalid in ({ids[0]: 1.}, dict(zip(ids, [0.2, 0.2])), dict(zip(ids, [True, 0.])), dict(zip(ids, [float("nan"), 0.]))):
                    with self.assertRaises(ValueError):
                        dataset.normalize_record({"request": request, "target": invalid}, "jev", DATA)
        with self.assertRaises(ValueError):
            dataset.normalize_record({"request": self.decision("choice"), "label": "a", "target": {}}, "jev", DATA)

    def test_decision_image_caps_and_wire_images(self):
        request = self.decision("noul")
        image = "data:image/png;base64," + base64.b64encode(b"image").decode("ascii")
        request["images"] = [image] * 8
        row = dataset.normalize_record({"request": request, "label": False}, "jev", DATA)
        self.assertEqual(len(row["content"]), 9)
        self.assertEqual(row["content"][0]["bytes"], b"image")
        request["images"].append(image)
        with self.assertRaises(ValueError):
            dataset.normalize_record({"request": request, "label": False}, "jev", DATA)
        request["images"] = [image]
        local = str(DATA / "images" / "boat_467.png")
        with self.assertRaises(ValueError):
            dataset.normalize_record({"request": request, "images": [local], "label": False}, "jev", DATA)
        with self.assertRaises(ValueError):
            dataset.normalize_record({"request": self.decision("noul"), "images": [local] * 9, "label": False}, "jev", DATA)
        # Eight references exercise the aggregate limit without a large base64 allocation.
        with patch.object(dataset.PROTOCOL, "request_images", return_value=[b"x" * (8 * 1024 * 1024 + 1)] * 8):
            with self.assertRaisesRegex(ValueError, "64 MiB"):
                dataset.normalize_record({"request": self.decision("noul"), "label": False}, "jev", DATA)

    def test_jsonl_errors_have_line_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text('\n{"content": "x"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "bad.jsonl:2"):
                dataset.load_jsonl(path, "generation")
            path.write_text(" \n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty dataset"):
                dataset.load_jsonl(path, "generation")


class AdapterContracts(unittest.TestCase):
    def test_canonical_task(self):
        for alias, canonical in adapters.TASK_ALIASES.items():
            self.assertEqual(adapters.canonical_task(alias), canonical)
        for value in (None, [], "", "other"):
            with self.assertRaises(ValueError):
                adapters.canonical_task(value)

    def test_language_scope_and_freezing(self):
        model = TinyQwen()
        self.assertEqual(adapters.target_modules(model), [TARGET])
        for patterns in ([], "*", ["model.visual.*"], ["lm_head"], [None]):
            with self.assertRaises(ValueError):
                adapters.target_modules(model, patterns)
        peft = adapters.attach_lora(model, rank=2)
        trainable = [name for name, param in peft.named_parameters() if param.requires_grad]
        self.assertEqual(len(trainable), 2)
        self.assertTrue(all(TARGET in name and "lora_" in name for name in trainable))
        for rank in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                adapters.attach_lora(TinyQwen(), rank=rank)

    def test_export_roundtrip_and_no_base_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "适配器"
            make_adapter(directory)
            self.assertEqual(set(p.name for p in directory.iterdir()), {"adapter_config.json", "adapter_model.safetensors", "wepm_adapter.json"})
            metadata = adapters.adapter_metadata(directory, task="generate")
            self.assertEqual(metadata["base_model"], "微型模型")
            self.assertEqual(metadata["target_modules"], [TARGET])
            self.assertEqual(set(load_file(directory / "adapter_model.safetensors")), {f"base_model.model.{TARGET}.lora_{x}.weight" for x in ("A", "B")})
            self.assertEqual(list(Path(tmp).iterdir()), [directory])

    def test_export_save_failure_is_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "adapter"
            peft = adapters.attach_lora(TinyQwen(), rank=2)
            with patch.object(adapters, "save_file", side_effect=OSError("injected write failure")):
                with self.assertRaisesRegex(OSError, "injected"):
                    adapters.export_adapter(peft, directory, task="embed", base_model="tiny")
            self.assertFalse(os.path.lexists(directory))
            self.assertEqual(list(Path(tmp).iterdir()), [])
            adapters.export_adapter(peft, directory, task="embed", base_model="tiny")

    def test_export_existing_and_dangling_paths_fail_upfront(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, symlink in (("exists", False), ("dangling", True)):
                directory = root / name
                if symlink:
                    directory.symlink_to(root / "missing")
                else:
                    directory.mkdir()
                with self.subTest(name=name), self.assertRaises(FileExistsError):
                    adapters.export_adapter(nn.Linear(1, 1), directory, task="embed", base_model="tiny")

    def test_export_config_and_metadata_failures_are_atomic(self):
        for stage in ("config", "metadata"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp) / "adapter"
                peft = adapters.attach_lora(TinyQwen(), rank=2)
                original_write = Path.write_text

                def write(path, *args, **kwargs):
                    if path.name == "wepm_adapter.json":
                        raise OSError("injected metadata failure")
                    return original_write(path, *args, **kwargs)

                failure = (
                    patch.object(peft.peft_config["default"], "save_pretrained", side_effect=OSError("injected config failure"))
                    if stage == "config" else patch.object(Path, "write_text", write)
                )
                with failure, self.assertRaisesRegex(OSError, "injected"):
                    adapters.export_adapter(peft, directory, task="generate", base_model="tiny")
                self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_export_publish_race_preserves_existing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "adapter"
            peft = adapters.attach_lora(TinyQwen(), rank=2)
            original_save = adapters.save_file

            def competing_writer(*args, **kwargs):
                original_save(*args, **kwargs)
                directory.mkdir()
                (directory / "owner").write_text("other writer", encoding="utf-8")

            with patch.object(adapters, "save_file", side_effect=competing_writer):
                with self.assertRaises(FileExistsError):
                    adapters.export_adapter(peft, directory, task="generate", base_model="tiny")
            self.assertEqual(list(Path(tmp).iterdir()), [directory])
            self.assertEqual((directory / "owner").read_text(encoding="utf-8"), "other writer")
            self.assertEqual([p.name for p in directory.iterdir()], ["owner"])

    def test_metadata_rejects_non_objects(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "adapter"
            make_adapter(directory)
            for value in ([], None, "oops", 2):
                write_json(directory / "wepm_adapter.json", value)
                with self.subTest(value=value), self.assertRaises(ValueError):
                    adapters.adapter_metadata(directory)

    def test_metadata_target_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "adapter"
            make_adapter(directory)
            metadata = json.loads((directory / "wepm_adapter.json").read_text(encoding="utf-8"))
            config = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
            for value in (TARGET, None, [], [""], [None], ["model.visual.proj"], ["lm_head"]):
                with self.subTest(value=value):
                    write_json(directory / "wepm_adapter.json", {**metadata, "target_modules": value})
                    with self.assertRaises(ValueError):
                        adapters.adapter_metadata(directory)
            write_json(directory / "wepm_adapter.json", metadata)
            for value in (TARGET, None, [], [None], [""]):
                with self.subTest(config=value):
                    write_json(directory / "adapter_config.json", {**config, "target_modules": value})
                    with self.assertRaises(ValueError):
                        adapters.adapter_metadata(directory)
            for target in ("model.visual.proj", "mgvb.proj", "embedding_head", "decision_head"):
                write_json(directory / "wepm_adapter.json", {**metadata, "target_modules": [target]})
                write_json(directory / "adapter_config.json", {**config, "target_modules": [target]})
                with self.subTest(non_language=target), self.assertRaises(ValueError):
                    adapters.adapter_metadata(directory)
            write_json(directory / "wepm_adapter.json", metadata)
            for value in ({TARGET}, (TARGET,), [TARGET]):
                with patch.object(adapters.LoraConfig, "from_pretrained", return_value=SimpleNamespace(r=2, peft_type="LORA", target_modules=value, bias="none", modules_to_save=None)):
                    self.assertEqual(adapters.adapter_metadata(directory)["rank"], 2)

    def test_metadata_rejects_unsupported_peft_modifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "adapter"
            make_adapter(directory)
            config_path = directory / "adapter_config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            modifiers = {
                "exclude_modules": [TARGET],
                "layers_to_transform": [0],
                "layer_replication": [[0, 1]],
                "rank_pattern": {TARGET: 1},
                "alpha_pattern": {TARGET: 8},
                "target_parameters": [f"{TARGET}.weight"],
                "use_dora": True,
                "use_rslora": True,
                "use_qalora": True,
                "loftq_config": {"loftq_bits": 4},
            }
            for field, value in modifiers.items():
                with self.subTest(field=field):
                    write_json(config_path, {**config, field: value})
                    with self.assertRaises(ValueError):
                        adapters.adapter_metadata(directory)
            with self.subTest(field="layers_to_transform_int_zero"):
                write_json(config_path, {**config, "layers_to_transform": 0})
                with self.assertRaises(ValueError):
                    adapters.adapter_metadata(directory)

    def test_metadata_allows_only_non_base_mutating_initializers(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "adapter"
            make_adapter(directory)
            config_path = directory / "adapter_config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            for initializer in ("pissa", "pissa_niter_4", "olora", "corda", "eva", "loftq", "orthogonal"):
                with self.subTest(rejected=initializer):
                    write_json(config_path, {**config, "init_lora_weights": initializer})
                    with self.assertRaises(ValueError):
                        adapters.adapter_metadata(directory)
            for initializer in (True, False, "gaussian"):
                with self.subTest(allowed=initializer):
                    write_json(config_path, {**config, "init_lora_weights": initializer})
                    self.assertEqual(adapters.adapter_metadata(directory)["rank"], 2)

    def test_metadata_task_rank_bias_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "adapter"
            make_adapter(directory)
            with self.assertRaisesRegex(ValueError, "task"):
                adapters.adapter_metadata(directory, task="decision")
            config_path = directory / "adapter_config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            for overrides in ({"r": 3}, {"bias": "all"}, {"modules_to_save": ["lm_head"]}):
                write_json(config_path, {**config, **overrides})
                with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                    adapters.adapter_metadata(directory)


class RuntimeContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paths = {}
        for task, strength in (("generate", 0.2), ("embed", 0.4), ("decision", 0.6), ("generation", 0.8)):
            path = self.root / task
            make_adapter(path, task, strength)
            self.paths[task] = path
        self.base = TinyQwen().eval()
        self.runtime = TinyRuntime(self.base)
        self.wrapper = AdapterRuntime(self.runtime)
        self.input = torch.tensor([[[1., 2., 3., 4.]]])
        self.original = self.base(self.input).detach().clone()

    def assert_unmodified_first_failure(self, state, modules, flags):
        self.assertIs(self.runtime.model, self.base)
        self.assertIsNone(self.wrapper.peft)
        self.assertEqual(self.wrapper.adapters, {})
        self.assertEqual(set(self.base.state_dict()), set(state))
        for key, value in state.items():
            self.assertTrue(torch.equal(value, self.base.state_dict()[key]), key)
        self.assertEqual(dict(self.base.named_modules()), modules)
        self.assertEqual([p.requires_grad for p in self.base.parameters()], flags)
        self.assertFalse(hasattr(self.base, "peft_config"))
        self.assertTrue(torch.equal(self.wrapper.generate(self.input), self.original))

    def test_shared_base_switching_and_bitwise_disabled(self):
        outputs = []
        for task, method in (("generate", "generate"), ("embed", "embed"), ("decision", "decide"), ("generation", "generate")):
            self.wrapper.load_adapter(self.paths[task], name=task, task=task)
            output = getattr(self.wrapper, method)(self.input, lora=task)
            self.assertFalse(torch.equal(output, self.original))
            outputs.append(output.detach().clone())
            for base_method in ("generate", "embed", "decide"):
                self.assertTrue(torch.equal(getattr(self.wrapper, base_method)(self.input), self.original))
        self.assertIs(self.runtime.model, self.base)
        self.assertFalse(torch.equal(outputs[0], outputs[-1]))
        self.assertTrue(torch.equal(self.wrapper.generate(self.input, lora="generate"), outputs[0]))
        self.assertFalse(any(p.requires_grad for p in self.base.parameters()))
        with self.assertRaises(ValueError):
            self.wrapper.embed(self.input, lora="generate")
        with self.assertRaises(ValueError):
            self.wrapper.load_adapter(self.paths["generate"], name="generate", task="generate")

    def test_substring_adapter_names_load_with_exact_outputs(self):
        for name in ("e", "a", "weight", "o"):
            with self.subTest(name=name):
                base = TinyQwen().eval()
                wrapper = AdapterRuntime(TinyRuntime(base))
                original = base(self.input).detach().clone()
                expected = {}
                for adapter_name, path in (("good", self.paths["generate"]), (name, self.paths["generation"])):
                    weights = load_file(path / "adapter_model.safetensors")
                    a = weights[f"base_model.model.{TARGET}.lora_A.weight"]
                    b = weights[f"base_model.model.{TARGET}.lora_B.weight"]
                    expected[adapter_name] = original + F.linear(F.linear(self.input, a), b) * 2
                    wrapper.load_adapter(path, name=adapter_name, task="generate")
                    self.assertTrue(torch.equal(wrapper.generate(self.input, lora=adapter_name), expected[adapter_name]))
                    self.assertTrue(torch.equal(wrapper.generate(self.input, lora=None), original))
                self.assertFalse(torch.equal(expected["good"], expected[name]))
                self.assertTrue(torch.equal(wrapper.generate(self.input, lora="good"), expected["good"]))
                self.assertTrue(torch.equal(wrapper.generate(self.input, lora=None), original))

    def test_base_mutating_initializers_rejected_without_changing_any_tensor(self):
        path = self.paths["generation"]
        config_path = path / "adapter_config.json"
        metadata_path = path / "wepm_adapter.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        weights_path = path / "adapter_model.safetensors"
        original_weights = load_file(weights_path)
        key_a = f"base_model.model.{TARGET}.lora_A.weight"
        key_b = f"base_model.model.{TARGET}.lora_B.weight"
        for initializer in ("pissa", "olora"):
            for rank in (2, 5):
                for already_loaded in (False, True):
                    with self.subTest(initializer=initializer, rank=rank, already_loaded=already_loaded):
                        base = TinyQwen().eval()
                        wrapper = AdapterRuntime(TinyRuntime(base))
                        original = wrapper.generate(self.input, lora=None).detach().clone()
                        good = None
                        if already_loaded:
                            wrapper.load_adapter(self.paths["generate"], name="good", task="generate")
                            good = wrapper.generate(self.input, lora="good").detach().clone()
                        before = copy.deepcopy(base.state_dict())
                        target = base.get_submodule(TARGET)
                        linear = target.get_base_layer() if isinstance(target, LoraLayer) else target
                        base_weight = linear.weight.detach().clone()
                        write_json(config_path, {**config, "init_lora_weights": initializer, "r": rank})
                        write_json(metadata_path, {**metadata, "rank": rank})
                        save_file(
                            original_weights if rank == 2 else {
                                key_a: torch.full((rank, 4), 0.25),
                                key_b: torch.full((4, rank), 0.8),
                            },
                            weights_path,
                        )
                        loader = (
                            patch.object(wrapper.peft, "load_adapter", wraps=wrapper.peft.load_adapter)
                            if already_loaded else patch("finetune.infer.runtime.PeftModel.from_pretrained", wraps=PeftModel.from_pretrained)
                        )
                        error = None
                        with loader as load:
                            try:
                                wrapper.load_adapter(path, name="bad", task="generate")
                            except Exception as exc:
                                error = exc
                            self.assertTrue(torch.equal(linear.weight, base_weight), "base weight mutated")
                            self.assertTrue(torch.equal(wrapper.generate(self.input, lora=None), original))
                            if already_loaded:
                                self.assertTrue(torch.equal(wrapper.generate(self.input, lora="good"), good))
                            self.assertEqual(set(base.state_dict()), set(before))
                            for key, value in before.items():
                                self.assertTrue(torch.equal(base.state_dict()[key], value), key)
                            self.assertIsInstance(error, ValueError)
                            load.assert_not_called()
                        self.assertEqual(set(wrapper.adapters), {"good"} if already_loaded else set())

    def test_invalid_names_rejected_before_loading(self):
        for name in (None, "", "  \t", 3, []):
            with self.subTest(name=name), patch("finetune.infer.runtime.PeftModel.from_pretrained") as load:
                with self.assertRaises(ValueError):
                    self.wrapper.load_adapter(self.paths["generate"], name=name, task="generate")
                load.assert_not_called()

    def test_strict_weights_rejected_before_any_peft_mutation(self):
        source = self.paths["generate"]
        weights = load_file(source / "adapter_model.safetensors")
        key_a = f"base_model.model.{TARGET}.lora_A.weight"
        key_b = f"base_model.model.{TARGET}.lora_B.weight"
        variants = {
            "missing": {key_a: weights[key_a]},
            "unexpected": {**weights, "base_model.model.lm_head.weight": torch.ones(7, 4)},
            "shape_a": {**weights, key_a: torch.ones(2, 5)},
            "shape_b": {**weights, key_b: torch.ones(5, 2)},
        }
        for already_loaded in (False, True):
            if already_loaded:
                self.wrapper.load_adapter(self.paths["embed"], name="good", task="embed")
            for kind, state in variants.items():
                with self.subTest(kind=kind, second=already_loaded):
                    save_file(state, source / "adapter_model.safetensors")
                    before = {k: v.clone() for k, v in self.base.state_dict().items()}
                    if already_loaded:
                        target = patch.object(self.wrapper.peft, "load_adapter", side_effect=AssertionError("must prevalidate"))
                    else:
                        target = patch("finetune.infer.runtime.PeftModel.from_pretrained", side_effect=AssertionError("must prevalidate"))
                    with target as load, self.assertRaises(ValueError):
                        self.wrapper.load_adapter(source, name="bad", task="generate")
                    load.assert_not_called()
                    self.assertEqual(set(before), set(self.base.state_dict()))
                    for key, value in before.items():
                        self.assertTrue(torch.equal(value, self.base.state_dict()[key]))
                    self.assertNotIn("bad", self.wrapper.adapters)
            save_file(weights, source / "adapter_model.safetensors")

    def test_unknown_and_non_linear_targets_rejected(self):
        path = self.paths["generate"]
        for target in ("model.language_model.layers.9.proj", "model.language_model.layers.0"):
            metadata = json.loads((path / "wepm_adapter.json").read_text(encoding="utf-8"))
            config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
            write_json(path / "wepm_adapter.json", {**metadata, "target_modules": [target]})
            write_json(path / "adapter_config.json", {**config, "target_modules": [target]})
            save_file({f"base_model.model.{target}.lora_A.weight": torch.ones(2, 4), f"base_model.model.{target}.lora_B.weight": torch.ones(4, 2)}, path / "adapter_model.safetensors")
            with patch("finetune.infer.runtime.PeftModel.from_pretrained") as load:
                with self.assertRaises(ValueError):
                    self.wrapper.load_adapter(path, name="bad", task="generate")
                load.assert_not_called()

    def test_first_load_failure_restores_module_identity_and_flags(self):
        state = copy.deepcopy(self.base.state_dict())
        modules = dict(self.base.named_modules())
        flags = [p.requires_grad for p in self.base.parameters()]
        original_load = PeftModel.from_pretrained

        def fail(*args, **kwargs):
            original_load(*args, **kwargs)
            raise RuntimeError("injected after injection")

        with patch("finetune.infer.runtime.PeftModel.from_pretrained", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                self.wrapper.load_adapter(self.paths["generate"], name="broken", task="generate")
        self.assert_unmodified_first_failure(state, modules, flags)
        self.wrapper.load_adapter(self.paths["generate"], name="retry", task="generate")

    def test_second_load_failure_rolls_back_and_preserves_active_adapter(self):
        self.wrapper.load_adapter(self.paths["generate"], name="good", task="generate")
        expected = self.wrapper.generate(self.input, lora="good").detach().clone()
        peft = self.wrapper.peft
        state = copy.deepcopy(self.base.state_dict())
        original_load = peft.load_adapter

        def fail(*args, **kwargs):
            original_load(*args, **kwargs)
            peft.set_adapter(kwargs["adapter_name"])
            raise RuntimeError("injected partial adapter")

        with patch.object(peft, "load_adapter", side_effect=fail), patch.object(peft, "delete_adapter", wraps=peft.delete_adapter) as delete:
            with self.assertRaisesRegex(RuntimeError, "injected"):
                self.wrapper.load_adapter(self.paths["embed"], name="broken", task="embed")
            delete.assert_called_once_with("broken")
        self.assertEqual(set(peft.peft_config), {"good"})
        self.assertEqual(set(self.wrapper.adapters), {"good"})
        self.assertEqual(peft.active_adapter, "good")
        self.assertIs(self.runtime.model, self.base)
        self.assertEqual(set(state), set(self.base.state_dict()))
        for key, value in state.items():
            self.assertTrue(torch.equal(value, self.base.state_dict()[key]))
        self.assertTrue(torch.equal(self.wrapper.generate(self.input, lora="good"), expected))
        self.assertTrue(torch.equal(self.wrapper.generate(self.input), self.original))
        self.wrapper.load_adapter(self.paths["embed"], name="broken", task="embed")

    def test_returned_incompatible_keys_rejected_and_rolled_back(self):
        self.wrapper.load_adapter(self.paths["generate"], name="good", task="generate")
        load = self.wrapper.peft.load_adapter
        for field in ("missing_keys", "unexpected_keys"):
            def incompatible(*args, **kwargs):
                load(*args, **kwargs)
                result = SimpleNamespace(missing_keys=[], unexpected_keys=[])
                setattr(result, field, [f"base_model.model.{TARGET}.lora_A.bad.weight"])
                return result
            with self.subTest(field=field), patch.object(self.wrapper.peft, "load_adapter", side_effect=incompatible):
                with self.assertRaises(ValueError):
                    self.wrapper.load_adapter(self.paths["embed"], name="bad", task="embed")
                self.assertNotIn("bad", self.wrapper.peft.peft_config)
                self.assertNotIn("bad", self.wrapper.adapters)

    def test_every_target_validated_and_new_target_rollback(self):
        extra = "model.language_model.layers.0.extra"
        source = TinyQwen()
        source.model.language_model.layers[0].extra = nn.Linear(4, 3, bias=False)
        original_extra = nn.Linear(4, 3, bias=False)
        self.base.model.language_model.layers[0].extra = original_extra
        path = self.root / "multiple"
        peft = adapters.attach_lora(source, rank=2)
        adapters.export_adapter(peft, path, task="embed", base_model="tiny")
        weights_path = path / "adapter_model.safetensors"
        weights = load_file(weights_path)
        self.assertEqual(len(weights), 4)
        self.wrapper.load_adapter(self.paths["generate"], name="good", task="generate")
        before = copy.deepcopy(self.base.state_dict())
        missing = f"base_model.model.{extra}.lora_B.weight"
        save_file({key: value for key, value in weights.items() if key != missing}, weights_path)
        with patch.object(self.wrapper.peft, "load_adapter") as load:
            with self.assertRaises(ValueError):
                self.wrapper.load_adapter(path, name="bad", task="embed")
            load.assert_not_called()
        save_file(weights, weights_path)
        original_load = self.wrapper.peft.load_adapter

        def fail(*args, **kwargs):
            original_load(*args, **kwargs)
            self.assertIsInstance(self.base.get_submodule(extra), LoraLayer)
            raise RuntimeError("injected new target failure")

        with patch.object(self.wrapper.peft, "load_adapter", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                self.wrapper.load_adapter(path, name="bad", task="embed")
        self.assertIs(self.base.get_submodule(extra), original_extra)
        self.assertEqual(set(self.base.state_dict()), set(before))
        for key, value in before.items():
            self.assertTrue(torch.equal(value, self.base.state_dict()[key]))
        self.assertEqual(set(self.wrapper.peft.peft_config), {"good"})
        self.wrapper.load_adapter(path, name="retry", task="embed")

    def test_first_load_skipped_target_rolls_back(self):
        extra = "model.language_model.layers.0.extra"
        source = TinyQwen()
        source.model.language_model.layers[0].extra = nn.Linear(4, 4, bias=False)
        self.base.model.language_model.layers[0].extra = nn.Linear(4, 4, bias=False)
        path = self.root / "excluded"
        make_adapter(path, model=source)
        metadata = adapters.adapter_metadata(path)
        config_path = path / "adapter_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        write_json(config_path, {**config, "exclude_modules": [extra]})
        before = copy.deepcopy(self.base.state_dict())
        modules = dict(self.base.named_modules())
        flags = [p.requires_grad for p in self.base.parameters()]
        # Bypass only metadata validation: real PEFT silently skips the declared
        # target, and returns a PeftModel rather than _IncompatibleKeys.
        with (
            patch("finetune.infer.runtime.adapter_metadata", return_value=metadata),
            patch("finetune.infer.runtime.PeftModel.from_pretrained", wraps=PeftModel.from_pretrained) as load,
        ):
            with self.assertRaisesRegex(ValueError, "adapter.*target"):
                self.wrapper.load_adapter(path, name="bad", task="generate")
            load.assert_called_once()
        self.assert_unmodified_first_failure(before, modules, flags)
        write_json(config_path, config)
        self.wrapper.load_adapter(path, name="retry", task="generate")

    def test_live_adapter_tensor_mismatch_rolls_back_on_both_load_paths(self):
        for already_loaded in (False, True):
            for side in ("A", "B"):
                with self.subTest(already_loaded=already_loaded, side=side):
                    base = TinyQwen().eval()
                    wrapper = AdapterRuntime(TinyRuntime(base))
                    original = wrapper.generate(self.input).detach().clone()
                    if already_loaded:
                        wrapper.load_adapter(self.paths["generate"], name="good", task="generate")
                        good = wrapper.generate(self.input, lora="good").detach().clone()
                    before = copy.deepcopy(base.state_dict())
                    load = wrapper.peft.load_adapter if already_loaded else PeftModel.from_pretrained

                    def corrupt(*args, **kwargs):
                        result = load(*args, **kwargs)
                        layer = base.get_submodule(TARGET)
                        with torch.no_grad():
                            getattr(layer, f"lora_{side}")["bad"].weight.add_(1)
                        return result

                    loader = (
                        patch.object(wrapper.peft, "load_adapter", side_effect=corrupt)
                        if already_loaded else patch("finetune.infer.runtime.PeftModel.from_pretrained", side_effect=corrupt)
                    )
                    with loader, self.assertRaisesRegex(ValueError, "adapter.*tensor"):
                        wrapper.load_adapter(self.paths["generation"], name="bad", task="generate")
                    self.assertEqual(set(base.state_dict()), set(before))
                    for key, value in before.items():
                        self.assertTrue(torch.equal(base.state_dict()[key], value), key)
                    self.assertTrue(torch.equal(wrapper.generate(self.input), original))
                    if already_loaded:
                        self.assertEqual(wrapper.peft.active_adapter, "good")
                        self.assertTrue(torch.equal(wrapper.generate(self.input, lora="good"), good))
                    else:
                        self.assertIsNone(wrapper.peft)
                        self.assertFalse(hasattr(base, "peft_config"))

    def test_unexpected_live_target_rolls_back_on_both_load_paths(self):
        path = self.paths["generation"]
        metadata = adapters.adapter_metadata(path)
        config_path = path / "adapter_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        extra = "model.language_model.layers.0.extra"
        for already_loaded in (False, True):
            with self.subTest(already_loaded=already_loaded):
                base = TinyQwen().eval()
                original_extra = nn.Linear(4, 4, bias=False)
                base.model.language_model.layers[0].extra = original_extra
                wrapper = AdapterRuntime(TinyRuntime(base))
                original = wrapper.generate(self.input).detach().clone()
                if already_loaded:
                    wrapper.load_adapter(self.paths["generate"], name="good", task="generate")
                    good = wrapper.generate(self.input, lora="good").detach().clone()
                before = copy.deepcopy(base.state_dict())
                write_json(config_path, {**config, "target_modules": [TARGET, extra]})
                with patch("finetune.infer.runtime.adapter_metadata", return_value=metadata):
                    with self.assertRaises(ValueError):
                        wrapper.load_adapter(path, name="bad", task="generate")
                self.assertIs(base.get_submodule(extra), original_extra)
                self.assertEqual(set(base.state_dict()), set(before))
                for key, value in before.items():
                    self.assertTrue(torch.equal(base.state_dict()[key], value), key)
                self.assertTrue(torch.equal(wrapper.generate(self.input), original))
                if already_loaded:
                    self.assertTrue(torch.equal(wrapper.generate(self.input, lora="good"), good))
                else:
                    self.assertIsNone(wrapper.peft)
                    self.assertFalse(hasattr(base, "peft_config"))

    def test_concurrent_selection_holds_lock_for_entire_request(self):
        for task in ("generate", "generation"):
            self.wrapper.load_adapter(self.paths[task], name=task, task="generate")
        expected = {name: self.wrapper.generate(self.input, lora=name).detach().clone() for name in (None, "generate", "generation")}
        original = self.runtime.generate
        counts = {"active": 0, "max": 0}
        count_lock = threading.Lock()

        def slow(*args, **kwargs):
            with count_lock:
                counts["active"] += 1
                counts["max"] = max(counts["max"], counts["active"])
            try:
                time.sleep(0.001)
                return original(*args, **kwargs)
            finally:
                with count_lock:
                    counts["active"] -= 1

        names = [None, "generate", "generation"] * 10
        with patch.object(self.runtime, "generate", side_effect=slow), ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda name: self.wrapper.generate(self.input, lora=name), names))
        self.assertEqual(counts["max"], 1)
        for name, result in zip(names, results, strict=True):
            self.assertTrue(torch.equal(result, expected[name]))


class CLIContracts(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name) / "output"

    def args(self, task="generate", *extra):
        return cli.parse_args([
            "--task", task,
            "--model", "tiny",
            "--data", str(DATA / "embed.jsonl"),
            "--output", str(self.output),
            *extra,
        ])

    def test_defaults_for_six_aliases(self):
        for alias, canonical in adapters.TASK_ALIASES.items():
            with self.subTest(alias=alias):
                args = self.args(alias)
                self.assertEqual(args.task, canonical)
                self.assertEqual(args.lora_rank, 16)
                self.assertEqual(args.lora_alpha, 32)
                self.assertEqual(args.epochs, 1)
                self.assertEqual(args.batch_size, 1)
                self.assertEqual(args.target_modules, ["model.language_model.layers.*"])
                self.assertIsNone(args.embedding_dims)
                self.assertGreater(args.lr, 0)

    def test_overrides(self):
        for task in adapters.TASK_ALIASES:
            args = self.args(
                task,
                "--lora-rank", "3",
                "--lora-alpha", "9",
                "--lora-dropout", "0.2",
                "--epochs", "2",
                "--lr", "0.01",
                "--batch-size", "4",
                "--gradient-accumulation", "2",
                "--target-modules", TARGET,
                "--embedding-dims", "4,2,4",
                "--no-gradient-checkpointing",
            )
            self.assertEqual((args.lora_rank, args.lora_alpha, args.lora_dropout, args.epochs, args.lr), (3, 9., 0.2, 2, 0.01))
            self.assertEqual((args.batch_size, args.gradient_accumulation), (4, 2))
            self.assertEqual(args.embedding_dims, [4, 2])
            self.assertEqual(args.target_modules, [TARGET])
            self.assertTrue(args.no_gradient_checkpointing)

    def test_argument_bounds(self):
        invalid = [(name, "0") for name in (
            "--lora-rank", "--epochs", "--batch-size", "--gradient-accumulation",
            "--max-length", "--max-steps", "--lr", "--temperature", "--lora-alpha",
        )]
        invalid += [
            ("--lora-dropout", "1"), ("--lora-dropout", "-0.1"),
            ("--warmup-ratio", "1"), ("--lr", "nan"), ("--temperature", "inf"),
            ("--target-modules", ""), ("--embedding-dims", "0"),
            ("--embedding-dims", "a"),
        ]
        for alias in adapters.TASK_ALIASES:
            for flag, value in invalid:
                with self.subTest(task=alias, flag=flag, value=value), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        self.args(alias, flag, value)

    def preflight(self, args, rows, world):
        helper = getattr(cli, "validate_run_preflight", None)
        self.assertIsNotNone(helper, "CLI must expose pure validate_run_preflight(args, rows, world)")
        return helper(args, rows, world)

    def test_preflight_existing_output_including_dangling_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.args()
            args.output = Path(tmp)
            with self.assertRaises(FileExistsError):
                self.preflight(args, [], 1)
            args.output = Path(tmp) / "dangling"
            args.output.symlink_to(Path(tmp) / "absent")
            with self.assertRaises(FileExistsError):
                self.preflight(args, [], 1)

    def test_preflight_embedding_dims(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.args("generate", "--embedding-dims", "2,4")
            args.model = tmp
            args.output = Path(tmp) / "output"
            write_json(Path(tmp) / "config.json", {"unimodel_embedding_mrl_dims": [2, 4]})
            self.preflight(args, [], 1)
            args.embedding_dims = [3]
            with self.assertRaisesRegex(ValueError, "embedding dim"):
                self.preflight(args, [], 1)
            self.assertFalse(args.output.exists())

    def test_preflight_bundled_embedding_tail_microbatch(self):
        args = self.args("embed", "--batch-size", "4")
        rows = dataset.load_jsonl(DATA / "embed.jsonl", "embedding")
        self.assertEqual(len(rows), 20)
        with self.assertRaisesRegex(ValueError, "non-positive candidate.*|.*negative"):
            self.preflight(args, rows, 4)
        args.batch_size = 5
        self.preflight(args, rows, 4)
        args.batch_size = 4
        for row in rows:
            row["negative_keys"] = ["explicit negative"]
        self.preflight(args, rows, 4)

    def test_preflight_max_steps_skips_unreachable_singleton_tail(self):
        args = self.args("embed", "--batch-size", "2", "--max-steps", "1")
        rows = [{"positive_keys": [key], "negative_keys": []} for key in ("a", "b", "c")]
        self.preflight(args, rows, 1)

    def test_preflight_max_steps_reaches_singleton_tail(self):
        args = self.args("embed", "--batch-size", "2", "--max-steps", "2")
        rows = [{"positive_keys": [key], "negative_keys": []} for key in ("a", "b", "c")]
        with self.assertRaisesRegex(ValueError, "epoch 0.*rank 0.*microbatch 1"):
            self.preflight(args, rows, 1)

    def test_preflight_accumulation_reaches_singleton_in_first_step(self):
        args = self.args("embed", "--batch-size", "2", "--gradient-accumulation", "2", "--max-steps", "1")
        rows = [{"positive_keys": [key], "negative_keys": []} for key in ("a", "b", "c")]
        with self.assertRaisesRegex(ValueError, "epoch 0.*rank 0.*microbatch 1"):
            self.preflight(args, rows, 1)

    def test_preflight_checks_each_query_rank_and_epoch(self):
        args = self.args("embed", "--batch-size", "2", "--epochs", "3")
        rows = [{"positive_keys": ["a", "b"], "negative_keys": []}, {"positive_keys": ["b"], "negative_keys": []}]
        with self.assertRaisesRegex(ValueError, "epoch.*rank.*microbatch"):
            self.preflight(args, rows, 1)
        # Epoch zero is valid; a shuffled pair in epoch one shares the only positive.
        rows = [{"positive_keys": [key], "negative_keys": []} for key in ("a", "a", "b", "b")]
        args.seed = 1
        with self.assertRaisesRegex(ValueError, "epoch 1.*rank 0.*microbatch"):
            self.preflight(args, rows, 1)

    def test_preflight_rejects_failure_on_nonzero_rank(self):
        args = self.args("embed", "--batch-size", "2")
        rows = [{"positive_keys": [key], "negative_keys": []} for key in ("b", "c", "a", "c")]
        with self.assertRaisesRegex(ValueError, "epoch 0.*rank 1.*microbatch 0"):
            self.preflight(args, rows, 2)

    def test_run_initialization_failure_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.args()
            args.output = Path(tmp) / "output"
            engine = SimpleNamespace(
                initialize=Mock(side_effect=ValueError("invalid target modules"))
            )
            fake_engine = SimpleNamespace(WePMEngine=Mock(return_value=engine))
            with (
                patch.dict("sys.modules", {"finetune.train.engine": fake_engine}),
                patch.object(cli.dist, "get_rank", return_value=0),
                patch.object(cli.dist, "get_world_size", return_value=1),
                patch.object(cli.dist, "barrier"),
                patch.object(cli, "resolve_model_path", return_value=Path(tmp)),
                patch.object(cli, "load_jsonl", return_value=[{}]),
            ):
                with self.assertRaisesRegex(ValueError, "invalid target"):
                    cli.run(args)
            self.assertFalse(args.output.exists())


class TrainModelContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.runtime = TinyRuntime()
        self.model = WePMTrainModel(self.runtime, rank=2, embedding_dims=[2, 4], temperature=0.7)

    def test_generation_prompt_mask_and_mrope_continuation(self):
        captured = []
        original = self.model._hidden

        def hidden(embeddings, positions):
            captured.append(positions.clone())
            value = original(embeddings, positions)
            value = value.clone()
            value[:, :2] = 1000  # Unsupervised prompt positions cannot affect the loss.
            return value

        row = {"content": "prompt", "answer": "answer"}
        expected = self.model.generation_loss(row)
        with patch.object(self.model, "_hidden", side_effect=hidden):
            actual = self.model.generation_loss(row)
        self.assertTrue(torch.equal(expected, actual))
        positions = captured[0]
        self.assertEqual(positions.shape, (4, 1, 6))
        self.assertEqual(positions[0, 0, 3:].tolist(), [3, 4, 5])
        self.assertEqual(positions[1:, 0, 3:].tolist(), [[11, 12, 13]] * 3)
        ids, emb, pos, _ = self.model._prepare(row["content"], "generate")
        targets = torch.tensor([[3, 4, 6]])
        all_emb = torch.cat([emb, self.runtime.model.get_input_embeddings()(targets)], dim=1)
        logits = self.runtime.model.lm_head(original(all_emb, positions)[:, 2:5]).float()
        self.assertTrue(torch.allclose(actual, F.cross_entropy(logits.reshape(-1, 7), targets.flatten())))
        self.model.max_length = 5
        with self.assertRaisesRegex(ValueError, "max-length"):
            self.model.generation_loss(row)

    def test_embedding_exact_multi_positive_mrl_and_zero_padding_gradients(self):
        vectors = {
            "q1": torch.tensor([1., 2, 3, 4], requires_grad=True),
            "q2": torch.tensor([2., 1, 4, 3], requires_grad=True),
            "a": torch.tensor([3., 1, 2, 1], requires_grad=True),
            "b": torch.tensor([1., 3, 1, 2], requires_grad=True),
            "c": torch.tensor([2., 2, 3, 1], requires_grad=True),
        }
        rows = [
            {"query": "q1", "positives": ["a", "b"], "negatives": ["c"], "positive_keys": ["a", "b"], "negative_keys": ["c"]},
            {"query": "q2", "positives": ["b"], "negatives": ["a"], "positive_keys": ["b"], "negative_keys": ["a"]},
        ]
        padding = []
        calls = []

        def encode(item):
            calls.append(item)
            if len(calls) > 5:
                value = vectors[item].detach().clone().requires_grad_()
                padding.append(value)
                return value
            return vectors[item]

        def max_candidates(size, op):
            size.fill_(5)

        with (
            patch.object(self.model, "encode", side_effect=encode),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "all_reduce", side_effect=max_candidates),
        ):
            actual = self.model.embedding_loss(rows)
        expected_losses = []
        for dim in (2, 4):
            scores = torch.stack([
                F.cosine_similarity(vectors[q][:dim], vectors[d][:dim], dim=0) / 0.7
                for q in ("q1", "q2") for d in ("a", "b", "c")
            ]).reshape(2, 3)
            expected_losses.append((
                torch.logsumexp(scores[0], 0) - torch.logsumexp(scores[0, :2], 0)
                + torch.logsumexp(scores[1], 0) - scores[1, 1]
            ) / 2)
        expected = torch.stack(expected_losses).mean()
        self.assertTrue(torch.allclose(actual, expected, atol=1e-7))
        actual.backward()
        self.assertEqual(len(padding), 2)
        for value in padding:
            self.assertIsNotNone(value.grad)
            self.assertTrue(torch.equal(value.grad, torch.zeros_like(value)))
        self.assertGreater(float(vectors["q1"].grad.abs().sum()), 0)
        self.assertEqual(calls.count("b"), 1)

    def test_embedding_query_needs_non_positive(self):
        rows = [{"query": "q", "positives": ["a"], "negatives": [], "positive_keys": ["a"], "negative_keys": []}]
        with self.assertRaisesRegex(ValueError, "non-positive"):
            self.model.embedding_loss(rows)

    def test_decision_hard_soft_and_padding_row_slicing(self):
        hidden = torch.tensor([[[2., 1, 0, 0]]], requires_grad=True)
        for target in ([1., 0.], [0.25, 0.75]):
            with patch.object(self.model, "_hidden", return_value=hidden):
                actual = self.model.decision_loss({"content": "x", "target": target})
            expected = -(torch.tensor(target) * torch.tensor([2., 1.]).log_softmax(0)).sum()
            self.assertTrue(torch.allclose(actual, expected))
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.model.decision_loss({"content": "x", "target": [1., 0., 0.]})

    def test_train_keeps_frozen_modules_in_eval(self):
        self.model.train(True)
        self.assertTrue(self.model.training)
        self.assertTrue(self.runtime.model.model.language_model.training)
        self.assertFalse(self.runtime.model.model.visual.training)
        self.assertFalse(self.model.mgvb.training)
        self.assertFalse(any(p.requires_grad for p in self.model.mgvb.parameters()))
        self.model.train(False)
        self.assertFalse(self.runtime.model.model.language_model.training)

    def test_from_directory_dtype_supported_and_legacy(self):
        seen = []

        class ModernRuntime(TinyRuntime):
            def __init__(self, directory, *, device, dtype=None):
                seen.append((directory, device, dtype))
                super().__init__()

        class LegacyRuntime(TinyRuntime):
            def __init__(self, directory, *, device):
                seen.append((directory, device))
                super().__init__()

        for runtime_class in (ModernRuntime, LegacyRuntime):
            with self.subTest(runtime=runtime_class.__name__), patch.object(train_model, "UniModelTransformers", runtime_class):
                model = WePMTrainModel.from_directory("tiny", dtype=torch.float32, rank=2)
                self.assertEqual(model.runtime.dtype, torch.float32)
                self.assertEqual(model.runtime.model.checkpointing, {"gradient_checkpointing_kwargs": {"use_reentrant": False}})
                self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
        self.assertEqual(seen, [("tiny", "cpu", torch.float32), ("tiny", "cpu")])


if __name__ == "__main__":
    unittest.main()
