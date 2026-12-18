"""Regression tests for the inference entry points and shared runtime."""

import ctypes
import hashlib
import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import unittest
from contextlib import ExitStack, chdir, contextmanager, redirect_stderr, redirect_stdout
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image
import build_gguf
import infer
import model_source
import runtime as runtime_module
from checkpoint import (
    BUNDLED_RUNTIME, INDEX_NAME, LLAMA_CPP_COMMIT, RELEASE_SCHEMA,
    RUNTIME_FILES, WePMCheckpoint, select_runtime_sources,
)
from common import load_contracts, write_json
from runtime import UniModelTransformers, prepare_content

# GGUF itself is optional. These contracts mock its reader/dequantizer and never
# open weights; exercise the same tests when the optional package is absent.
try:
    import gguf
except ModuleNotFoundError as exc:
    if exc.name != "gguf":
        raise
    gguf = ModuleType("gguf")
    gguf.GGUFReader = Mock()
    gguf.dequantize = Mock()
    with patch.dict(sys.modules, {"gguf": gguf}):
        gguf_runtime = importlib.import_module("gguf_runtime")
else:
    import gguf_runtime

CONTRACTS = load_contracts(BUNDLED_RUNTIME)


def dump(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def checkpoint_fixture(path, *, release=True, weight_map=None):
    dump(path / "config.json", {"unimodel_embedding_mrl_dims": [2, 4]})
    if release:
        dump(path / "export_complete.json", {"schema": RELEASE_SCHEMA})
        for name in (
            "tokenizer.json", "tokenizer_config.json", "processor_config.json",
            "chat_template.jinja", "unimodel_aux.safetensors", "model.safetensors",
        ):
            (path / name).write_bytes(b"test")
    else:
        (path / "model-unimodel.safetensors").write_bytes(b"aux")
        if weight_map is None:
            weight_map = {
                "model.weight": "model-00001.safetensors",
                "unimodel.head": "model-unimodel.safetensors",
            }
    if weight_map is not None:
        dump(path / INDEX_NAME, {"weight_map": weight_map})
        for name in weight_map.values():
            shard = path / name
            shard.parent.mkdir(parents=True, exist_ok=True)
            shard.write_bytes(b"test")
    return path


def decision_request(kind="choice", **extra):
    question = {"type": kind, "instructions": "Choose the best option"}
    if kind == "choice":
        question["criteria"] = {"a": "Alpha", "b": "Beta"}
    elif kind == "score":
        question["criteria"] = ["Low", "High"]
    return {"state": {"visible": 1}, "questions": {"q": question}, **extra}


def tiny_runtime(cls=UniModelTransformers):
    value = object.__new__(cls)
    value.config = {"unimodel_embedding_mrl_dims": [2, 4], "eos_token_id": 2}
    value.device, value.dtype = torch.device("cpu"), torch.float32
    value.processor = Mock()
    value.processor.tokenizer.eos_token_id = None
    value.processor.tokenizer.all_special_ids = [0]
    value.processor.tokenizer.decode.return_value = "result"
    value._prepare_inputs = Mock(return_value=(
        torch.tensor([[1, 1]]), torch.ones(1, 2, 4),
        torch.arange(2).view(1, 1, 2).expand(4, 1, 2), {"prepared": True},
    ))
    value._last_hidden = Mock(return_value=torch.tensor([[1., 2., 3., 4.]]))
    value.head = torch.eye(4)
    value.contracts = CONTRACTS
    value.decision_config = SimpleNamespace(max_candidates=2)
    value.decision_head = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.], [1e6] * 4])
    value.model = Mock()
    value.model.model.language_model.return_value = SimpleNamespace(
        past_key_values="cache", last_hidden_state=torch.tensor([[[0., 0., 1., 0.]]]),
    )
    value.model.lm_head = torch.nn.Identity()
    if cls is gguf_runtime.UniModelGGUF:
        value.native = Mock(context_size=1024)
        value.native.evaluate.return_value = torch.tensor([0., 0., 1., 0.])
        value._token_embeddings = Mock(return_value=torch.ones(1, 1, 4))
    return value



class OutputTests(unittest.TestCase):
    def test_concurrent_writers_publish_one_complete_result(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            start = Barrier(4)

            def write(index):
                start.wait()
                try:
                    write_json(output, {"writer": index})
                except FileExistsError:
                    return None
                return index

            with ThreadPoolExecutor(max_workers=4) as pool:
                winners = [i for i in pool.map(write, range(4)) if i is not None]
            self.assertEqual(winners, [json.loads(output.read_text())["writer"]])
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_serialization_failure_leaves_destination_available(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            with self.assertRaises(TypeError):
                write_json(output, {"invalid": object()})
            self.assertEqual(list(output.parent.iterdir()), [])
            write_json(output, {"retry": True})
            self.assertTrue(json.loads(output.read_text())["retry"])


class RuntimeSourceTests(unittest.TestCase):
    def test_external_sources_require_opt_in_and_a_complete_directory(self):
        with TemporaryDirectory() as directory:
            model = Path(directory)
            external = model / "runtime_sources"
            external.mkdir()
            with self.assertRaisesRegex(ValueError, "incomplete WePM runtime"):
                select_runtime_sources(model, trust_model_code=True)
            for name in RUNTIME_FILES:
                (external / name).touch()
            self.assertEqual(
                select_runtime_sources(model, trust_model_code=False), BUNDLED_RUNTIME
            )
            self.assertEqual(
                select_runtime_sources(model, trust_model_code=True), external
            )


class GenerationTests(unittest.TestCase):
    def test_generation_stops_on_config_or_tokenizer_eos(self):
        for eos, tokenizer_eos, finish in (
            (2, None, "eos"),
            ([1, 2], 3, "eos"),
            ([1, 3], 2, "eos"),
            (None, 2, "eos"),
            ([1, 3], None, "length"),
        ):
            with self.subTest(eos=eos, tokenizer_eos=tokenizer_eos):
                runtime = object.__new__(UniModelTransformers)
                runtime.config = {"eos_token_id": eos}
                runtime.processor = Mock()
                runtime.processor.tokenizer.eos_token_id = tokenizer_eos
                runtime._prepare_inputs = Mock(
                    return_value=(
                        torch.zeros(1, 1),
                        torch.zeros(1, 1, 3),
                        torch.zeros(4, 1, 1),
                        {},
                    )
                )
                runtime.model = Mock()
                runtime.model.model.language_model.return_value = SimpleNamespace(
                    past_key_values=None,
                    last_hidden_state=torch.tensor([[[0.0, 0.0, 1.0]]]),
                )
                runtime.model.lm_head = torch.nn.Identity()
                result = runtime.generate([], max_new_tokens=1)
                self.assertEqual(result["token_ids"], [2])
                self.assertEqual(result["finish_reason"], finish)


class RuntimeContracts(unittest.TestCase):
    def test_stop_ids_include_nested_config_and_tokenizer_lists(self):
        value = tiny_runtime()
        for text_config in ({"eos_token_id": [4, 5]}, None, []):
            with self.subTest(text_config=text_config):
                value.config.update(eos_token_id=[1, 2], text_config=text_config)
                value.processor.tokenizer.eos_token_id = [2, 3]
                expected = {1, 2, 3, 4, 5} if isinstance(text_config, dict) else {1, 2, 3}
                self.assertEqual(value._stop_token_ids(), expected)
        value.config = {"text_config": {"eos_token_id": 7}}
        value.processor.tokenizer.eos_token_id = None
        self.assertEqual(value._stop_token_ids(), {7})

    def test_embedding_dimensions_fail_before_any_model_work(self):
        for dims in ([], [True], [False], [2.0], ["2"], [None], [3]):
            with self.subTest(dims=dims):
                value = tiny_runtime()
                value.config["unimodel_embedding_mrl_dims"] = [1, 2, 4]
                with self.assertRaises(ValueError):
                    value.embed([], dims=dims)
                value._prepare_inputs.assert_not_called()
                value._last_hidden.assert_not_called()

    def test_embeddings_default_dimensions_and_normalize_each_prefix(self):
        value = tiny_runtime()
        result = value.embed([])
        self.assertEqual(set(result["embeddings"]), {"2", "4"})
        for vector in result["embeddings"].values():
            self.assertAlmostEqual(torch.tensor(vector).norm().item(), 1., places=6)
        self.assertEqual(set(value.embed([], dims=(2,))["embeddings"]), {"2"})
        value._prepare_inputs.assert_called_with([], task="embedding")

    def test_embedding_rejects_zero_requested_prefix_and_nonfinite_values(self):
        for hidden in ([0., 0., 1., 1.], [0., 0., 0., 0.], [float("nan"), 1., 1., 1.], [float("inf"), 1., 1., 1.]):
            with self.subTest(hidden=hidden):
                value = tiny_runtime()
                value._last_hidden.return_value = torch.tensor([hidden])
                with self.assertRaisesRegex(ValueError, "nonfinite or zero embedding"):
                    value.embed([], dims=[2])
        value._last_hidden.return_value = torch.tensor([[0., 0., 1., 1.]])
        self.assertIn("4", value.embed([], dims=[4])["embeddings"])

    def test_generation_token_limit_is_strict_and_precedes_preparation(self):
        for cls in (UniModelTransformers, gguf_runtime.UniModelGGUF):
            for count in (True, False, 1.0, 0, -1, 513, None, "1"):
                with self.subTest(backend=cls.__name__, count=count):
                    value = tiny_runtime(cls)
                    with self.assertRaisesRegex(ValueError, "max_new_tokens"):
                        value.generate([], count)
                    value._prepare_inputs.assert_not_called()
            for count in (1, 512):
                with self.subTest(backend=cls.__name__, count=count):
                    self.assertEqual(tiny_runtime(cls).generate([], count)["finish_reason"], "eos")

    def test_generation_routes_cache_positions_and_rejects_nonfinite_logits(self):
        value = tiny_runtime()
        value.config["eos_token_id"] = None
        result = value.generate([], 2)
        self.assertEqual(result["token_ids"], [2, 2])
        self.assertEqual(result["finish_reason"], "length")
        call = value.model.model.language_model.call_args.kwargs
        self.assertEqual(call["past_key_values"], "cache")
        self.assertEqual(call["position_ids"].flatten().tolist(), [2, 2, 2, 2])
        value.model.lm_head = Mock(return_value=torch.tensor([[[float("nan")]]]))
        with self.assertRaisesRegex(ValueError, "nonfinite generation logits"):
            value.generate([], 1)

    def test_gguf_generation_context_and_decode_routing(self):
        value = tiny_runtime(gguf_runtime.UniModelGGUF)
        value.native.context_size = 2
        with self.assertRaisesRegex(ValueError, "context-size"):
            value.generate([], 1)
        value.native.evaluate.assert_not_called()
        value.native.context_size = 4
        value.config["eos_token_id"] = None
        self.assertEqual(value.generate([], 2)["token_ids"], [2, 2])
        self.assertFalse(value.native.evaluate.call_args.kwargs["reset"])
        self.assertFalse(value.native.evaluate.call_args.kwargs["hidden"])

    def test_decision_excludes_padding_rows_and_routes_the_decision_slot(self):
        value = tiny_runtime()
        result = value.decide(decision_request())
        probabilities = result["answers"]["q"]["probabilities"]
        self.assertEqual(set(probabilities), {"a", "b"})
        self.assertAlmostEqual(sum(probabilities.values()), 1., places=6)
        self.assertGreater(probabilities["b"], probabilities["a"])
        self.assertEqual(value._prepare_inputs.call_args.kwargs, {"task": "decision"})
        self.assertEqual(result["candidate_count"], 2)
        value.decision_head[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite decision logits"):
            value.decide(decision_request())

    def test_decision_limits_local_bytes_before_preparing_inputs(self):
        class OversizedBytes(bytes):
            def __len__(self):
                return 64 * 1024 * 1024 + 1

        for images, wire in (([OversizedBytes(b"x")], []), ([b"x"] * 9, []), ([], [OversizedBytes(b"x")]), ([b"x"], [b"y"])):
            with self.subTest(local_count=len(images), wire_count=len(wire)):
                value = tiny_runtime()
                with patch.object(value.contracts.decision_protocol, "request_images", return_value=wire):
                    with self.assertRaises(ValueError):
                        value.decide(decision_request(), images)
                value._prepare_inputs.assert_not_called()
        value = tiny_runtime()
        value.decision_config.max_candidates = 1
        with self.assertRaisesRegex(ValueError, "candidate count"):
            value.decide(decision_request())
        value._prepare_inputs.assert_not_called()

    def test_decision_local_and_wire_images_preserve_order(self):
        for images, request in (([Path("local.png"), b"local"], decision_request()), ([], decision_request(images=["data:image/png;base64,eA=="]))):
            with self.subTest(images=images):
                value = tiny_runtime()
                value.decide(request, images)
                content = value._prepare_inputs.call_args.args[0]
                self.assertEqual(content[-1]["type"], "text")
                self.assertEqual(content[0]["type"], "image")
                self.assertIn("path" if images else "bytes", content[0])

    def test_image_compaction_checks_grid_and_placeholder_count(self):
        for ids, grid in (([9, 9], [1, 2, 2]), ([9], [1, 3, 2]), ([9], [1, 2, 3])):
            with self.subTest(ids=ids, grid=grid):
                value = tiny_runtime()
                value.config.update(vision_config={"spatial_merge_size": 2}, image_token_id=9)
                value.mgvb = SimpleNamespace(token_budget=1)
                with self.assertRaises(ValueError):
                    value._compact_image_tokens(torch.tensor([ids]), torch.tensor([grid]))

    def test_image_compaction_preserves_text_and_rejects_noncontiguous_spans(self):
        value = tiny_runtime()
        value.config.update(vision_config={"spatial_merge_size": 2}, image_token_id=9)
        value.mgvb = SimpleNamespace(token_budget=1)
        ids, native, compact = value._compact_image_tokens(torch.tensor([[1, 9, 9, 2, 9]]), torch.tensor([[1, 2, 4], [1, 2, 2]]))
        self.assertEqual(ids.tolist(), [[1, 9, 2, 9]])
        self.assertEqual((native, compact), ([2, 1], [1, 1]))
        with self.assertRaisesRegex(ValueError, "non-contiguous"):
            value._compact_image_tokens(torch.tensor([[9, 1, 9]]), torch.tensor([[1, 2, 4]]))

    def test_text_query_ignores_special_tokens_and_appended_slot(self):
        value = tiny_runtime()
        ids = torch.tensor([[0, 1, 2, 0]])
        embeddings = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
        result = value._text_query(ids, embeddings, "embedding")
        self.assertTrue(torch.equal(result, torch.cat([embeddings[0, 1:3].mean(0), embeddings[0, 2]])))
        self.assertIsNone(value._text_query(torch.zeros(1, 2, dtype=torch.long), embeddings[:, :2], None))

    def test_prepare_inputs_appends_only_the_task_slot(self):
        value = tiny_runtime()
        # Remove the per-instance stub to exercise the common implementation.
        del value._prepare_inputs
        value.slot_token_id = 0
        value.slots = {"embedding": torch.full((4,), 9.)}
        value.config.update(vision_config={"spatial_merge_size": 2}, image_token_id=9, video_token_id=8, vision_start_token_id=7)
        value.processor.return_value = {"input_ids": torch.tensor([[0, 1]])}
        value._token_embeddings = lambda ids: torch.zeros(1, ids.shape[1], 4)
        value.get_rope_index = lambda **kw: (torch.zeros(3, 1, kw["input_ids"].shape[1], dtype=torch.long), torch.zeros(1, 1, dtype=torch.long))
        ids, embeddings, positions, metadata = value._prepare_inputs([{"type": "text", "text": "hello"}], task="embedding")
        self.assertEqual(ids.tolist(), [[0, 1, 0]])
        self.assertEqual(embeddings[0, 0].tolist(), [0.] * 4)
        self.assertEqual(embeddings[0, -1].tolist(), [9.] * 4)
        self.assertEqual(positions.shape, (4, 1, 3))
        self.assertEqual(metadata["slot_positions"], [2])
        with self.assertRaisesRegex(ValueError, "unknown task"):
            value._prepare_inputs([], task="unknown")

    def test_prepare_content_accepts_null_path_with_bytes_and_preserves_order(self):
        stream = io.BytesIO()
        Image.new("L", (2, 2)).save(stream, format="PNG")
        items = [{"type": "text", "text": "before"}, {"type": "image", "path": None, "bytes": stream.getvalue()}, {"type": "text", "text": "after"}]
        content, images, kinds = prepare_content(items, lambda image: image.copy())
        self.assertEqual(kinds, ["text", "image", "text"])
        self.assertEqual(images[0].mode, "RGB")
        self.assertIs(content[1]["image"], images[0])

    def test_prepare_content_rejects_ambiguous_image_sources(self):
        with patch.object(runtime_module.Image, "open") as opened:
            with self.assertRaisesRegex(ValueError, "path.*bytes|bytes.*path"):
                prepare_content([{"type": "image", "path": "a.png", "bytes": b"x"}], lambda image: image)
            opened.assert_not_called()
        for content in ([], [None], [{"type": "text", "text": " "}], [{"type": "image"}]):
            with self.subTest(content=content), self.assertRaises(ValueError):
                prepare_content(content, lambda image: image)

    def test_transformers_dtype_defaults_and_override(self):
        checkpoint = Mock(path=Path("model"), config={}, indexed_auxiliary_keys=set())
        checkpoint.backbone_directory.return_value.__enter__ = Mock(return_value=Path("model"))
        checkpoint.backbone_directory.return_value.__exit__ = Mock(return_value=False)
        for device, dtype, expected in (("cpu", None, torch.float32), ("cpu", torch.bfloat16, torch.bfloat16), ("cuda:0", None, torch.bfloat16)):
            with self.subTest(device=device, dtype=dtype), ExitStack() as stack:
                stack.enter_context(patch.object(runtime_module, "WePMCheckpoint", return_value=checkpoint))
                stack.enter_context(patch.object(runtime_module, "resolve_model_path", return_value=Path("model")))
                stack.enter_context(patch.object(runtime_module, "select_runtime_sources"))
                stack.enter_context(patch.object(runtime_module, "load_contracts"))
                stack.enter_context(patch.object(runtime_module, "validate_architecture"))
                stack.enter_context(patch.object(runtime_module, "wait_for_gpu"))
                stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
                load = stack.enter_context(patch.object(runtime_module.Qwen3_5ForConditionalGeneration, "from_pretrained", return_value=(Mock(), {})))
                stack.enter_context(patch.object(runtime_module, "load_file", return_value={}))
                stack.enter_context(patch.object(UniModelTransformers, "_load_task_modules"))
                kwargs = {} if dtype is None else {"dtype": dtype}
                model = UniModelTransformers("model", device=device, min_free_gib=0, **kwargs)
                self.assertIs(model.dtype, expected)
                self.assertIs(load.call_args.kwargs["dtype"], expected)

    def test_transformers_rejects_invalid_dtype(self):
        for dtype in ("bfloat16", True, 1):
            with self.subTest(dtype=dtype), patch.object(runtime_module, "WePMCheckpoint") as checkpoint:
                with self.assertRaisesRegex(ValueError, "dtype"):
                    UniModelTransformers("model", device="cpu", dtype=dtype)
                checkpoint.assert_not_called()


class DecisionContracts(unittest.TestCase):
    def test_request_functions_require_objects(self):
        for function in (CONTRACTS.decision_protocol.request_input, CONTRACTS.decision_protocol.request_images):
            for value in (None, [], "request", 1):
                with self.subTest(function=function.__name__, value=value):
                    with self.assertRaisesRegex(ValueError, "decision request must be an object"):
                        function(value)

    def test_task_slot_numbers_require_strict_integers(self):
        for key, values in (("unimodel_slot_count", (True, 1.0, "1", None, 2)), ("unimodel_slot_readout_index", (False, 0.0, "0", None, 1))):
            for value in values:
                for config in ({key: value}, SimpleNamespace(**{key: value})):
                    with self.subTest(key=key, value=value, config=type(config).__name__):
                        with self.assertRaises(ValueError):
                            CONTRACTS.decision_config.validate_task_slots(config)
        CONTRACTS.decision_config.validate_task_slots({})
        CONTRACTS.decision_config.validate_task_slots({"unimodel_architecture": "task_slots_v1"}, checkpoint=True)
        for config in ({}, {"unimodel_architecture": "legacy"}, {"unimodel_generation_slot_enable": True}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                CONTRACTS.decision_config.validate_task_slots(config, checkpoint=True)

    def test_choice_score_and_noul_request_response_roundtrip(self):
        protocol = CONTRACTS.decision_protocol
        for kind, ids in (("choice", ("a", "b")), ("score", ("0", "1")), ("noul", ("false", "true"))):
            with self.subTest(kind=kind):
                request = decision_request(kind, gold="secret")
                value = protocol.request_input(request)
                text, spans = protocol.render_input(value)
                self.assertEqual(value.ids, ids)
                self.assertNotIn("secret", text)
                self.assertEqual([json.loads(text[a:b]) for a, b in spans], list(value.descriptions))
                answer = protocol.response_from_probabilities(value, [.25, .75])["answers"]["q"]
                self.assertEqual(answer, {"noul": .75} if kind == "noul" else {"probabilities": dict(zip(ids, [.25, .75]))})
        request = decision_request(state=None)
        self.assertEqual(protocol.request_input(request).context, request["questions"]["q"]["instructions"])

    def test_decision_rejects_invalid_questions_and_probabilities(self):
        protocol = CONTRACTS.decision_protocol
        requests = (
            {}, {"state": "x", "questions": {}}, decision_request("unknown"),
            decision_request("choice", questions={"q": {
                "type": "choice", "instructions": "x", "criteria": {"a": "A"},
            }}),
        )
        for request in requests:
            with self.subTest(request=request), self.assertRaises(ValueError):
                protocol.request_input(request)
        value = protocol.request_input(decision_request())
        for probabilities in ([1.], [.2, .2], [True, 0.], [float("nan"), .5], [-.1, 1.1]):
            with self.subTest(probabilities=probabilities), self.assertRaises(ValueError):
                protocol.response_from_probabilities(value, probabilities)

    def test_data_url_images_are_strict_ordered_and_limited(self):
        function = CONTRACTS.decision_protocol.request_images
        self.assertEqual(function({"images": ["data:image/png;base64,eA==", "data:image/jpeg;base64,eQ=="]}), [b"x", b"y"])
        for images in (None, "url", ["data:image/png;base64,eA=="] * 9, [1], ["http://image"], ["data:image/png;base64,!"], ["data:image/png;base64,"]):
            with self.subTest(images=images), self.assertRaises(ValueError):
                function({"images": images})

    def test_decision_config_capacity_and_padded_output_size(self):
        cls = CONTRACTS.decision_config.DecisionConfig
        self.assertEqual(cls.from_config({"unimodel_decision_head_type": "direct"}).output_size, 256)
        self.assertEqual(cls.from_config({"unimodel_decision_max_candidates": 129}).output_size, 256)
        for capacity in (True, 2., None, 1):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                cls.from_config({"unimodel_decision_max_candidates": capacity})


class CheckpointContracts(unittest.TestCase):
    def test_release_and_raw_exports_expose_only_backbone_files(self):
        for release in (True, False):
            with self.subTest(release=release), TemporaryDirectory() as tmp:
                path = checkpoint_fixture(Path(tmp), release=release)
                checkpoint = WePMCheckpoint(path)
                self.assertEqual(checkpoint.is_release, release)
                weights = [checkpoint.auxiliary_path.name, *checkpoint.backbone_shards]
                self.assertEqual(
                    checkpoint.weight_bytes,
                    sum((path / name).stat().st_size for name in weights),
                )
                with checkpoint.backbone_directory() as backbone:
                    self.assertTrue((backbone / "config.json").is_file())
                    if not release:
                        self.assertFalse((backbone / checkpoint.auxiliary_path.name).exists())
                        self.assertEqual(json.loads((backbone / INDEX_NAME).read_text())["weight_map"], checkpoint.backbone_weights)
                if not release:
                    self.assertFalse(backbone.exists())

    def test_manifest_and_index_must_be_json_objects(self):
        for filename in ("export_complete.json", INDEX_NAME):
            for payload in ([], None, "invalid", 1):
                with self.subTest(filename=filename, payload=payload), TemporaryDirectory() as tmp:
                    path = checkpoint_fixture(Path(tmp))
                    dump(path / filename, payload)
                    with self.assertRaises(ValueError):
                        WePMCheckpoint(path)

    def test_raw_export_missing_config_raises_value_error(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "model-unimodel.safetensors").touch()
            with self.assertRaises(ValueError):
                WePMCheckpoint(path)

    def test_raw_export_normalizes_and_deduplicates_equivalent_shards(self):
        with TemporaryDirectory() as tmp:
            path = checkpoint_fixture(Path(tmp), release=False, weight_map={
                "model.a": "./model-00001.safetensors", "model.b": "model-00001.safetensors",
                "unimodel.head": "model-unimodel.safetensors",
            })
            checkpoint = WePMCheckpoint(path)
            self.assertEqual(checkpoint.backbone_shards, ["model-00001.safetensors"])
            self.assertEqual(set(checkpoint.backbone_weights.values()), {"model-00001.safetensors"})
            with checkpoint.backbone_directory() as backbone:
                self.assertTrue((backbone / checkpoint.backbone_shards[0]).is_file())

    def test_checkpoint_rejects_missing_files_and_unsafe_shard_names(self):
        for name in ("../outside.safetensors", "/absolute.safetensors", "model.bin", "unimodel_aux.safetensors", 1):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                path = checkpoint_fixture(Path(tmp))
                dump(path / INDEX_NAME, {"weight_map": {"model.weight": name}})
                with self.assertRaises(ValueError):
                    WePMCheckpoint(path)
        for filename in ("tokenizer.json", "model.safetensors", "unimodel_aux.safetensors"):
            with self.subTest(filename=filename), TemporaryDirectory() as tmp:
                path = checkpoint_fixture(Path(tmp))
                (path / filename).unlink()
                with self.assertRaises(ValueError):
                    WePMCheckpoint(path)

    def test_raw_index_requires_correct_auxiliary_mapping(self):
        for weight_map in ({}, {"model.a": "model.safetensors"}, {"model.a": "model.safetensors", "unimodel.a": "wrong.safetensors"}):
            with self.subTest(weight_map=weight_map), TemporaryDirectory() as tmp:
                path = checkpoint_fixture(Path(tmp), release=False)
                dump(path / INDEX_NAME, {"weight_map": weight_map})
                with self.assertRaises(ValueError):
                    WePMCheckpoint(path)


class ModelSourceContracts(unittest.TestCase):
    def test_local_models_are_offline_and_hub_options_are_forwarded(self):
        with TemporaryDirectory() as tmp, patch("huggingface_hub.snapshot_download") as download:
            path = checkpoint_fixture(Path(tmp))
            self.assertEqual(model_source.resolve_model_path(path), path.resolve())
            download.assert_not_called()
            download.return_value = str(path)
            self.assertEqual(model_source.resolve_model_path("org/model", revision="pin", cache_dir=path / "cache", local_files_only=True), path.resolve())
            download.assert_called_once_with(repo_id="org/model", revision="pin", cache_dir=str(path / "cache"), local_files_only=True)

    def test_broken_relative_symlink_never_reaches_hub(self):
        with TemporaryDirectory() as tmp, patch("huggingface_hub.snapshot_download") as download:
            path = Path(tmp)
            (path / "broken-model").symlink_to(path / "missing")
            with chdir(path):
                with self.assertRaises(FileNotFoundError):
                    model_source.resolve_model_path("broken-model")
            download.assert_not_called()

    def test_missing_local_and_invalid_repo_names_stay_offline(self):
        with TemporaryDirectory() as tmp, patch("huggingface_hub.snapshot_download") as download:
            for model in (Path(tmp) / "missing", str(Path(tmp) / "missing"), "../missing", "a/b/c"):
                with self.subTest(model=model), self.assertRaises((ValueError, FileNotFoundError)):
                    model_source.resolve_model_path(model)
            download.assert_not_called()

    def test_bundle_routes_without_transformers_checkpoint_validation(self):
        with TemporaryDirectory() as tmp, patch.object(model_source, "WePMCheckpoint") as checkpoint:
            path = Path(tmp)
            (path / "bundle.json").touch()
            self.assertEqual(model_source.resolve_model_path(path), path.resolve())
            checkpoint.assert_not_called()


class CLIContracts(unittest.TestCase):
    @contextmanager
    def cli(self, path, *arguments, backend="hf"):
        if backend == "gguf":
            (path / "bundle.json").touch()
        model = tiny_runtime()
        model.config["unimodel_embedding_dim"] = 4
        model.generate = Mock(return_value={"text": "generated"})
        model.embed = Mock(return_value={"embeddings": {}})
        model.decide = Mock(return_value={"answers": {}})
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["infer.py", "--output", str(path / "output.json"), *map(str, arguments)]))
            stack.enter_context(redirect_stderr(io.StringIO()))
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(patch.dict(sys.modules, {"gguf_runtime": gguf_runtime}))
            stack.enter_context(patch.object(sys, "path", sys.path.copy()))
            resolve = stack.enter_context(patch.object(infer, "resolve_model_path", return_value=path))
            hf = stack.enter_context(patch.object(infer, "UniModelTransformers", return_value=model))
            native = stack.enter_context(patch.object(gguf_runtime, "UniModelGGUF", return_value=model))
            interop = stack.enter_context(patch.object(torch, "set_num_interop_threads"))
            stack.enter_context(patch.object(torch, "set_num_threads"))
            stack.enter_context(patch.object(infer.signal, "signal"))
            alarm = stack.enter_context(patch.object(infer.signal, "alarm"))
            write = stack.enter_context(patch.object(infer, "write_json"))
            yield SimpleNamespace(resolve=resolve, hf=hf, native=native, model=model, write=write, interop=interop, alarm=alarm)

    def test_prompt_and_decision_conflicts_fail_before_resolution(self):
        for arguments in (("--prompt", ""), ("--prompt", " \t"), ("--task", "decision", "--decision-json", "unused", "--prompt", "text")):
            with self.subTest(arguments=arguments), TemporaryDirectory() as tmp, self.cli(Path(tmp), *arguments) as calls:
                with self.assertRaises(SystemExit) as raised:
                    infer.main(device="cpu")
                self.assertEqual(raised.exception.code, 2)
                calls.resolve.assert_not_called()
                calls.hf.assert_not_called()
                calls.interop.assert_not_called()

    def test_missing_image_fails_before_resolution(self):
        with TemporaryDirectory() as tmp, self.cli(Path(tmp), "--image", Path(tmp) / "missing.png") as calls:
            with self.assertRaises(FileNotFoundError):
                infer.main(device="cpu")
            calls.resolve.assert_not_called()
            calls.interop.assert_not_called()

    def test_decision_json_preflight_rejects_invalid_objects_and_image_transport(self):
        for request in ([], {}, decision_request(images=["not a data URL"]), decision_request(images=["data:image/png;base64,eA=="] * 9)):
            with self.subTest(request=request), TemporaryDirectory() as tmp:
                path = Path(tmp)
                dump(path / "request.json", request)
                with self.cli(path, "--task", "decision", "--decision-json", path / "request.json") as calls:
                    with self.assertRaises(ValueError):
                        infer.main(device="cpu")
                    calls.resolve.assert_not_called()
                    calls.interop.assert_not_called()

    def test_decision_preflight_checks_exclusivity_local_count_and_wire_bytes(self):
        cases = ((["image.png"], [b"x"]), (["image.png"] * 9, []), ([], [b"x"]))
        class OversizedBytes(bytes):
            def __len__(self):
                return 64 * 1024 * 1024 + 1
        for index, (local, wire) in enumerate(cases):
            with self.subTest(case=index), TemporaryDirectory() as tmp:
                path = Path(tmp)
                (path / "image.png").touch()
                dump(path / "request.json", decision_request())
                args = ["--task", "decision", "--decision-json", path / "request.json"]
                for name in local:
                    args.extend(["--image", path / name])
                protocol = Mock(wraps=CONTRACTS.decision_protocol)
                protocol.request_images.return_value = [OversizedBytes(b"x")] if index == 2 else wire
                contracts = SimpleNamespace(decision_protocol=protocol)
                with (
                    self.cli(path, *args) as calls,
                    patch.object(infer, "load_contracts", return_value=contracts, create=True),
                ):
                    with self.assertRaises(ValueError):
                        infer.main(device="cpu")
                    calls.resolve.assert_not_called()
                    protocol.request_input.assert_called_once()
                    protocol.request_images.assert_called_once()

    def test_embedding_dimension_preflight_uses_config_before_model_load(self):
        for task in ("embed", "both"):
            with self.subTest(task=task), TemporaryDirectory() as tmp:
                path = checkpoint_fixture(Path(tmp))
                with self.cli(path, "--task", task, "--embedding-dim", "3") as calls:
                    with self.assertRaises((ValueError, SystemExit)):
                        infer.main(device="cpu")
                    calls.resolve.assert_called_once()
                    calls.hf.assert_not_called()

    def test_adapter_metadata_is_checked_before_base_model_load(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            metadata = Mock(side_effect=ValueError("adapter task mismatch"))
            module = ModuleType("finetune.train.adapters")
            module.adapter_metadata = metadata
            with self.cli(path, "--lora", path / "adapter") as calls, patch.dict(sys.modules, {"finetune.train.adapters": module}):
                with self.assertRaisesRegex(ValueError, "adapter task mismatch"):
                    infer.main(device="cpu")
                metadata.assert_called_once_with(path / "adapter", task="generation")
                calls.hf.assert_not_called()

    def test_missing_adapter_dependencies_are_clear_before_base_load(self):
        import builtins
        original = builtins.__import__
        def import_without_finetune(name, *args, **kwargs):
            if name.startswith("finetune"):
                raise ModuleNotFoundError("No module named 'peft'", name="peft")
            return original(name, *args, **kwargs)
        with (
            TemporaryDirectory() as tmp,
            self.cli(Path(tmp), "--lora", Path(tmp) / "adapter") as calls,
            patch("builtins.__import__", side_effect=import_without_finetune),
        ):
            with self.assertRaisesRegex((RuntimeError, ValueError), "finetune|peft|dependencies"):
                infer.main(device="cpu")
            calls.hf.assert_not_called()

    def test_repeated_in_process_cpu_calls_tolerate_configured_interop(self):
        with TemporaryDirectory() as tmp, self.cli(Path(tmp)) as calls:
            calls.interop.side_effect = RuntimeError("already configured")
            infer.main(device="cpu")
            calls.model.generate.assert_called_once()
            calls.write.assert_called_once()
            self.assertEqual(calls.alarm.call_args.args, (0,))

    def test_cli_routes_both_tasks_and_embedding_dimensions(self):
        for backend in ("hf", "gguf"):
            with self.subTest(backend=backend), TemporaryDirectory() as tmp:
                path = checkpoint_fixture(Path(tmp))
                with self.cli(path, "--task", "both", "--prompt", "hello", "--embedding-dim", "2", backend=backend) as calls:
                    infer.main(device="cpu")
                    (calls.hf if backend == "hf" else calls.native).assert_called_once()
                    (calls.native if backend == "hf" else calls.hf).assert_not_called()
                    calls.model.generate.assert_called_once_with([{"type": "text", "text": "hello"}], 32)
                    calls.model.embed.assert_called_once_with([{"type": "text", "text": "hello"}], dims=[2])
                    self.assertEqual(set(calls.write.call_args.args[1]), {"generation", "embedding"})

    def test_cli_routes_valid_decision_and_rejects_backend_option_mismatch(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            request = decision_request()
            dump(path / "request.json", request)
            with self.cli(path, "--task", "decision", "--decision-json", path / "request.json") as calls:
                infer.main(device="cpu")
                calls.model.decide.assert_called_once_with(request, [])
        for backend, args in (("hf", ["--gguf-variant", "q4"]), ("gguf", ["--lora", "adapter"])):
            with self.subTest(backend=backend), TemporaryDirectory() as tmp, self.cli(Path(tmp), *args, backend=backend) as calls:
                with self.assertRaises(SystemExit):
                    infer.main(device="cpu")
                calls.hf.assert_not_called()
                calls.native.assert_not_called()

    def test_existing_cli_argument_validation_precedes_download(self):
        cases = (
            ("--threads", "0"), ("--max-new-tokens", "513"), ("--timeout", "0"),
            ("--context-size", "127"), ("--embedding-dim", "0"),
            ("--task", "decision"), ("--lora", "x", "--task", "both"),
            ("--content-json", "unused", "--prompt", "x"),
        )
        for arguments in cases:
            with self.subTest(arguments=arguments), TemporaryDirectory() as tmp, self.cli(Path(tmp), *arguments) as calls:
                with self.assertRaises(SystemExit):
                    infer.main(device="cpu")
                calls.resolve.assert_not_called()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "output.json").touch()
            with self.cli(path) as calls:
                with self.assertRaises(FileExistsError):
                    infer.main(device="cpu")
                calls.resolve.assert_not_called()

    def test_named_adapters_validate_tasks_and_route_each_request(self):
        with TemporaryDirectory() as tmp:
            path = checkpoint_fixture(Path(tmp))
            adapters = ModuleType("finetune.train.adapters")
            adapters.adapter_metadata = Mock()
            adapter_module = ModuleType("finetune.infer.runtime")
            adapted = Mock()
            adapted.generate.return_value = {"text": "adapted"}
            adapted.embed.return_value = {"embeddings": {}}
            adapter_module.AdapterRuntime = Mock(return_value=adapted)
            modules = {
                "finetune.train.adapters": adapters,
                "finetune.infer.runtime": adapter_module,
            }
            with (
                self.cli(path, "--task", "both", "--generation-lora", path / "g",
                         "--embedding-lora", path / "e") as calls,
                patch.dict(sys.modules, modules),
            ):
                order = Mock()
                order.attach_mock(adapters.adapter_metadata, "metadata")
                order.attach_mock(calls.hf, "load")
                infer.main(device="cpu")
                self.assertEqual([call[0] for call in order.mock_calls[:3]], ["metadata", "metadata", "load"])
                self.assertEqual([call.kwargs["task"] for call in adapters.adapter_metadata.call_args_list], ["generation", "embedding"])
                self.assertEqual(adapted.generate.call_args.kwargs["lora"], "generation")
                self.assertEqual(adapted.embed.call_args.kwargs, {"dims": [4], "lora": "embedding"})
                self.assertEqual(adapted.load_adapter.call_count, 2)
                calls.model.generate.assert_not_called()
                calls.model.embed.assert_not_called()

    def test_cli_content_json_routing_and_every_image_is_preflighted(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            image = path / "image.png"
            image.touch()
            dump(path / "content.json", {"content": [{"type": "text", "text": "before"}, {"type": "image", "path": "image.png"}]})
            with self.cli(path, "--content-json", path / "content.json") as calls:
                infer.main(device="cpu")
                self.assertEqual(calls.model.generate.call_args.args[0], [{"type": "text", "text": "before"}, {"type": "image", "path": image.resolve()}])
            with self.cli(path, "--image", image, "--image", path / "missing") as calls:
                with self.assertRaises(FileNotFoundError):
                    infer.main(device="cpu")
                calls.resolve.assert_not_called()
            with self.cli(path) as calls:
                infer.main(device="cpu")
                self.assertEqual(calls.model.generate.call_args.args[0], [{"type": "text", "text": "请用一句话介绍你自己。"}])

    def test_cuda_cli_preflight_and_backend_routing_without_cuda(self):
        for argument in ("nan", "inf", "-1"):
            with self.subTest(argument=argument), TemporaryDirectory() as tmp, self.cli(Path(tmp), "--min-free-gib", argument) as calls:
                with self.assertRaises(SystemExit):
                    infer.main(device="cuda:0")
                calls.resolve.assert_not_called()
        with TemporaryDirectory() as tmp, self.cli(Path(tmp), backend="gguf") as calls:
            with self.assertRaises(SystemExit):
                infer.main(device="cuda:0")
            calls.native.assert_not_called()
        with TemporaryDirectory() as tmp, self.cli(Path(tmp), "--min-free-gib", "0") as calls, patch.object(torch.cuda, "empty_cache") as empty:
            infer.main(device="cuda:0")
            self.assertEqual(calls.hf.call_args.kwargs["device"], torch.device("cuda:0"))
            self.assertEqual(calls.hf.call_args.kwargs["min_free_gib"], 0.)
            calls.interop.assert_not_called()
            empty.assert_called_once()

    def test_load_content_resolves_relative_images_and_preserves_order(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "image.png").touch()
            dump(path / "content.json", {"content": [
                {"type": "text", "text": "before"},
                {"type": "image", "path": "image.png"},
                {"type": "text", "text": "after"},
            ]})
            content = infer.load_content(path / "content.json")
            self.assertEqual([item["type"] for item in content], ["text", "image", "text"])
            self.assertEqual(content[1]["path"], (path / "image.png").resolve())
            invalid = (
                [], {"content": []}, {"content": [None]},
                {"content": [{"type": "text", "text": " "}]},
                {"content": [{"type": "image", "path": "missing"}]},
            )
            for payload in invalid:
                with self.subTest(payload=payload):
                    dump(path / "content.json", payload)
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        infer.load_content(path / "content.json")


class GGUFContracts(unittest.TestCase):
    @staticmethod
    def manifest(path):
        manifest = {
            "format": "wepm-gguf-release-v1", "llama_cpp_commit": LLAMA_CPP_COMMIT,
            "language_variants": {"q4": "language.gguf"},
            "files": {"language.gguf": {"bytes": 4}, "multimodal-BF16.gguf": {"bytes": 4}},
            "asset_sha256": {}, "runtime_source_sha256": {},
        }
        for name in manifest["files"]:
            (path / name).write_bytes(b"test")
        dump(path / "bundle.json", manifest)
        return manifest

    def test_manifest_rejects_unsafe_weight_and_asset_names(self):
        for table in ("language_variants", "asset_sha256", "runtime_source_sha256"):
            for name in (None, 7, ".", "..", "../bad", "/bad", "sub/file"):
                with self.subTest(table=table, name=name), TemporaryDirectory() as tmp:
                    path = Path(tmp)
                    manifest = self.manifest(path)
                    if table == "language_variants":
                        manifest[table]["q4"] = name
                        dump(path / "bundle.json", manifest)
                    else:
                        # JSON object keys are strings; patch the decoded table to
                        # also exercise explicit non-string validation at this boundary.
                        manifest[table] = {name: "hash"}
                    with patch.object(gguf_runtime.json, "loads", return_value=manifest):
                        with self.assertRaises(ValueError):
                            gguf_runtime.UniModelGGUF(path)

    def test_manifest_missing_assets_raise_value_error(self):
        for table in ("asset_sha256", "runtime_source_sha256"):
            with self.subTest(table=table), TemporaryDirectory() as tmp:
                path = Path(tmp)
                manifest = self.manifest(path)
                manifest[table]["missing.py"] = "hash"
                dump(path / "bundle.json", manifest)
                with self.assertRaisesRegex(ValueError, "integrity"):
                    gguf_runtime.UniModelGGUF(path)

    def test_manifest_checks_revision_weight_size_and_asset_hash_before_native_load(self):
        for broken in ("revision", "size", "hash", "variant"):
            with self.subTest(broken=broken), TemporaryDirectory() as tmp:
                path = Path(tmp)
                manifest = self.manifest(path)
                if broken == "revision":
                    manifest["llama_cpp_commit"] = "wrong"
                elif broken == "size":
                    manifest["files"]["language.gguf"]["bytes"] = 5
                elif broken == "variant":
                    manifest["language_variants"] = {}
                else:
                    (path / "config.json").write_text("{}")
                    manifest["asset_sha256"]["config.json"] = "wrong"
                dump(path / "bundle.json", manifest)
                with patch.object(gguf_runtime, "NativeText") as native:
                    with self.assertRaises(ValueError):
                        gguf_runtime.UniModelGGUF(path)
                    native.assert_not_called()

    def test_manifest_validates_assets_and_expands_home_before_loading(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifest = self.manifest(path)
            (path / "config.json").write_text("{}")
            manifest["asset_sha256"]["config.json"] = hashlib.sha256(b"{}").hexdigest()
            dump(path / "bundle.json", manifest)
            with (
                patch.dict(os.environ, {"HOME": str(path)}),
                patch.object(gguf_runtime, "library_path",
                             side_effect=RuntimeError("validated assets")) as library,
            ):
                with self.assertRaisesRegex(RuntimeError, "validated assets"):
                    gguf_runtime.UniModelGGUF("~/")
                library.assert_called_once()

    def test_gguf_initialization_routes_modules_and_closes_dimension_mismatch(self):
        for mismatch in (False, True):
            with self.subTest(mismatch=mismatch), TemporaryDirectory() as tmp, ExitStack() as stack:
                path = Path(tmp)
                self.manifest(path)
                dump(path / "config.json", {"text_config": {"hidden_size": 4, "vocab_size": 5}})
                stack.enter_context(patch.object(gguf_runtime, "library_path", return_value=path / "library"))
                stack.enter_context(patch.object(gguf_runtime, "validate_architecture"))
                language = Mock()
                aux = SimpleNamespace(tensors={})
                stores = stack.enter_context(patch.object(gguf_runtime, "TensorStore", side_effect=[language, aux]))
                stack.enter_context(patch.object(gguf_runtime.AutoConfig, "from_pretrained", return_value=SimpleNamespace(vision_config=SimpleNamespace())))
                vision = Mock()
                vision.float.return_value = vision
                vision.eval.return_value = vision
                stack.enter_context(patch.object(gguf_runtime, "Qwen3_5VisionModel", return_value=vision))
                tasks = stack.enter_context(patch.object(gguf_runtime.UniModelGGUF, "_load_task_modules"))
                native = Mock(width=3 if mismatch else 4, vocabulary=5)
                native.evaluate.return_value = torch.arange(4, dtype=torch.float32)
                load = stack.enter_context(patch.object(gguf_runtime, "NativeText", return_value=native))
                if mismatch:
                    with self.assertRaisesRegex(ValueError, "dimensions differ"):
                        gguf_runtime.UniModelGGUF(path, context_size=128, threads=1)
                    native.close.assert_called_once()
                else:
                    model = gguf_runtime.UniModelGGUF(path, context_size=128, threads=1)
                    self.assertEqual(model.dtype, torch.float32)
                    self.assertEqual(model.device, torch.device("cpu"))
                    self.assertEqual(stores.call_args_list[0].args[0], path.resolve() / "language.gguf")
                    load.assert_called_once_with(path.resolve() / "language.gguf", path / "library", 128, 1)
                    tasks.assert_called_once_with(BUNDLED_RUNTIME, {})
                    self.assertEqual(model._last_hidden(torch.zeros(1, 1, 4), torch.zeros(4, 1, 1)).shape, (1, 4))
                    self.assertEqual(native.evaluate.call_args.kwargs, {"reset": True, "hidden": True})
                    model.close()
                    native.close.assert_called_once()

    def test_library_path_supplied_environment_and_platform_defaults(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            path = Path(tmp)
            supplied = path / "custom.so"
            supplied.touch()
            self.assertEqual(gguf_runtime.library_path("pin", supplied), supplied.resolve())
            with patch.dict(os.environ, {"WEPM_GGUF_LIBRARY": str(supplied)}):
                self.assertEqual(gguf_runtime.library_path("pin"), supplied.resolve())
            for system, name in (("Darwin", "libwepm_gguf.dylib"), ("Linux", "libwepm_gguf.so")):
                default = path / ".cache/wepm-gguf/pin/native-build/bin" / name
                default.parent.mkdir(parents=True, exist_ok=True)
                default.touch()
                with patch.object(Path, "home", return_value=path), patch.object(gguf_runtime.platform, "system", return_value=system):
                    self.assertEqual(gguf_runtime.library_path("pin"), default)
            with self.assertRaisesRegex(FileNotFoundError, "build_gguf"):
                gguf_runtime.library_path("pin", path / "missing")

    def test_tensor_store_shapes_copies_and_unique_embedding_rows(self):
        rows = np.arange(12, dtype=np.float32).reshape(3, 4)
        tensor = SimpleNamespace(name="token_embd.weight", shape=[4, 3], data=rows, tensor_type="fake")
        reader = SimpleNamespace(tensors=[tensor], fields={"unimodel.tensor_shapes": SimpleNamespace(contents=lambda: '{"token_embd.weight": [3, 4]}')})
        with patch.object(gguf, "GGUFReader", return_value=reader), patch.object(gguf, "dequantize", side_effect=lambda data, kind: data) as decode:
            store = gguf_runtime.TensorStore("unused.gguf")
            whole = store.tensor("token_embd.weight")
            self.assertEqual(whole.shape, (3, 4))
            whole[0, 0] = -1
            self.assertEqual(rows[0, 0], 0)
            result = store.embedding(torch.tensor([[2, 0, 2]]))
            self.assertEqual(result.tolist(), rows[[2, 0, 2]][None].tolist())
            self.assertEqual(decode.call_args.args[0].shape, (2, 4))
            for ids in ([-1], [3]):
                with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "vocabulary"):
                    store.embedding(torch.tensor([ids]))

    @staticmethod
    def native_api():
        api = Mock()
        api.wepm_abi_version.return_value = 1
        api.wepm_load.return_value = 1
        api.wepm_width.return_value = 2
        api.wepm_vocabulary.return_value = 3
        api.wepm_error.return_value = b"native failure"
        api.wepm_eval.return_value = 0
        return api

    def test_native_text_abi_load_failure_and_idempotent_close(self):
        for failure in ("abi", "load"):
            api = self.native_api()
            if failure == "abi":
                api.wepm_abi_version.return_value = 2
            else:
                api.wepm_load.return_value = None
            with self.subTest(failure=failure), patch.object(gguf_runtime.ctypes, "CDLL", return_value=api):
                with self.assertRaisesRegex((ValueError, RuntimeError), "ABI|native failure"):
                    gguf_runtime.NativeText("weights", "library", 128, 1)
        api = self.native_api()
        with patch.object(gguf_runtime.ctypes, "CDLL", return_value=api):
            native = gguf_runtime.NativeText("weights", "library", 128, 1)
            native.close()
            native.close()
            api.wepm_free.assert_called_once_with(1)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                native.evaluate(torch.ones(1, 1, 2), torch.zeros(4, 1, 1), reset=True, hidden=True)

    def test_native_text_contiguous_fp32_and_position_axis_mapping(self):
        api = self.native_api()
        captured = {}
        def evaluate(handle, embeddings, positions, count, reset, hidden, output):
            captured["positions"] = np.ctypeslib.as_array(positions, shape=(4 * count,)).copy()
            captured["embeddings"] = np.ctypeslib.as_array(embeddings, shape=(count * 2,)).copy()
            np.ctypeslib.as_array(output, shape=(2 if hidden else 3,))[:] = 1.
            return 0
        api.wepm_eval.side_effect = evaluate
        with patch.object(gguf_runtime.ctypes, "CDLL", return_value=api):
            native = gguf_runtime.NativeText("weights", "library", 128, 1)
            embeddings = torch.arange(8, dtype=torch.bfloat16).reshape(1, 2, 4)[:, :, ::2]
            positions = torch.arange(8).reshape(4, 1, 2)
            result = native.evaluate(embeddings, positions, reset=True, hidden=True)
            self.assertEqual(result.tolist(), [1., 1.])
            self.assertEqual(captured["positions"].tolist(), [0, 1, 4, 5, 6, 7, 2, 3])
            self.assertEqual(captured["embeddings"].tolist(), [0., 2., 4., 6.])
            self.assertEqual(len(native.evaluate(embeddings, positions, reset=False, hidden=False)), 3)
            with self.assertRaises(ValueError):
                native.evaluate(torch.ones(2, 2, 2), positions, reset=True, hidden=True)
            api.wepm_eval.side_effect = lambda *args: -1
            with self.assertRaisesRegex(RuntimeError, "native failure"):
                native.evaluate(embeddings, positions, reset=True, hidden=True)
            def nonfinite(*args):
                np.ctypeslib.as_array(args[-1], shape=(2,))[:] = np.nan
                return 0
            api.wepm_eval.side_effect = nonfinite
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                native.evaluate(embeddings, positions, reset=True, hidden=True)
            native.close()


class BuildContracts(unittest.TestCase):
    @contextmanager
    def cli(self, path, *args, which=None):
        with patch.object(sys, "argv", ["build_gguf.py", "--cache", str(path / "cache"), *map(str, args)]), patch.object(build_gguf.shutil, "which", side_effect=which or (lambda command: "/bin/" + command)), patch.object(build_gguf.subprocess, "run") as run, redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            yield run

    def test_source_archive_marker_works_without_git_and_build_is_pinned(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            source = path / "llama"
            source.mkdir()
            (source / "SOURCE_COMMIT").write_text(LLAMA_CPP_COMMIT)
            self.assertEqual(build_gguf.source_revision(source), LLAMA_CPP_COMMIT)
            with self.cli(path, "--llama-source", source, "--threads", "2", which=lambda command: "/bin/cmake" if command == "cmake" else None) as run:
                build_gguf.main()
                self.assertEqual(run.call_count, 2)
                self.assertIn(f"-DLLAMA_CPP_ROOT={source.resolve()}", run.call_args_list[0].args[0])
                self.assertEqual(run.call_args_list[1].args[0][-2:], ["--parallel", "2"])

    def test_missing_git_is_cleanly_reported_when_fetching_or_inspecting_checkout(self):
        for supplied in (False, True):
            with self.subTest(supplied=supplied), TemporaryDirectory() as tmp:
                path = Path(tmp)
                source = path / "llama"
                source.mkdir()
                args = ["--llama-source", source] if supplied else []
                with self.cli(path, *args, which=lambda command: "/bin/cmake" if command == "cmake" else None) as run, patch.object(build_gguf.subprocess, "check_output", side_effect=FileNotFoundError("git missing")):
                    with self.assertRaises(SystemExit) as raised:
                        build_gguf.main()
                    self.assertEqual(raised.exception.code, 2)
                    run.assert_not_called()

    def test_invalid_or_missing_llama_source_is_an_argument_error(self):
        for error in (FileNotFoundError("missing"), subprocess.CalledProcessError(128, "git")):
            with self.subTest(error=type(error).__name__), TemporaryDirectory() as tmp:
                path = Path(tmp)
                if isinstance(error, subprocess.CalledProcessError):
                    (path / "missing").mkdir()
                with self.cli(path, "--llama-source", path / "missing") as run, patch.object(build_gguf, "source_revision", side_effect=error):
                    with self.assertRaises(SystemExit) as raised:
                        build_gguf.main()
                    self.assertEqual(raised.exception.code, 2)
                    run.assert_not_called()

    def test_fetch_pins_revision_and_reuses_existing_source_without_git(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "llama.cpp"
            def run(command, **kwargs):
                if command[:2] == ["git", "init"]:
                    command[-1].mkdir()
            with patch.object(build_gguf.shutil, "which", return_value="/bin/git"), patch.object(build_gguf.subprocess, "run", side_effect=run) as commands:
                self.assertEqual(build_gguf.fetch_source(source), source)
                self.assertTrue(source.is_dir())
                self.assertEqual(commands.call_count, 3)
                fetch = commands.call_args_list[1].args[0]
                self.assertEqual(fetch[-3:], ["--depth=1", build_gguf.LLAMA_REPOSITORY, LLAMA_CPP_COMMIT])
                self.assertEqual(commands.call_args_list[2].args[0][-1], LLAMA_CPP_COMMIT)
            with patch.object(build_gguf.shutil, "which", return_value=None), patch.object(build_gguf.subprocess, "run") as commands:
                self.assertEqual(build_gguf.fetch_source(source), source)
                commands.assert_not_called()

    def test_wrong_revision_and_missing_cmake_prevent_build(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.cli(path, "--llama-source", path), patch.object(build_gguf, "source_revision", return_value="wrong"):
                with self.assertRaises(SystemExit):
                    build_gguf.main()
            with self.cli(path, which=lambda command: None) as run:
                with self.assertRaises(SystemExit):
                    build_gguf.main()
                run.assert_not_called()


class NativeCppContracts(unittest.TestCase):
    source = Path(__file__).resolve().parent / "native/wepm_gguf.cpp"

    # Compile the real bridge against a tiny deterministic llama API. This tests
    # C++ bounds and batching without a llama checkout or language weights.
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++")
        if not compiler:
            raise unittest.SkipTest("C++ compiler unavailable")
        cls.temporary = TemporaryDirectory(prefix="wepm-native-contracts-")
        cls.addClassCleanup(cls.temporary.cleanup)
        path = Path(cls.temporary.name)
        (path / "llama.h").write_text(r'''
#pragma once
#include <cstdint>
#include <algorithm>
using llama_pos = int32_t;
using llama_seq_id = int32_t;
enum ggml_log_level { GGML_LOG_LEVEL_WARN, GGML_LOG_LEVEL_ERROR };
struct llama_model {};
struct llama_vocab {};
struct llama_context { int batch; float output[3] = {1, 2, 3}; };
struct llama_model_params { int n_gpu_layers; bool load_mtp; };
struct llama_context_params {
    int n_ctx, n_batch, n_ubatch, n_seq_max, n_threads, n_threads_batch;
    int pooling_type, attention_type;
    bool offload_kqv, op_offload, no_perf;
};
struct llama_batch {
    int n_tokens; float * embd; llama_pos * pos; int32_t * n_seq_id;
    llama_seq_id ** seq_id; int8_t * logits;
};
constexpr int LLAMA_POOLING_TYPE_NONE = 0;
constexpr int LLAMA_ATTENTION_TYPE_CAUSAL = 0;
inline int decode_calls = 0;
inline int largest_batch = 0;
inline int model_width = 2;
inline uintptr_t last_embedding = 0;
inline void llama_log_set(void (*)(ggml_log_level, const char *, void *), void *) {}
inline void llama_backend_init() {}
inline llama_model_params llama_model_default_params() { return {}; }
inline llama_context_params llama_context_default_params() { return {}; }
inline llama_model * llama_model_load_from_file(const char *, llama_model_params) { return new llama_model; }
inline int llama_model_n_embd(llama_model *) { return model_width; }
inline const llama_vocab * llama_model_get_vocab(llama_model *) { return nullptr; }
inline int llama_vocab_n_tokens(const llama_vocab *) { return 3; }
inline llama_context * llama_init_from_model(llama_model *, llama_context_params p) { return new llama_context{p.n_batch}; }
inline void llama_free(llama_context * c) { delete c; }
inline void llama_model_free(llama_model * m) { delete m; }
inline void * llama_get_memory(llama_context *) { return nullptr; }
inline void llama_memory_clear(void *, bool) {}
inline void llama_set_causal_attn(llama_context *, bool) {}
inline void llama_set_embeddings(llama_context *, bool) {}
inline int llama_decode(llama_context * c, llama_batch b) {
    ++decode_calls; largest_batch = std::max(largest_batch, b.n_tokens);
    last_embedding = reinterpret_cast<uintptr_t>(b.embd);
    return b.n_tokens > c->batch ? -1 : 0;
}
inline float * llama_get_embeddings_ith(llama_context * c, int) { return c->output; }
inline float * llama_get_logits_ith(llama_context * c, int) { return c->output; }
''')
        wrapper = path / "bridge.cpp"
        wrapper.write_text(
            f'#include {json.dumps(str(cls.source))}\n'
            'extern "C" int test_decode_calls() { return decode_calls; }\n'
            'extern "C" int test_largest_batch() { return largest_batch; }\n'
            'extern "C" void test_reset() { decode_calls = largest_batch = 0; }\n'
            'extern "C" void test_context(void * h, int c) { static_cast<engine *>(h)->context = c; }\n'
            'extern "C" void test_width(int w) { model_width = w; }\n'
            'extern "C" uintptr_t test_last_embedding() { return last_embedding; }\n'
        )
        library = path / ("bridge.dylib" if sys.platform == "darwin" else "bridge.so")
        result = subprocess.run([compiler, "-std=c++17", "-shared", "-fPIC", "-I", str(path), str(wrapper), "-o", str(library)], capture_output=True, text=True)
        if result.returncode:
            raise AssertionError(f"native contract harness failed to compile:\n{result.stderr}")
        cls.library = library

    def test_native_rejects_all_invalid_sequence_positions_before_decode(self):
        for count, first, last in ((129, 0, 0), (2, -1, 1), (2, 128, 1), (2, 0, 128), (2, 0, -1)):
            with self.subTest(count=count, first=first, last=last):
                native = gguf_runtime.NativeText("unused", self.library, 128, 1)
                self.addCleanup(native.close)
                native.api.test_reset()
                positions = torch.zeros(4, 1, count, dtype=torch.long)
                positions[0, 0, 0], positions[0, 0, -1] = first, last
                with self.assertRaisesRegex(RuntimeError, "context|position"):
                    native.evaluate(torch.ones(1, count, 2), positions, reset=True, hidden=True)
                self.assertEqual(native.api.test_decode_calls(), 0)

    def test_native_batches_valid_contexts_and_returns_hidden_or_logits(self):
        for context, expected_calls, batch in ((128, 1, 128), (256, 1, 256), (600, 3, 256)):
            with self.subTest(context=context):
                native = gguf_runtime.NativeText("unused", self.library, context, 1)
                self.addCleanup(native.close)
                native.api.test_reset()
                positions = torch.arange(context).view(1, 1, -1).expand(4, 1, -1)
                output = native.evaluate(torch.ones(1, context, 2), positions, reset=True, hidden=True)
                self.assertEqual(output.tolist(), [1., 2.])
                self.assertEqual(native.api.test_decode_calls(), expected_calls)
                self.assertEqual(native.api.test_largest_batch(), batch)
                output = native.evaluate(torch.ones(1, 1, 2), torch.zeros(4, 1, 1, dtype=torch.long), reset=False, hidden=False)
                self.assertEqual(output.tolist(), [1., 2., 3.])

    def test_native_retains_decoder_batch_capacity(self):
        native = gguf_runtime.NativeText("unused", self.library, 128, 1)
        self.addCleanup(native.close)
        native.api.test_context.argtypes = [ctypes.c_void_p, ctypes.c_int]
        # Give the engine a larger position budget while the fake decoder keeps
        # its original 128-token capacity: batches must respect that capacity.
        native.api.test_context(native.handle, 512)
        native.api.test_reset()
        positions = torch.arange(300).view(1, 1, -1).expand(4, 1, -1)
        native.evaluate(torch.ones(1, 300, 2), positions, reset=True, hidden=True)
        self.assertEqual(native.api.test_largest_batch(), 128)
        self.assertEqual(native.api.test_decode_calls(), 3)

    def test_native_embedding_offset_does_not_overflow_int32(self):
        api = ctypes.CDLL(str(self.library))
        width = 1 << 24
        api.test_width(width)
        self.addCleanup(api.test_width, 2)
        native = gguf_runtime.NativeText("unused", self.library, 512, 1)
        self.addCleanup(native.close)
        count = 257
        # The stub records pointer values only and never reads embeddings.
        # Exercise a >32-bit stride without allocating a huge embedding tensor.
        data = (ctypes.c_float * 1)()
        positions = (ctypes.c_int32 * (4 * count))()
        output = (ctypes.c_float * 3)()
        code = native.api.wepm_eval(native.handle, data, positions, count, 1, 0, output)
        self.assertEqual(code, 0)
        api.test_last_embedding.restype = ctypes.c_size_t
        self.assertEqual(api.test_last_embedding() - ctypes.addressof(data), 256 * width * ctypes.sizeof(ctypes.c_float))


if __name__ == "__main__":
    unittest.main()
