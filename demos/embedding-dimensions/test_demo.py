# SPDX-License-Identifier: Apache-2.0
"""Offline correctness checks. Test doubles are not WePM quality measurements."""
import ast
import copy
import importlib.util
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dimension_demo", HERE / "run.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


def fake_checkpoint(path):
    config = {"unimodel_architecture": "task_slots_v1", "unimodel_embedding_dim": 8,
              "unimodel_embedding_mrl_dims": [2, 4, 8]}
    for name in ("unimodel_aux.safetensors", "model.safetensors", "tokenizer.json",
                 "tokenizer_config.json", "processor_config.json", "chat_template.jinja"):
        (path / name).write_bytes(b"not real model data; identity test only")
    demo.write_json(path / "config.json", config)
    demo.write_json(path / "export_complete.json", {"schema": "wepm-nvidia-task-slots-v1"})
    return config


class MetricTests(unittest.TestCase):
    def test_multi_positive_recall_full_mrr_and_tie_order(self):
        samples = {"images": [{"id": i} for i in ("z", "a", "m", "n")],
                   "queries": [{"id": "x", "text": "x", "relevant": ["z", "m"]},
                               {"id": "y", "text": "y", "relevant": ["n"]}]}
        images = np.array([[1, 0], [1, 0], [0, 1], [-1, 0]], dtype=np.float32)
        queries = np.array([[1, 0], [0, 1]], dtype=np.float32)
        result = demo.evaluate(images, queries, samples, [1, 2, 3])
        # qx: a,z,m,n -> first relevant 2; R@2 = 1/2, R@3 = 1.
        # qy: m,a,n,z -> first relevant 3; R@2 = 0, R@3 = 1.
        self.assertEqual(result["recall"], {"1": 0, "2": 0.25, "3": 1})
        self.assertAlmostEqual(result["mrr"], (1 / 2 + 1 / 3) / 2)
        self.assertEqual([r["id"] for r in result["queries"][0]["ranking"]], ["a", "z", "m", "n"])
        self.assertEqual(result["queries"][0]["ranking"][-1]["score"], -1)

    def test_high_dimensional_scores_match_independent_scalar_sums(self):
        import math
        import warnings
        rng = np.random.default_rng(0)
        images = rng.normal(size=(9, 2048)).astype(np.float32)
        queries = rng.normal(size=(9, 2048)).astype(np.float32)
        images /= np.linalg.norm(images, axis=1, keepdims=True)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
        samples = {"images": [{"id": str(i)} for i in range(9)],
                   "queries": [{"id": str(i), "text": "test", "relevant": [str(i)]}
                               for i in range(9)]}
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = demo.evaluate(images, queries, samples, [1, 3])
        for query, vector in zip(result["queries"], queries, strict=True):
            expected = {str(i): math.fsum(float(a) * float(b)
                                        for a, b in zip(vector, image, strict=True))
                        for i, image in enumerate(images)}
            self.assertEqual([r["id"] for r in query["ranking"]],
                             sorted(expected, key=lambda i: (-expected[i], i)))
            for row in query["ranking"]:
                self.assertAlmostEqual(row["score"], expected[row["id"]], places=12)

    def test_invalid_k(self):
        with self.assertRaisesRegex(ValueError, "k values"):
            demo.evaluate(np.eye(2), np.eye(1, 2), {"images": [{"id": "a"}, {"id": "b"}]}, [3])

    def test_vector_shape_norm_and_nonfinite(self):
        for vectors in ([[0, 0]], [[2, 0]], [[float("nan"), 0]], [[float("inf"), 0]], [[1]]):
            with self.subTest(vectors=vectors), self.assertRaises(ValueError):
                demo.validate_vectors(vectors, 1, 2)
        self.assertEqual(demo.validate_vectors([[0.6, 0.8]], 1, 2).dtype, np.dtype("float32"))


class DimensionTests(unittest.TestCase):
    config = {"unimodel_embedding_mrl_dims": [64, 128, 256, 512, 1024, 2048],
              "unimodel_embedding_dim": 2048}

    def test_defaults_are_from_config(self):
        self.assertEqual(demo.choose_dims(self.config), [64, 512, 2048])
        self.assertEqual(demo.choose_dims({"unimodel_embedding_mrl_dims": [2, 4],
                                           "unimodel_embedding_dim": 4}), [2, 4])

    def test_invalid_dimensions(self):
        for dims in ([], [64], [64, 64, 2048], [63, 2048], [64, 128], [64, 128, 256, 2048], [True, 2048]):
            with self.subTest(dims=dims), self.assertRaises(ValueError):
                demo.choose_dims(self.config, dims)
        for config in ({}, {"unimodel_embedding_mrl_dims": [0], "unimodel_embedding_dim": 0},
                       {"unimodel_embedding_mrl_dims": [True, 4], "unimodel_embedding_dim": 4},
                       {"unimodel_embedding_mrl_dims": [2, 2, 4], "unimodel_embedding_dim": 4}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                demo.choose_dims(config)


class InputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.manifest = self.base / "manifest.json"
        (self.base / "one.ppm").write_bytes(b"P6\n1 1\n255\n\xff\x00\x00")
        self.data = {"images": [{"id": "one", "path": "one.ppm"}],
                     "queries": [{"id": "q", "text": "red", "relevant": ["one"]}]}

    def load(self):
        demo.write_json(self.manifest, self.data)
        return demo.load_samples(self.manifest)

    def test_bundled_samples(self):
        samples = demo.load_samples(HERE / "samples" / "manifest.json")
        self.assertEqual((len(samples["images"]), len(samples["queries"])), (9, 9))
        from PIL import Image
        for item in samples["images"]:
            with Image.open(item["local_path"]) as image:
                self.assertEqual(image.size, (32, 32))
                image.verify()

    def test_empty_lists_text_bad_labels_and_duplicate_ids(self):
        original = copy.deepcopy(self.data)
        for mutate in (
            lambda d: d.update(images=[]), lambda d: d.update(queries=[]),
            lambda d: d["queries"][0].update(text="  "),
            lambda d: d["queries"][0].update(relevant=[]),
            lambda d: d["queries"][0].update(relevant=["missing"]),
            lambda d: d["queries"][0].update(relevant=["one", "one"]),
            lambda d: d["images"].append(d["images"][0]),
        ):
            self.data = copy.deepcopy(original)
            mutate(self.data)
            with self.assertRaises(ValueError):
                self.load()

    def test_missing_and_escaping_files(self):
        for name in ("missing.ppm", "../one.ppm", "/one.ppm"):
            self.data["images"][0]["path"] = name
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.load()

    def test_unreadable_images_include_id_and_relative_path(self):
        from PIL import Image
        for payload in (b"", b"not an image", b"P6\n2 2\n255\n\xff\x00\x00"):
            with self.subTest(payload=payload):
                path = self.base / "one.ppm"
                path.write_bytes(payload)
                if payload.startswith(b"P6"):
                    # A valid header alone does not guarantee decodable pixels.
                    with Image.open(path) as image:
                        self.assertEqual(image.size, (2, 2))
                with self.assertRaisesRegex(ValueError, r"one.*one\.ppm"):
                    self.load()

    def test_valid_ppm_and_jpeg_are_accepted(self):
        from PIL import Image
        self.assertEqual(self.load()["images"][0]["id"], "one")
        path = self.base / "photo.jpg"
        Image.new("RGB", (3, 2), "red").save(path)
        self.data["images"][0]["path"] = path.name
        image = self.load()["images"][0]
        self.assertEqual(image["local_path"], path.resolve())
        self.assertEqual(image["sha256"], demo.digest_file(path))

    def test_single_image_cli_check_ignores_evaluation_k(self):
        self.load()
        for extra in ([], ["--k", "0", "3"]):
            with self.subTest(extra=extra), patch.object(demo, "cpu_runtime") as factory:
                output = io.StringIO()
                with redirect_stdout(output):
                    self.assertEqual(demo.main(["--samples", str(self.manifest),
                                                "--check-inputs", *extra]), 0)
                self.assertIn("1 images, 1 queries", output.getvalue())
                factory.assert_not_called()

    def test_inference_still_rejects_invalid_k_before_model_factory(self):
        self.load()
        for ks in (["0"], ["2"], ["1", "3"]):
            with self.subTest(ks=ks), patch.object(demo, "cpu_runtime") as factory:
                errors = io.StringIO()
                with redirect_stderr(errors), self.assertRaises(SystemExit) as error:
                    demo.main(["--samples", str(self.manifest), "--k", *ks])
                self.assertEqual(error.exception.code, 2)
                self.assertIn("k values must be between 1 and the number of images", errors.getvalue())
                factory.assert_not_called()

    def test_invalid_images_fail_before_model_factory(self):
        model = self.base / "model"
        model.mkdir()
        fake_checkpoint(model)
        argv = ["--samples", str(self.manifest), "--model", str(model),
                "--model-id", "test/fake", "--revision", "0" * 40, "--k", "1",
                "--output", str(self.base / "output")]
        for payload in (b"", b"not an image", b"P6\n2 2\n255\n\xff\x00\x00"):
            with self.subTest(payload=payload):
                (self.base / "one.ppm").write_bytes(payload)
                demo.write_json(self.manifest, self.data)
                errors = io.StringIO()
                with patch.object(demo, "cpu_runtime", side_effect=AssertionError(
                        "invalid images must fail before constructing a model")) as factory:
                    with redirect_stderr(errors), self.assertRaises(SystemExit) as error:
                        demo.main(argv)
                    self.assertEqual(error.exception.code, 2)
                    self.assertRegex(errors.getvalue(), r"one.*one\.ppm")
                    factory.assert_not_called()
                self.assertFalse((self.base / "output").exists())

    def test_heif_cli_check_registers_decoder_in_fresh_process(self):
        from PIL import Image
        import pillow_heif
        # Encode without registering Pillow's opener; each CLI starts unregistered.
        encoded = pillow_heif.from_pillow(Image.new("RGB", (8, 8), "red"))
        for name in ("photo.heif", "photo.HEIC"):
            with self.subTest(name=name):
                encoded.save(self.base / name)
                self.data["images"][0]["path"] = name
                demo.write_json(self.manifest, self.data)
                result = subprocess.run(
                    [sys.executable, str(HERE / "run.py"), "--samples", str(self.manifest),
                     "--check-inputs", "--k", "1"],
                    cwd=self.base, text=True, capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("1 images, 1 queries", result.stdout)

    def test_sample_identity_tracks_pixels_query_and_labels(self):
        before = demo.fingerprint(demo.sample_identity(self.load()))
        (self.base / "one.ppm").write_bytes(b"P6\n1 1\n255\n\x00\xff\x00")
        self.assertNotEqual(before, demo.fingerprint(demo.sample_identity(self.load())))
        before = demo.fingerprint(demo.sample_identity(self.load()))
        self.data["queries"][0]["text"] = "green"
        self.assertNotEqual(before, demo.fingerprint(demo.sample_identity(self.load())))
        self.assertNotIn(str(self.base), json.dumps(demo.sample_identity(self.load())))


class CacheAndFlowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.samples = demo.load_samples(HERE / "samples" / "manifest.json")
        self.dims = [2, 4]
        self.identity = {"schema": demo.SCHEMA, "dims": self.dims,
                         "checkpoint": {"model_id": "test/fake", "revision": "0" * 40},
                         "samples": demo.sample_identity(self.samples), "backend": "TEST DOUBLE ONLY"}
        self.calls = []
        self.loads = 0

    def factory(self):
        self.loads += 1
        owner = self

        class FakeRuntime:
            def embed(self, content, *, dims=None):
                owner.calls.append((content, dims))
                return {"embeddings": {str(d): [1.] + [0.] * (d - 1) for d in dims}}
        return FakeRuntime()

    def compare(self, reuse=False, identity=None):
        return demo.run_comparison(self.factory, self.samples, self.dims,
                                   identity or self.identity, self.output, reuse=reuse)

    def test_cache_closes_before_replace_and_preserves_previous_file_on_failure(self):
        path = self.output / "embeddings.npz"
        path.write_bytes(b"previous")
        save = np.savez
        streams = []

        def record(stream, **kwargs):
            streams.append(stream)
            save(stream, **kwargs)

        def fail_replace(source, target):
            self.assertTrue(streams[0].closed)
            raise OSError("cannot publish")

        with patch.object(demo.np, "savez", record), patch.object(demo.os, "replace", fail_replace):
            with self.assertRaisesRegex(OSError, "cannot publish"):
                demo.save_cache(path, self.identity, {})
        self.assertEqual(path.read_bytes(), b"previous")
        self.assertEqual(list(self.output.iterdir()), [path])

    def test_one_load_one_multidim_call_per_input_and_cache_reuse(self):
        report = self.compare()
        self.assertEqual(self.loads, 1)
        self.assertEqual(len(self.calls), 18)
        for n, (content, dims) in enumerate(self.calls):
            self.assertEqual(dims, [2, 4])
            self.assertEqual(len(content), 1)
            self.assertEqual(content[0]["type"], "image" if n < 9 else "text")
            if n < 9:
                self.assertEqual(set(content[0]), {"type", "path"})
        self.assertEqual(report["dimensions"][0]["image_vector_bytes"], 9 * 2 * 4)
        self.assertEqual(report["dimensions"][1]["query_vector_bytes"], 9 * 4 * 4)
        self.assertEqual(report["dimensions"][0]["storage_saving"], 0.5)
        report_text = (self.output / "report.md").read_text()
        self.assertIn("not probabilities", report_text)
        self.assertIn("| Query | First relevant rank | Reciprocal rank |", report_text)
        self.assertIn("day_beach: 1.000000", report_text)
        self.assertTrue(self.compare(reuse=True)["cache_reused"])
        self.assertEqual(self.loads, 1)
        self.assertEqual(len(self.calls), 18)

    def test_top_k_changes_with_equal_aggregate_metrics(self):
        # The two dimensions swap a and b. The first two queries trade wins
        # and the last swaps one relevant image for another at equal recall.
        samples = {"images": [{"id": i} for i in "ab"],
                   "queries": [{"id": q, "text": q, "relevant": list(q)} for q in ("a", "b", "ab")]}
        matrices = {"images_4": np.eye(2, 4), "images_2": np.eye(2)[::-1],
                    "queries_4": np.eye(1, 4).repeat(3, axis=0),
                    "queries_2": np.eye(1, 2).repeat(3, axis=0)}
        identity = {"checkpoint": self.identity["checkpoint"], "dims": [4, 2],
                    "samples": samples, "backend": "TEST DOUBLE ONLY"}
        demo.save_cache(self.output / "embeddings.npz", identity, matrices)
        report = demo.run_comparison(self.factory, samples, [4, 2], identity, self.output,
                                     ks=(1, 2), reuse=True)
        self.assertEqual(self.loads, 0)
        full, small = report["dimensions"]
        self.assertEqual(small["recall"], full["recall"])
        self.assertEqual(small["mrr"], full["mrr"])
        self.assertEqual(full["top_k_changes"], [])
        # At k=2 only the order changed, so all three entries are for k=1.
        self.assertEqual(small["top_k_changes"], [
            {"query": "a", "k": 1, "lost": ["a"], "gained": []},
            {"query": "b", "k": 1, "lost": [], "gained": ["b"]},
            {"query": "ab", "k": 1, "lost": ["a"], "gained": ["b"]},
        ])
        saved = demo.read_json(self.output / "report.json")
        self.assertEqual(saved["dimensions"][1]["top_k_changes"], small["top_k_changes"])
        self.assertIn("| 2 | ab | 1 | a | b |", (self.output / "report.md").read_text())

    def test_cache_identity_mismatches_before_loading_model(self):
        self.compare()
        for field in ("dims", "checkpoint", "samples", "backend"):
            identity = copy.deepcopy(self.identity)
            identity[field] = "changed"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "cache identity mismatch"):
                self.compare(reuse=True, identity=identity)
        self.assertEqual(self.loads, 1)

    def test_bad_cache_vectors_and_missing_cache(self):
        with self.assertRaisesRegex(ValueError, "no cache"):
            self.compare(reuse=True)
        self.compare()
        path = self.output / "embeddings.npz"
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays["images_2"][0] = [float("nan"), 0]
        np.savez(path, **arrays)
        with self.assertRaisesRegex(ValueError, "finite vectors"):
            self.compare(reuse=True)
        self.assertEqual(self.loads, 1)

    def test_local_weights_content_and_revision_change_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            fake_checkpoint(model)
            _, before = demo.checkpoint_identity(model, "test/fake", "0" * 40)
            weight = model / "model.safetensors"
            weight.write_bytes(b"changed local weights of identical id")
            _, after = demo.checkpoint_identity(model, "test/fake", "0" * 40)
            self.assertNotEqual(before, after)
            _, revision = demo.checkpoint_identity(model, "test/fake", "1" * 40)
            self.assertNotEqual(after, revision)
            self.assertNotIn(str(model), json.dumps(after))

    def test_runtime_contract_matches_current_source(self):
        source = ast.parse((demo.ROOT / "inference" / "runtime.py").read_text())
        runtime = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "WePMRuntime")
        method = next(n for n in runtime.body if isinstance(n, ast.FunctionDef) and n.name == "embed")
        self.assertEqual([a.arg for a in method.args.args], ["self", "content"])
        self.assertIn("dims", [a.arg for a in method.args.kwonlyargs])

    def test_dependency_change_invalidates_cli_cache(self):
        # Same weights, samples, code, dims and NumPy; only runtime package version changes.
        import importlib.metadata
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            fake_checkpoint(model)
            argv = ["--model", str(model), "--model-id", "test/fake", "--revision", "0" * 40,
                    "--dims", "2", "8", "--output", str(self.output)]
            with patch.object(demo, "cpu_runtime", side_effect=lambda path: self.factory()):
                with patch.object(importlib.metadata, "version", return_value="environment-v1"):
                    self.assertEqual(demo.main(argv), 0)
                with patch.object(importlib.metadata, "version", return_value="environment-v2"):
                    with self.assertRaises(SystemExit) as error:
                        demo.main(argv + ["--reuse-cache"])
                    self.assertEqual(error.exception.code, 2)
            self.assertEqual(self.loads, 1)

    def test_cli_input_check_from_other_working_directory(self):
        result = subprocess.run([sys.executable, str(HERE / "run.py"), "--check-inputs"],
                                cwd=self.output, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("9 images, 9 queries", result.stdout)


class CpuPreparationTests(unittest.TestCase):
    def test_exact_bf16_and_fp32_values_and_valid_safetensors_output(self):
        import struct
        import prepare_cpu
        from safetensors.numpy import load_file
        # Independent binary fixture: ±1, signed zeros, smallest BF16 subnormal.
        values = [0x3f80, 0xbf80, 0x0000, 0x8000, 0x0001]
        header = {"bf": {"dtype": "BF16", "shape": [5], "data_offsets": [0, 10]},
                  "fp": {"dtype": "F32", "shape": [2], "data_offsets": [10, 18]}}
        encoded = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source, target = base / "source.safetensors", base / "target.safetensors"
            source.write_bytes(struct.pack("<Q", len(encoded)) + encoded
                               + struct.pack("<5H", *values) + struct.pack("<2f", 0.25, -2.5))
            before = source.read_bytes()
            record = prepare_cpu.repack(source, target)
            result = load_file(str(target))  # Parse with the existing safetensors library.
            np.testing.assert_array_equal(result["bf"], [1, -1, 0, -0.0, 2 ** -133])
            np.testing.assert_array_equal(result["bf"].view(np.uint32),
                                          [0x3f800000, 0xbf800000, 0, 0x80000000, 0x00010000])
            np.testing.assert_array_equal(result["fp"], [0.25, -2.5])
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(record["elements_verified"], 7)
            with self.assertRaises(FileExistsError):
                prepare_cpu.repack(source, target)

    def test_prepared_metadata_matches_fp32_files_and_indexed_payload(self):
        import hashlib
        import struct
        import prepare_cpu
        for layout in ("unindexed", "indexed-single", "indexed-multi"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as directory:
                source, target = Path(directory) / "source", Path(directory) / "target"
                source.mkdir()
                demo.write_json(source / "config.json", {})
                first = "model.safetensors" if layout != "indexed-multi" else "model-1.safetensors"
                tensors = {
                    first: [("bf", "BF16", struct.pack("<2H", 0x3f80, 0xbf80)),
                            ("fp", "F32", struct.pack("<f", 0.25))],
                    "unimodel_aux.safetensors": [("aux", "F32", struct.pack("<f", -2.5))],
                }
                if layout == "indexed-multi":
                    tensors["model-2.safetensors"] = [("other", "BF16", struct.pack("<H", 0x4000))]
                    tensors[first].append(("not_indexed", "F32", struct.pack("<f", 100)))
                weight_map, shards, source_payload = {}, {}, 0
                for filename, entries in tensors.items():
                    header, payload = {}, b""
                    for name, dtype, data in entries:
                        header[name] = {"dtype": dtype, "shape": [len(data) // (2 if dtype == "BF16" else 4)],
                                        "data_offsets": [len(payload), len(payload) + len(data)]}
                        payload += data
                        if filename != "unimodel_aux.safetensors" and name != "not_indexed":
                            weight_map[name] = filename
                            source_payload += len(data)
                    encoded = json.dumps(header).encode()
                    content = struct.pack("<Q", len(encoded)) + encoded + payload
                    (source / filename).write_bytes(content)
                    shards[filename] = {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
                manifest = {"schema": "wepm-nvidia-task-slots-v1", "shards": shards, "note": "preserve"}
                demo.write_json(source / "export_complete.json", manifest)
                if layout != "unindexed":
                    demo.write_json(source / "model.safetensors.index.json",
                                    {"metadata": {"total_size": source_payload, "note": "preserve"},
                                     "weight_map": weight_map})
                before = {path.name: path.read_bytes() for path in source.iterdir()}
                record = prepare_cpu.prepare(source, target)
                prepared = json.loads((target / "export_complete.json").read_text())
                self.assertEqual(prepared["schema"], manifest["schema"])
                self.assertEqual(prepared["note"], "preserve")
                for filename in tensors:
                    actual = (target / filename).read_bytes()
                    self.assertEqual(prepared["shards"][filename],
                                     {"bytes": len(actual), "sha256": hashlib.sha256(actual).hexdigest()})
                for weight in record["weights"]:
                    self.assertEqual(weight["source_sha256"], hashlib.sha256(before[weight["file"]]).hexdigest())
                    self.assertEqual(weight["target_sha256"], prepared["shards"][weight["file"]]["sha256"])
                self.assertEqual({path.name: path.read_bytes() for path in source.iterdir()}, before)
                index_path = target / "model.safetensors.index.json"
                if layout == "unindexed":
                    self.assertFalse(index_path.exists())
                else:
                    index = json.loads(index_path.read_text())
                    self.assertEqual(index["weight_map"], weight_map)
                    self.assertEqual(index["metadata"],
                                     {"total_size": 16 if layout == "indexed-multi" else 12, "note": "preserve"})

    def test_preparation_refuses_existing_or_nested_target(self):
        import prepare_cpu
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / "config.json").write_text("{}")
            for target in (base, base / "child"):
                with self.assertRaisesRegex(ValueError, "new directory"):
                    prepare_cpu.prepare(base, target)

    def test_nonfinite_bf16_is_rejected(self):
        import struct
        import prepare_cpu
        header = json.dumps({"x": {"dtype": "BF16", "shape": [1],
                                    "data_offsets": [0, 2]}}).encode()
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source.safetensors"
            source.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<H", 0x7f80))
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                prepare_cpu.repack(source, base / "target.safetensors")


class CpuPreparationRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.source = self.base / "source"
        self.source.mkdir()
        self.target = self.base / "target"
        (self.source / "config.json").write_text("{}")
        (self.source / "tokenizer.json").write_bytes(b"synthetic tokenizer")
        runtime = self.source / "runtime_sources"
        runtime.mkdir()
        (runtime / "example.py").write_text("# synthetic runtime source\n")

    def write_weight(self, name, bits):
        import struct
        header = json.dumps({"x": {"dtype": "BF16", "shape": [1],
                                   "data_offsets": [0, 2]}}).encode()
        (self.source / name).write_bytes(struct.pack("<Q", len(header)) + header
                                        + struct.pack("<H", bits))

    def source_bytes(self):
        return {path.relative_to(self.source).as_posix(): path.read_bytes()
                for path in self.source.rglob("*") if path.is_file()}

    def assert_no_staging(self, *extra_names):
        self.assertEqual(sorted(path.name for path in self.base.iterdir()),
                         sorted(["source", *extra_names]))

    def test_failed_conversion_can_retry_same_target_after_source_is_fixed(self):
        import prepare_cpu
        from safetensors.numpy import load_file
        self.write_weight("a-good.safetensors", 0x3f80)
        self.write_weight("z-bad.safetensors", 0x7f80)
        before = self.source_bytes()
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            prepare_cpu.prepare(self.source, self.target)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.source_bytes(), before)
        self.assert_no_staging()

        self.write_weight("z-bad.safetensors", 0xbf80)
        repaired = self.source_bytes()
        record = prepare_cpu.prepare(self.source, self.target)
        self.assertEqual(len(record["weights"]), 2)
        for name, value in (("a-good.safetensors", 1), ("z-bad.safetensors", -1)):
            np.testing.assert_array_equal(load_file(str(self.target / name))["x"], [value])
        for name in ("config.json", "tokenizer.json", "runtime_sources/example.py"):
            self.assertEqual((self.target / name).read_bytes(), repaired[name])
        self.assertEqual(self.source_bytes(), repaired)
        self.assert_no_staging("target")

    def test_metadata_failure_can_retry_same_target_after_index_is_fixed(self):
        import prepare_cpu
        self.write_weight("weight.safetensors", 0x3f80)
        index = self.source / "model.safetensors.index.json"
        index.write_text(json.dumps({"metadata": {"total_size": 2},
                                     "weight_map": {"x": "missing.safetensors"}}))
        before = self.source_bytes()
        with self.assertRaisesRegex(ValueError, "index references an unprepared shard"):
            prepare_cpu.prepare(self.source, self.target)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.source_bytes(), before)
        self.assert_no_staging()

        index.write_text(json.dumps({"metadata": {"total_size": 2},
                                     "weight_map": {"x": "weight.safetensors"}}))
        repaired = self.source_bytes()
        record = prepare_cpu.prepare(self.source, self.target)
        prepared_index = json.loads((self.target / index.name).read_text())
        self.assertEqual(prepared_index["metadata"]["total_size"], 4)
        self.assertEqual(len(record["weights"]), 1)
        self.assertEqual(self.source_bytes(), repaired)
        self.assert_no_staging("target")

    def test_copy_failure_cleans_only_this_attempts_staging(self):
        import prepare_cpu
        self.write_weight("a-good.safetensors", 0x3f80)
        unrelated = self.base / ".target.tmp-unrelated"
        unrelated.mkdir()
        (unrelated / "keep").write_bytes(b"another attempt owns this")
        before = self.source_bytes()
        with patch.object(prepare_cpu.shutil, "copy2", side_effect=OSError("injected copy failure")):
            with self.assertRaisesRegex(OSError, "injected copy failure"):
                prepare_cpu.prepare(self.source, self.target)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.source_bytes(), before)
        self.assertEqual((unrelated / "keep").read_bytes(), b"another attempt owns this")
        self.assert_no_staging(unrelated.name)

    def test_interrupted_conversion_cleans_staging(self):
        import prepare_cpu
        self.write_weight("weight.safetensors", 0x3f80)
        before = self.source_bytes()
        with patch.object(prepare_cpu, "repack", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                prepare_cpu.prepare(self.source, self.target)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.source_bytes(), before)
        self.assert_no_staging()

    def make_directory_link(self, link, target):
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                self.skipTest("Windows symlink privilege is unavailable")
            raise

    def test_existing_directory_and_file_targets_are_preserved(self):
        import prepare_cpu
        self.write_weight("weight.safetensors", 0x3f80)
        empty = self.base / "empty"
        empty.mkdir()
        existing = self.base / "existing"
        existing.mkdir()
        (existing / "keep").write_bytes(b"preserve existing data")
        existing_file = self.base / "existing-file"
        existing_file.write_bytes(b"preserve existing file")
        before = self.source_bytes()
        for target in (empty, existing, existing_file):
            with self.subTest(target=target.name), self.assertRaisesRegex(ValueError, "new directory"):
                prepare_cpu.prepare(self.source, target)
        self.assertEqual(list(empty.iterdir()), [])
        self.assertEqual((existing / "keep").read_bytes(), b"preserve existing data")
        self.assertEqual(existing_file.read_bytes(), b"preserve existing file")
        self.assertEqual(self.source_bytes(), before)
        self.assert_no_staging("empty", "existing", "existing-file")

    def test_existing_symlink_targets_are_preserved(self):
        import prepare_cpu
        self.write_weight("weight.safetensors", 0x3f80)
        existing = self.base / "existing"
        existing.mkdir()
        (existing / "keep").write_bytes(b"preserve existing data")
        existing_link = self.base / "existing-link"
        dangling_link = self.base / "dangling-link"
        self.make_directory_link(existing_link, existing)
        self.make_directory_link(dangling_link, self.base / "missing")
        before = self.source_bytes()
        for target in (existing_link, dangling_link):
            with self.subTest(target=target.name), self.assertRaisesRegex(ValueError, "new directory"):
                prepare_cpu.prepare(self.source, target)
        self.assertEqual((existing / "keep").read_bytes(), b"preserve existing data")
        self.assertEqual(existing_link.readlink(), existing)
        self.assertEqual(dangling_link.readlink(), self.base / "missing")
        self.assertEqual(self.source_bytes(), before)
        self.assert_no_staging("existing", "existing-link", "dangling-link")

    def test_same_or_nested_target_keeps_source_unchanged(self):
        import prepare_cpu
        self.write_weight("weight.safetensors", 0x3f80)
        before = self.source_bytes()
        for target in (self.source, self.source / "child"):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "new directory"):
                prepare_cpu.prepare(self.source, target)
        self.assertEqual(self.source_bytes(), before)
        self.assertFalse((self.source / "child").exists())
        self.assert_no_staging()

    def test_empty_target_appearing_during_conversion_is_not_replaced(self):
        import prepare_cpu
        self.write_weight("weight.safetensors", 0x3f80)
        before = self.source_bytes()
        repack = prepare_cpu.repack
        created_inode = []

        def create_conflict(path, destination):
            record = repack(path, destination)
            self.assertEqual(destination.parent.parent, self.target.parent)
            self.assertNotEqual(destination.parent, self.target)
            self.assertFalse(self.target.exists())
            self.target.mkdir()
            created_inode.append(self.target.stat().st_ino)
            return record

        with patch.object(prepare_cpu, "repack", side_effect=create_conflict):
            with self.assertRaises(FileExistsError):
                prepare_cpu.prepare(self.source, self.target)
        self.assertEqual(self.target.stat().st_ino, created_inode[0])
        self.assertEqual(list(self.target.iterdir()), [])
        self.assertEqual(self.source_bytes(), before)
        self.assert_no_staging("target")

    def test_nonempty_file_and_symlink_conflicts_before_publish_are_preserved(self):
        import prepare_cpu
        self.write_weight("weight.safetensors", 0x3f80)
        before = self.source_bytes()
        repack = prepare_cpu.repack
        created = []
        for kind in ("directory", "file", "symlink"):
            target = self.base / f"late-{kind}"

            def create_conflict(path, destination):
                record = repack(path, destination)
                if kind == "directory":
                    target.mkdir()
                    (target / "keep").write_bytes(b"preserve late directory")
                elif kind == "file":
                    target.write_bytes(b"preserve late file")
                else:
                    self.make_directory_link(target, self.base / "missing")
                created.append(target.name)
                return record

            with self.subTest(kind=kind):
                with patch.object(prepare_cpu, "repack", side_effect=create_conflict):
                    with self.assertRaises(FileExistsError):
                        prepare_cpu.prepare(self.source, target)
                if kind == "symlink":
                    self.assertEqual(target.readlink(), self.base / "missing")
        self.assertEqual((self.base / "late-directory" / "keep").read_bytes(),
                         b"preserve late directory")
        self.assertEqual((self.base / "late-file").read_bytes(), b"preserve late file")
        self.assertEqual(self.source_bytes(), before)
        self.assert_no_staging(*created)

    def test_rename_failure_cleans_staging_without_creating_target(self):
        import prepare_cpu
        self.write_weight("weight.safetensors", 0x3f80)
        before = self.source_bytes()
        with patch.object(Path, "rename", side_effect=OSError("injected rename failure")):
            with self.assertRaisesRegex(OSError, "injected rename failure"):
                prepare_cpu.prepare(self.source, self.target)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.source_bytes(), before)
        self.assert_no_staging()


if __name__ == "__main__":
    unittest.main()
