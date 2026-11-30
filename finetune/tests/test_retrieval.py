import json

import numpy as np
import pytest
from PIL import Image

from finetune.infer.compare_retrieval import compare
from finetune.infer.retrieval import (
    QwenEncoder,
    WePMEncoder,
    direction_metrics,
    load_retrieval_data,
)


def test_retrieval_multiple_positives_and_stable_ties():
    scores = np.array([[0.8, 0.8, 0.1], [0.5, 0.6, 0.7]])
    positives = np.array([[False, True, True], [True, False, False]])
    metrics, ranks, _ = direction_metrics(scores, positives)
    assert ranks.tolist() == [2, 3]
    assert metrics["R@1"] == 0 and metrics["R@5"] == 100
    assert metrics["nDCG@10"] == pytest.approx(59.67132018086354)
    with pytest.raises(ValueError, match="at least one positive"):
        direction_metrics(scores, np.zeros_like(positives))
    scores[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        direction_metrics(scores, positives)


def test_shared_captions_keep_all_positive_images_and_bind_bytes(tmp_path):
    records = []
    for i in range(2):
        image = f"{i}.png"
        Image.new("RGB", (8, 8), (i * 80, 0, 0)).save(tmp_path / image)
        records.append(
            {
                "id": str(i),
                "image": image,
                "captions": [
                    "Same caption" if i == 0 else "same  caption",
                    f"unique {i}",
                ],
            }
        )
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in records))
    ids, _, queries, positives, digest = load_retrieval_data(path)
    assert ids == ["0", "1"] and len(queries) == 3
    assert positives[0].tolist() == [True, True]
    Image.new("RGB", (8, 8), "green").save(tmp_path / "0.png")
    assert load_retrieval_data(path)[-1] != digest


def test_qwen_baseline_encodes_both_modalities_and_serializes_loading_info(
    tiny_checkpoint, tmp_path
):
    encoder = QwenEncoder(tiny_checkpoint, "cpu", "last")
    image = tmp_path / "image.png"
    Image.new("RGB", (64, 64), "blue").save(image)
    text_vector, image_vector = encoder.encode("A blue image."), encoder.encode(image)
    assert text_vector.shape == image_vector.shape == (64,)
    assert np.isfinite(text_vector).all() and np.isfinite(image_vector).all()
    json.dumps(encoder.loading_info)


def test_wepm_evaluator_encodes_both_modalities(tiny_checkpoint, tmp_path):
    encoder = WePMEncoder(tiny_checkpoint, "cpu", None)
    image = tmp_path / "image.png"
    Image.new("RGB", (64, 64), "blue").save(image)
    for value in ["A blue image.", image]:
        vector = np.asarray(encoder.encode(value))
        assert vector.shape == (64,)
        assert np.linalg.norm(vector) == pytest.approx(1, abs=1e-5)


def test_comparison_rejects_different_data(tmp_path):
    paths = [tmp_path / str(i) for i in range(3)]
    for i, path in enumerate(paths):
        path.mkdir()
        (path / "metrics.json").write_text(json.dumps({"data_digest": str(i)}))
        (path / "queries.jsonl").write_text("")
    with pytest.raises(ValueError, match="same annotation"):
        compare(*paths)


def test_comparison_reports_paired_changes(tmp_path):
    paths = [tmp_path / str(i) for i in range(3)]
    for i, path in enumerate(paths):
        path.mkdir()
        score = [0.0, 50.0, 100.0][i]
        metrics = {
            "data_digest": "shared",
            "backend": "qwen" if i == 0 else "wepm",
            "adapter": "lora" if i == 2 else None,
            "model_files": {"model": "sha"},
            "embedding_dimension": 64,
            "dtype": "bfloat16",
            "pooling": "native",
            "text_to_image": {f"R@{k}": score for k in [1, 5, 10]},
        }
        (path / "metrics.json").write_text(json.dumps(metrics))
        queries = [
            {
                "query": str(q),
                "positive_ids": [str(q)],
                "first_positive_rank": 1 if i == 2 or (i == 1 and q == 0) else 20,
            }
            for q in range(2)
        ]
        (path / "queries.jsonl").write_text(
            "\n".join(json.dumps(row) for row in queries)
        )
    report = compare(*paths)
    assert list(report["runs"]) == ["Qwen baseline", "WePM base", "WePM + LoRA"]
    assert report["runs"]["WePM base"]["embedding_dimension"] == 64
    assert report["lora_minus_base_percentage_points"]["R@1"] == 50
    assert report["paired_image_bootstrap_95_percent_interval"]["R@1"] == [0, 100]
