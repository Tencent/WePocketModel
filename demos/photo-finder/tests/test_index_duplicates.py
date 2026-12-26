"""Check that duplicate photos are indexed once without loading a model or FAISS."""

import hashlib
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np


class DuplicatePhotoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.photos = Path(tmp.name) / "photos"
        self.photos.mkdir()
        for name, data in (("a.jpg", b"1"), ("a copy.jpg", b"1"), ("b.jpg", b"2")):
            (self.photos / name).write_bytes(data)

        self.embeddings = Path(tmp.name) / "embeddings.npy"
        self.md5s, self.metadata = [], {}
        store = Mock()
        store.embeddings_path.return_value = self.embeddings
        store.index_path.return_value = Path(tmp.name) / "index.faiss"
        store.thumb_path.side_effect = lambda md5: Path(tmp.name) / f"{md5}.jpg"
        store.load_metadata.side_effect = lambda lib: self.metadata
        store.load_embmeta.side_effect = lambda lib, dim: {"md5s": list(self.md5s)}
        store.save_embmeta.side_effect = lambda lib, dim, md5s: setattr(self, "md5s", list(md5s))

        engine = Mock()
        self.embed = engine.get_engine.return_value.embed_image
        self.embed.side_effect = lambda path, dim: [float(path.read_bytes())]
        config = Mock(IMAGE_EXTS={".jpg"}, CHECKPOINT_EVERY=100)
        modules = {"faiss": Mock(), "config": config, "engine": engine, "store": store}
        patcher = patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        root = Path(__file__).resolve().parents[1]
        self.run_index = runpy.run_path(str(root / "indexer.py"))["_run_index"]

    def index(self, force=False):
        self.embed.reset_mock()
        self.run_index(str(self.photos), 1, "lib", force)
        return self.embed.call_count

    def assert_indexed(self, *values):
        """Each photo has one row, and the row belongs to its MD5."""
        rows = np.load(self.embeddings).reshape(-1).tolist()
        self.assertEqual(len(self.md5s), len(rows))
        indexed = {
            float(Path(self.metadata[md5]["paths"][0]).read_bytes()): row
            for md5, row in zip(self.md5s, rows)
        }
        self.assertEqual(indexed, {v: v for v in values})
        self.assertEqual(len(rows), len(values))

    def test_copies_are_embedded_once(self):
        self.assertEqual(self.index(), 2)
        self.assert_indexed(1.0, 2.0)

    def test_indexing_again_keeps_the_library(self):
        self.index()
        self.assertEqual(self.index(), 0)
        self.assert_indexed(1.0, 2.0)
        (self.photos / "c.jpg").write_bytes(b"3")
        self.assertEqual(self.index(), 1)
        self.assert_indexed(1.0, 2.0, 3.0)

    def test_existing_duplicate_rows_are_merged_without_embedding(self):
        self.md5s = [hashlib.md5(data).hexdigest() for data in (b"1", b"1", b"2")]
        np.save(self.embeddings, np.float32([[1], [1], [2]]))
        self.assertEqual(self.index(), 0)
        self.assert_indexed(1.0, 2.0)

    def test_mismatched_cache_is_embedded_again(self):
        self.index()
        self.md5s = self.md5s[:1]
        self.assertEqual(self.index(), 2)
        self.assert_indexed(1.0, 2.0)

    def test_rebuild_all_embeds_each_photo_once(self):
        self.index()
        self.assertEqual(self.index(force=True), 2)
        self.assert_indexed(1.0, 2.0)


if __name__ == "__main__":
    unittest.main()
