import json
import tempfile
import unittest
from pathlib import Path

from ff_manifest import build_rows


class ManifestTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for split, pairs in (("train", [["001", "002"]]), ("val", [["003", "004"]]), ("test", [])):
            (self.root / f"{split}.json").write_text(json.dumps(pairs))
        self.original = self.root / "original_sequences/youtube/c23/videos/001.mp4"
        self.fake = self.root / "manipulated_sequences/Deepfakes/c23/videos/001_002.mp4"
        for path in (self.original, self.fake):
            path.parent.mkdir(parents=True)
            path.touch()

    def test_source_pair_stays_in_train(self):
        rows = build_rows(self.root, self.root)
        self.assertEqual([r[1:] for r in rows], [
            ("real", "001", "train"), ("manipulated", "001_002", "train")
        ])

    def test_cross_split_rejected(self):
        self.fake.rename(self.fake.with_name("001_003.mp4"))
        with self.assertRaisesRegex(ValueError, "cross splits"):
            build_rows(self.root, self.root)

    def test_unknown_source_rejected(self):
        self.original.rename(self.original.with_name("999.mp4"))
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            build_rows(self.root, self.root)
