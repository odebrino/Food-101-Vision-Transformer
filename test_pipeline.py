"""Small reproducibility and failure controls that need no image archive."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from artifacts import new_output, new_run, sha256, verify_reference
from cache_features import cache_digest
from checks.duplicates import pixel_key, redundant_test_ids
from checks.preprocessing import paired_counts
from checks.validation_checks import fold_hits
from checks.sensitivity import check_head, compare_tables, read_rows
from models import DEIT
from train_heads import train_head, validate_cache


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        self.cache = {"manifest_sha256": "split", "model": DEIT, "feature_device": "cpu",
                      "provenance": {"transform": "original"}}
        for split, count in (("train", 100), ("validation", 25)):
            labels = list(range(10)) * count
            ids = [f"{split}/{i}" for i in range(len(labels))]
            self.rows.extend(dict(image_id=i, label=y, split=split) for i, y in zip(ids, labels))
            x = torch.zeros(len(ids), 192)
            x[:, 0] = torch.arange(len(ids))
            self.cache[split] = dict(image_ids=ids, labels=torch.tensor(labels),
                                     images_sha256="images", features=x)
        self.cache["cache_sha256"] = cache_digest(self.cache)

    def verify(self):
        with patch("train_heads.fingerprint", return_value={"transform": "original"}), \
                patch("train_heads.image_digest", return_value="images"):
            validate_cache(self.cache, DEIT, self.rows, "split")

    def test_feature_row_shift(self):
        self.verify()
        item = self.cache["train"]
        item["features"] = item["features"].roll(1, 0)
        with self.assertRaisesRegex(ValueError, "cached rows"):
            self.verify()

    def test_stale_transform(self):
        self.cache["provenance"]["transform"] = "other"
        self.cache["cache_sha256"] = cache_digest(self.cache)
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            self.verify()

    def test_changed_image(self):
        self.cache["validation"]["images_sha256"] = "stale"
        with self.assertRaisesRegex(ValueError, "source images"):
            self.verify()

    def test_device_metadata(self):
        self.cache["feature_device"] = "cuda"
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.verify()

    def test_invalid_values(self):
        self.cache["train"]["features"][0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.verify()


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.saved = dict(model="control", classes=[0, 1], manifest_sha256="x",
                          selected_epoch=4, head_state_dict={"weight": torch.zeros(2)})
        self.fitted = copy.deepcopy(self.saved)

    def test_portable_and_exact(self):
        self.fitted["head_state_dict"]["weight"][0] = 0.0001
        check_head(self.saved, self.fitted, "portable")
        with self.assertRaisesRegex(ValueError, "tolerance"):
            check_head(self.saved, self.fitted, "exact")

    def test_wrong_class_or_epoch(self):
        for key, wrong in (("classes", [1, 0]), ("selected_epoch", 5)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_head(self.saved, {**self.fitted, key: wrong}, "portable")

    def test_large_change_and_nan(self):
        for value in (0.01, float("nan")):
            self.fitted["head_state_dict"]["weight"][0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                check_head(self.saved, self.fitted, "portable")

    def test_changed_reference_bytes(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            data = folder / "head.pt"
            manifest = folder / "hashes.json"
            data.write_bytes(b"reference")
            manifest.write_text(json.dumps({str(data): sha256(data)}))
            with patch("artifacts.REFERENCE", manifest):
                verify_reference()
                data.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "modified"):
                    verify_reference()

    def test_device_tables(self):
        rows = read_rows(Path("checks/seed_check_cpu.csv"))
        with patch("builtins.print"):
            compare_tables(rows, "portable", "cpu")
            with self.assertRaisesRegex(ValueError, "47.*49"):
                compare_tables(rows, "exact", "cpu")
            rows[-1]["resnet_correct"] = "0"
            with self.assertRaisesRegex(ValueError, "51"):
                compare_tables(rows, "portable", "cpu")

    def test_existing_paths_are_preserved(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            old = folder / "reference.csv"
            old.write_text("unchanged")
            with self.assertRaises(FileExistsError):
                new_output(old, "test", "predictions.csv")
            with self.assertRaises(FileExistsError):
                new_run(folder, "train")
            self.assertEqual(old.read_text(), "unchanged")


class ProtocolTests(unittest.TestCase):
    def test_paired_counts_ignore_shared_outcomes(self):
        a = torch.tensor([True, True, True, False, False])
        b = torch.tensor([True, False, False, True, False])
        self.assertEqual(paired_counts(a, b), (2, 1))
        with self.assertRaises(ValueError):
            paired_counts(a, b[:, None])

    def test_folds_hold_out_every_row_once(self):
        cache = {}
        for split, start, count in (("train", 0, 100), ("validation", 1000, 25)):
            cache[split] = dict(features=torch.arange(start, start + 10 * count)[:, None],
                                labels=torch.arange(10).repeat_interleave(count))
        seen = []

        def observe(x, y, held, labels, seed, epochs):
            self.assertEqual((seed, epochs), (42, 5))
            self.assertEqual(torch.bincount(y).tolist(), [100] * 10)
            self.assertEqual(torch.bincount(labels).tolist(), [25] * 10)
            self.assertFalse(torch.isin(held, x).any())
            seen.extend(held.flatten().tolist())
            return torch.zeros(epochs, len(labels), dtype=torch.bool)

        with patch("checks.validation_checks.fit", side_effect=observe):
            self.assertEqual(fold_hits(cache).shape, (5, 10, 25))
        self.assertEqual(sorted(seen), list(range(1250)))

    def test_first_best_epoch_keeps_its_own_weights(self):
        sample = dict(features=torch.zeros(2, 192), labels=torch.tensor([0, 1]))
        cache = dict(train=sample, validation=sample, manifest_sha256="split",
                     cache_sha256="features", feature_device="cpu", provenance={})

        def steps():
            head = torch.nn.Linear(192, 10)
            for i, guesses in enumerate(([0, 0], [0, 1], [0, 1], [1, 0], [0, 1]), 1):
                with torch.no_grad():
                    head.bias.fill_(i)
                yield head, torch.tensor(guesses)

        with patch("train_heads.fit_epochs", return_value=steps()):
            result = train_head(DEIT, cache, list(range(10)), verbose=False)
        self.assertEqual(result["selected_epoch"], 2)
        self.assertTrue((result["head_state_dict"]["bias"] == 2).all())


class DuplicateTests(unittest.TestCase):
    def test_same_pixels_and_different_shape(self):
        with tempfile.TemporaryDirectory() as work:
            paths = [Path(work) / f"{n}.png" for n in range(3)]
            for path, shape in zip(paths, [(2, 4), (2, 4), (4, 2)]):
                Image.new("RGB", shape, "red").save(path)
            self.assertEqual(pixel_key(paths[0]), pixel_key(paths[1]))
            self.assertNotEqual(pixel_key(paths[0]), pixel_key(paths[2]))

    def test_exclude_overlap_and_keep_one_test_copy(self):
        groups = [[dict(split="test", image_id="a"), dict(split="train", image_id="b")],
                  [dict(split="test", image_id="d"), dict(split="test", image_id="c")]]
        self.assertEqual(redundant_test_ids(groups), {"a", "d"})


if __name__ == "__main__":
    unittest.main()
