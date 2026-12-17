"""CPU tests: python -B -m unittest discover -s tests -v

No pretrained weights, real dataset, distributed process group, or boto3 needed.
"""

import argparse
import json
import logging
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from PIL import Image

import main_task_retrieval as retrieval
from dataloaders.data_dataloaders import dataloader_msrvtt_test
from dataloaders.dataloader_msrvtt_retrieval import MSRVTT_DataLoader
from dataloaders.query_augmentation import load_query_variants
from metrics import compute_metrics
from modules.query_aggregation import Aggregator, aggregate_query_scores
from modules.tokenization_clip import SimpleTokenizer


class AggregationTests(unittest.TestCase):
    def test_rrf_harmonic_weights_and_smoothing(self):
        scores = np.array([[[3., 1., 2.]], [[1., 3., 2.]], [[2., 3., 1.]]])
        expected = np.array([[
            1 / 2 + 0.5 / 4 + 0.25 / 3,
            1 / 4 + 0.5 / 2 + 0.25 / 2,
            1 / 3 + 0.5 / 3 + 0.25 / 4,
        ]])
        np.testing.assert_allclose(Aggregator(1).aggregate(scores), expected)

    def test_average_max_and_majority(self):
        scores = np.array([
            [[3., 2., 1.], [1., 4., 2.]],
            [[1., 4., 2.], [5., 1., 2.]],
            [[1., 2., 5.], [4., 1., 2.]],
        ])
        np.testing.assert_array_equal(Aggregator(2).aggregate(scores), scores.mean(axis=0))
        np.testing.assert_array_equal(Aggregator(4).aggregate(scores), scores.max(axis=0))
        np.testing.assert_allclose(
            Aggregator(3).aggregate(scores),
            np.array([[1., 1., 1.], [2., 1., 0.]]) + 1e-4 * scores[0],
        )

    def test_sample_major_order(self):
        raw = np.arange(42).reshape(14, 3)
        np.testing.assert_array_equal(
            aggregate_query_scores(raw, 2, 6, 2),
            np.stack([raw[:7].mean(axis=0), raw[7:].mean(axis=0)]),
        )

    def test_invalid_inputs(self):
        for scores in (np.zeros((2, 3)), np.zeros((2, 0, 3)), np.full((2, 1, 3), np.nan)):
            with self.subTest(shape=scores.shape), self.assertRaises(ValueError):
                Aggregator().aggregate(scores)
        with self.assertRaises(ValueError):
            Aggregator(5)
        with self.assertRaises(ValueError):
            aggregate_query_scores(np.zeros((13, 3)), 2, 6, 1)
        with self.assertRaises(ValueError):
            aggregate_query_scores(np.zeros((2, 3)), 2, 0, 1)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("OPENCODE_TEST_TMPDIR"))
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.csv = self.root / "test.csv"
        self.aug = self.root / "aug.json"
        pd.DataFrame({
            "video_id": ["video0", "video1"],
            "sentence": ["a dog runs", "a person swims"],
        }).to_csv(self.csv, index=False)
        self.write_aug({
            "video0": {
                "cap_wrong": {"original": "another sentence", "augment": ["wrong caption"] * 6},
                "cap_right": {"original": "a dog runs", "augment": ["dog variant {}".format(i) for i in range(6)]},
            },
            "video1": {"cap_1": {"original": "a person swims", "augment": ["swim variant {}".format(i) for i in range(6)]}},
        })
        self.tokenizer = SimpleTokenizer()

    def write_aug(self, data):
        self.aug.write_text(json.dumps(data), encoding="utf-8")

    def test_exact_caption_and_variant_order(self):
        rows = load_query_variants(self.aug, ["video0", "video1"], ["a dog runs", "a person swims"], 6)
        self.assertEqual(rows[0], ["a dog runs"] + ["dog variant {}".format(i) for i in range(6)])
        self.assertEqual(len(rows[1]), 7)

    def test_fallback_padding_and_flat_list(self):
        self.write_aug({"video0": {"cap_1": {"original": "different", "augment": ["fallback"]}},
                        "video1": ["flat augmentation"]})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rows = load_query_variants(self.aug, ["video0", "video1", "missing"], ["q0", "q1", "q2"], 2)
        self.assertEqual(rows, [["q0", "fallback", "q0"], ["q1", "flat augmentation", "q1"], ["q2"] * 3])
        self.assertIn("1 queries used first-caption fallback", str(caught[0].message))
        self.assertIn("3 queries had fewer", str(caught[0].message))

    def test_bad_or_missing_json(self):
        with self.assertRaises(FileNotFoundError):
            load_query_variants(self.root / "absent.json", [], [], 6)
        for data in ([], {"video0": 42}, {"video0": {"cap_1": {"augment": "not a list"}}},
                     {"video0": [""]}, {"video0": [None]}):
            self.write_aug(data)
            with self.subTest(data=data), self.assertRaises(ValueError):
                load_query_variants(self.aug, ["video0"], ["original"], 6)

    def test_dataset_shapes_original_first_video_not_replicated(self):
        for augmented in (False, True):
            dataset = MSRVTT_DataLoader(
                self.csv, self.root, self.tokenizer, max_words=16, max_frames=2,
                video_data_type="frames", aug_json_path=str(self.aug) if augmented else None, fqs_k=6,
            )
            def fake_frames(video_ids):
                self.assertEqual(len(video_ids), 1)
                return np.zeros((1, 2, 1, 3, 4, 4)), np.ones((1, 2), dtype=np.int64)
            dataset._get_rawframes = fake_frames
            batch = next(iter(DataLoader(dataset, batch_size=2)))
            expected_variants = 7 if augmented else 1
            self.assertEqual(tuple(batch[0].shape), (2, expected_variants, 16))
            self.assertEqual(tuple(batch[3].shape), (2, 1, 2, 1, 3, 4, 4))
            original, mask, segment, _ = dataset._get_text("video0", "a dog runs")
            np.testing.assert_array_equal(batch[0][0, 0].numpy(), original[0])
            np.testing.assert_array_equal(batch[1][0, 0].numpy(), mask[0])
            np.testing.assert_array_equal(batch[2][0, 0].numpy(), segment[0])
            if augmented:
                aug_ids, _, _, _ = dataset._get_text("video0", "dog variant 0")
                np.testing.assert_array_equal(batch[0][0, 1].numpy(), aug_ids[0])

    def test_loader_factory_passes_flags(self):
        args = argparse.Namespace(
            val_csv=self.csv, features_path=self.root, max_words=16,
            feature_framerate=1, max_frames=2, eval_frame_order=0, slice_framepos=2,
            video_data_type="frames", aug_json_path=str(self.aug), fqs_k=6,
            batch_size_val=2, num_thread_reader=0,
        )
        loader, size = dataloader_msrvtt_test(args, self.tokenizer)
        self.assertEqual(size, 2)
        self.assertEqual(len(loader.dataset.query_variants[0]), 7)

    def test_real_jpg_frames_match_baseline(self):
        frames = self.root / "video0"
        frames.mkdir()
        for index in range(3):
            Image.new("RGB", (12, 10), (index * 80, 40, 60)).save(frames / "{:04d}.jpg".format(index))
        items = []
        for augmented in (False, True):
            dataset = MSRVTT_DataLoader(
                self.csv, self.root, self.tokenizer, max_words=16, max_frames=2,
                image_resolution=8, slice_framepos=2, video_data_type="frames",
                aug_json_path=str(self.aug) if augmented else None, fqs_k=6,
            )
            items.append(dataset[0])
        self.assertEqual(items[1][3].shape, (1, 2, 1, 3, 8, 8))
        self.assertTrue(np.isfinite(items[1][3]).all())
        np.testing.assert_array_equal(items[0][3], items[1][3])
        np.testing.assert_array_equal(items[1][4], [[1, 1]])

    def test_raw_video_extracted_once_for_seven_texts(self):
        dataset = MSRVTT_DataLoader(
            self.csv, self.root, self.tokenizer, max_words=16, max_frames=2,
            image_resolution=8, video_data_type="video", aug_json_path=str(self.aug), fqs_k=6,
        )
        with patch.object(dataset.rawVideoExtractor, "get_video_data",
                          return_value={"video": torch.ones(2, 3, 8, 8)}) as extract:
            item = dataset[0]
        extract.assert_called_once()
        self.assertEqual(item[0].shape, (7, 16))
        self.assertEqual(item[3].shape, (1, 2, 1, 3, 8, 8))

    def test_argument_validation_and_local_rank_alias(self):
        common = ["main_task_retrieval.py", "--do_eval", "--output_dir", str(self.root)]
        with patch("sys.argv", common + ["--aug_json_path", str(self.aug), "--fqs_k", "6",
                                        "--aggregation_strategy", "1", "--local-rank", "2"]):
            args = retrieval.get_args()
            self.assertEqual((args.fqs_k, args.local_rank), (6, 2))
        with patch.dict(os.environ, {"LOCAL_RANK": "3"}), patch("sys.argv", common):
            self.assertEqual(retrieval.get_args().local_rank, 3)
        for extra, error in [
            (["--aug_json_path", str(self.aug), "--fqs_k", "0"], ValueError),
            (["--aug_json_path", str(self.aug), "--datatype", "msvd"], ValueError),
            (["--aug_json_path", str(self.root / "missing.json")], FileNotFoundError),
        ]:
            with self.subTest(extra=extra), patch("sys.argv", common + extra), self.assertRaises(error):
                retrieval.get_args()


class FakeModel(torch.nn.Module):
    """Known score table, but the real eval caching/similarity/fusion path."""
    loose_type = True

    def __init__(self, scores):
        super().__init__()
        self.scores = scores
        self.text_count = self.video_count = 0

    def get_sequence_output(self, ids, segments, mask):
        ids = ids.reshape(-1, ids.shape[-1])
        self.text_count += len(ids)
        return ids[:, :1, None].float()

    def get_visual_output(self, video, mask):
        self.video_count += len(video)
        return video.reshape(len(video), 1, 1).float()

    def get_sequence_visual_output(self, ids, segments, mask, video, video_mask):
        return self.get_sequence_output(ids, segments, mask), self.get_visual_output(video, video_mask)

    def get_similarity_logits(self, sequence, visual, text_mask, video_mask, loose_type):
        self.assert_aligned(sequence, text_mask)
        q = sequence[:, 0, 0].long()
        v = visual[:, 0, 0].long()
        return self.scores[q[:, None], v[None, :]], ()

    @staticmethod
    def assert_aligned(sequence, mask):
        assert sequence.shape[0] == mask.reshape(-1, mask.shape[-1]).shape[0]


class EvalTests(unittest.TestCase):
    def make_loader(self, n, k, augmented):
        variants = k + 1 if augmented else 1
        ids = torch.arange(n * variants).reshape(n, variants, 1)
        dataset = torch.utils.data.TensorDataset(
            ids, torch.ones_like(ids), torch.zeros_like(ids),
            torch.arange(n), torch.ones((n, 1), dtype=torch.long),
        )
        dataset.query_variants = [["dummy"] * variants for _ in range(n)] if augmented else None
        return DataLoader(dataset, batch_size=2)

    def test_actual_eval_matches_reference_all_strategies_and_budgets(self):
        retrieval.logger = logging.getLogger("igsa-tests")
        for k in (2, 6, 10):
            for strategy in (1, 2, 3, 4):
                with self.subTest(k=k, strategy=strategy):
                    n = 5  # Uneven last batch tests sample-major concatenation.
                    raw = np.random.RandomState(10).rand(n * (k + 1), n)
                    expected = aggregate_query_scores(raw, n, k, strategy)
                    model = FakeModel(torch.tensor(raw))
                    args = argparse.Namespace(aug_json_path="enabled", fqs_k=k, aggregation_strategy=strategy)
                    with patch.object(retrieval, "compute_metrics", wraps=compute_metrics) as metrics:
                        r1, r5 = retrieval.eval_epoch(args, model, self.make_loader(n, k, True), torch.device("cpu"), 1)
                    np.testing.assert_allclose(metrics.call_args_list[0].args[0], expected)
                    np.testing.assert_allclose(metrics.call_args_list[1].args[0], expected.T)
                    self.assertEqual((r1, r5), (compute_metrics(expected)["R1"], compute_metrics(expected)["R5"]))
                    self.assertEqual(model.text_count, n * (k + 1))
                    self.assertEqual(model.video_count, n)

    def test_baseline_unchanged(self):
        retrieval.logger = logging.getLogger("igsa-tests")
        raw = np.random.RandomState(42).rand(5, 5)
        model = FakeModel(torch.tensor(raw))
        # No augmentation attributes: older callers still work.
        with patch.object(retrieval, "compute_metrics", wraps=compute_metrics) as metrics:
            retrieval.eval_epoch(argparse.Namespace(), model, self.make_loader(5, 0, False), torch.device("cpu"), 1)
        np.testing.assert_array_equal(metrics.call_args_list[0].args[0], raw)
        self.assertEqual((model.text_count, model.video_count), (5, 5))

    def test_invalid_variant_shape_is_rejected(self):
        retrieval.logger = logging.getLogger("igsa-tests")
        loader = self.make_loader(5, 2, True)
        args = argparse.Namespace(aug_json_path="enabled", fqs_k=6, aggregation_strategy=1)
        with self.assertRaisesRegex(ValueError, "IGSA text shape"):
            retrieval.eval_epoch(args, FakeModel(torch.eye(5)), loader, torch.device("cpu"), 1)

    def test_missing_augmented_data_is_not_silent_baseline(self):
        args = argparse.Namespace(aug_json_path="enabled", fqs_k=6, aggregation_strategy=1)
        with self.assertRaisesRegex(ValueError, "no augmented queries"):
            retrieval.eval_epoch(args, FakeModel(torch.eye(5)), self.make_loader(5, 0, False), torch.device("cpu"), 1)


if __name__ == "__main__":
    unittest.main()
