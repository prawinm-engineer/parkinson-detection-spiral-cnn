import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from data_preprocessing import check_overlap, features, load_split, prepare
from predict import score


class SpiralTests(unittest.TestCase):
    def test_normalization(self):
        x = prepare(Image.new("RGB", (50, 60), "white"))
        self.assertEqual(x.shape, (128, 128))
        np.testing.assert_array_equal(features(x[None]), np.zeros((1, 256)))

    def test_overlap(self):
        with self.assertRaises(ValueError):
            check_overlap(np.ones((2, 4)), np.ones((1, 4)))

    @unittest.skipUnless(Path("data/test_set.npz").exists(), "requires test archive")
    def test_saved_model(self):
        x, y = load_split("data/test_set.npz")
        with np.load("data/test_set.npz") as archive:
            scores = [score(Image.fromarray(a[:, :, ::-1])) for a in archive["arr_0"]]
        self.assertEqual(len(x), 30)
        self.assertEqual(int(np.sum((np.array(scores) >= .5) == y)), 22)
