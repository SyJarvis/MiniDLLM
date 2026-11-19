import unittest

import torch

from block_sample_v3 import build_block_sample


class TestBlockSampleV3(unittest.TestCase):
    def test_import_and_basic_shape(self):
        sample = build_block_sample(torch.tensor([1, 2, 3, 4]), 1, 2, [0], 99)
        self.assertEqual(sample[0].shape, (1, 3))

    def test_future_tokens_cannot_affect_sample(self):
        ids = torch.tensor([11, 12, 21, 22, 23, 31, 32])
        changed_future = torch.tensor([11, 12, 21, 22, 23, 98, 97])
        first = build_block_sample(ids, 2, 3, [0, 2], 99)
        second = build_block_sample(changed_future, 2, 3, [0, 2], 99)
        for left, right in zip(first[:4], second[:4]):
            torch.testing.assert_close(left, right)
        self.assertEqual(first[4], second[4])
        torch.testing.assert_close(ids, torch.tensor([11, 12, 21, 22, 23, 31, 32]))

    def test_known_block_token_is_visible(self):
        ids = torch.tensor([11, 12, 21, 22, 23, 31])
        changed = ids.clone()
        changed[3] = 42  # block offset 1 is known, not masked
        first = build_block_sample(ids, 2, 3, [0, 2], 99)
        second = build_block_sample(changed, 2, 3, [0, 2], 99)
        self.assertEqual(first[0][0, 3].item(), 22)
        self.assertEqual(second[0][0, 3].item(), 42)
        self.assertEqual(second[1][0, 3].item(), 42)
        torch.testing.assert_close(first[2], second[2])

    def test_full_and_partial_block_masking(self):
        ids = torch.tensor([11, 12, 21, 22, 23, 31])
        full = build_block_sample(ids, 2, 3, [0, 1, 2], 99)
        partial = build_block_sample(ids, 2, 3, [0, 2], 99)
        torch.testing.assert_close(full[0], torch.tensor([[11, 12, 99, 99, 99]]))
        torch.testing.assert_close(full[1], torch.tensor([[11, 12, 21, 22, 23]]))
        torch.testing.assert_close(full[2], torch.tensor([[False, False, True, True, True]]))
        torch.testing.assert_close(full[3], torch.tensor([1.0]))
        self.assertEqual(full[4], 5)
        torch.testing.assert_close(partial[0], torch.tensor([[11, 12, 99, 22, 99]]))
        torch.testing.assert_close(partial[2], torch.tensor([[False, False, True, False, True]]))
        torch.testing.assert_close(partial[3], torch.tensor([2 / 3]))

    def test_short_final_block_and_boundaries(self):
        ids = torch.tensor([11, 12, 21, 22])
        short = build_block_sample(ids, 3, 16, [0], 99)
        torch.testing.assert_close(short[0], torch.tensor([[11, 12, 21, 99]]))
        torch.testing.assert_close(short[2], torch.tensor([[False, False, False, True]]))
        torch.testing.assert_close(short[3], torch.tensor([1.0]))
        self.assertEqual(short[4], 4)
        with self.assertRaises(ValueError):
            build_block_sample(ids, 0, 2, [0], 99)
        with self.assertRaises(ValueError):
            build_block_sample(ids, 4, 2, [0], 99)
        with self.assertRaises(ValueError):
            build_block_sample(ids, 1, 0, [0], 99)
        with self.assertRaises(ValueError):
            build_block_sample(ids, 3, 16, [1], 99)
        with self.assertRaises(ValueError):
            build_block_sample(ids, 1, 2, [], 99)
        with self.assertRaises(ValueError):
            build_block_sample(ids, 1, 2, [0, 0], 99)
        with self.assertRaises(ValueError):
            build_block_sample(torch.tensor([1, 2, 3]), 1, 2, [0], 99)


if __name__ == "__main__":
    unittest.main()
