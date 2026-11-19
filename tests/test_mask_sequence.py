import unittest

import torch

from config import MiniDLLMConfig
from model import MiniDLLM


class MaskSequenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.config = MiniDLLMConfig(
            vocab_size=32, mask_token_id=31, d_model=16, n_layers=1,
            n_heads=2, head_dim=8, max_seq_len=8, device="cpu",
        )
        self.model = MiniDLLM(self.config)

    def test_short_full_and_noncontiguous_valid_positions(self):
        ids = torch.tensor([
            [1, 2, 3, 4, 31, 31, 31, 31],
            [5, 6, 7, 8, 9, 10, 11, 12],
            [13, 31, 14, 31, 15, 31, 16, 31],
        ])
        valid_mask = torch.tensor([
            [1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 1, 0, 1, 0, 1, 0],
        ], dtype=torch.bool)
        t = torch.tensor([0.5, 0.5, 0.75])

        masked_ids, prediction_mask = self.model.mask_sequence(ids, t, valid_mask)

        self.assertEqual(prediction_mask.dtype, torch.bool)
        self.assertTrue(torch.all(~prediction_mask | valid_mask).item())
        self.assertEqual(prediction_mask.sum(dim=1).tolist(), [2, 4, 3])
        self.assertTrue(torch.equal(masked_ids[prediction_mask],
                                    torch.full_like(ids[prediction_mask], 31)))
        self.assertTrue(torch.equal(masked_ids[~prediction_mask], ids[~prediction_mask]))

    def test_zero_and_tiny_t_still_predict(self):
        ids = torch.tensor([[1, 2, 31, 31], [3, 4, 5, 6]])
        valid_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
        _, prediction_mask = self.model.mask_sequence(
            ids, torch.tensor([0.0, 1e-8]), valid_mask)
        self.assertEqual(prediction_mask.sum(dim=1).tolist(), [1, 1])
        self.assertFalse(prediction_mask[0, 2:].any().item())

    def test_high_t_capped_by_valid_length(self):
        ids = torch.tensor([[1, 2, 3, 4, 31, 31, 31, 31],
                            [5, 6, 7, 8, 9, 10, 11, 12]])
        valid_mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0],
                                   [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
        _, prediction_mask = self.model.mask_sequence(ids, torch.ones(2), valid_mask)
        self.assertEqual(prediction_mask.sum(dim=1).tolist(), [3, 7])
        self.assertTrue(torch.all(~prediction_mask | valid_mask).item())

    def test_rejects_row_with_fewer_than_two_valid_tokens(self):
        ids = torch.tensor([[1, 31, 31, 31], [2, 3, 4, 5]])
        valid_mask = torch.tensor([[1, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "at least two valid tokens"):
            self.model.mask_sequence(ids, torch.tensor([0.5, 0.5]), valid_mask)

    def test_mixed_batch_loss_and_backward_are_finite(self):
        ids = torch.tensor([[1, 2, 3, 4, 31, 31, 31, 31],
                            [5, 6, 7, 8, 9, 10, 11, 12]])
        valid_mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0],
                                   [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
        t = torch.tensor([0.0, 0.9])
        masked_ids, prediction_mask = self.model.mask_sequence(ids, t, valid_mask)
        self.assertEqual(prediction_mask.sum(dim=1).tolist(), [1, 7])
        self.assertTrue(torch.all(~prediction_mask | valid_mask).item())
        loss = self.model.forward_loss(masked_ids, prediction_mask, ids, t)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(grad).all().item() for grad in grads))


if __name__ == "__main__":
    unittest.main()
