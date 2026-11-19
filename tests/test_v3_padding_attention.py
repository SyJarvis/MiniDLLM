import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from pretrain_v2 import load_minidllm_v2


class TestPaddingAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        cfg = SimpleNamespace(
            vocab_size=32, mask_token_id=31, d_model=16, n_layers=2,
            n_heads=2, head_dim=8, max_seq_len=8, dropout=0.0,
        )
        self.model = load_minidllm_v2()(cfg).eval()
        self.t = torch.tensor([0.6, 0.6])

    def test_v2_unmasked_inference_and_all_true_mask(self):
        ids = torch.tensor([[1, 31, 3], [4, 5, 6]])
        with mock.patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
            with torch.no_grad():
                original = self.model(ids, self.t)
            self.assertEqual(sdpa.call_count, 2)
            self.assertTrue(all(call.kwargs["attn_mask"] is None for call in sdpa.call_args_list))
        with torch.no_grad():
            explicit_none = self.model(ids, self.t, key_valid=None)
            all_true = self.model(ids, self.t, key_valid=torch.ones_like(ids, dtype=torch.bool))
        self.assertEqual(original.shape, (2, 3, 32))
        torch.testing.assert_close(original, explicit_none, rtol=0, atol=0)
        torch.testing.assert_close(original, all_true, rtol=1e-5, atol=1e-5)

    def test_padded_batch_logits_and_padding_contents(self):
        ids = torch.tensor([[1, 31, 3, 31, 31], [7, 8, 9, 10, 11]])
        valid = torch.tensor([[True, True, True, False, False], [True] * 5])
        with torch.no_grad():
            short = self.model(ids[:1, :3], self.t[:1])
            padded = self.model(ids, self.t, key_valid=valid)
            changed = ids.clone()
            changed[0, 3:] = torch.tensor([12, 13])
            changed_logits = self.model(changed, self.t, key_valid=valid)
            second = self.model(ids[1:], self.t[1:])
        torch.testing.assert_close(short, padded[:1, :3], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(second, padded[1:], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(padded[valid], changed_logits[valid], rtol=1e-5, atol=1e-5)

    def test_parameter_gradients_match_unpadded_sample(self):
        ids = torch.tensor([[1, 31, 3, 31, 31]])
        valid = torch.tensor([[True, True, True, False, False]])
        params = tuple(self.model.parameters())
        short_grads = torch.autograd.grad(self.model(ids[:, :3], self.t[:1]).square().sum(), params)
        padded_grads = torch.autograd.grad(
            self.model(ids, self.t[:1], key_valid=valid)[:, :3].square().sum(), params
        )
        for short, padded in zip(short_grads, padded_grads):
            torch.testing.assert_close(short, padded, rtol=1e-4, atol=1e-5)

    def test_all_mask_tokens_are_valid_keys(self):
        ids = torch.full((1, 4), 31, dtype=torch.long)
        with torch.no_grad():
            short = self.model(ids[:, :2], self.t[:1])
            padded = self.model(ids, self.t[:1], key_valid=torch.tensor([[True, True, False, False]]))
            all_valid = self.model(ids[:, :2], self.t[:1], key_valid=torch.ones((1, 2), dtype=torch.bool))
        torch.testing.assert_close(short, padded[:, :2], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(short, all_valid, rtol=1e-5, atol=1e-5)
        self.assertTrue(torch.isfinite(padded).all().item())

    def test_key_valid_validation(self):
        ids = torch.tensor([[1, 2], [3, 4]])
        for invalid in (torch.ones(2, 2, dtype=torch.int64),
                        torch.ones(2, 1, dtype=torch.bool),
                        torch.ones(2, 2, 1, dtype=torch.bool)):
            with self.subTest(shape=tuple(invalid.shape), dtype=invalid.dtype):
                with self.assertRaisesRegex(ValueError, "bool tensor of shape"):
                    self.model(ids, self.t, key_valid=invalid)
        with self.assertRaisesRegex(ValueError, "at least one true key per row"):
            self.model(ids, self.t, key_valid=torch.tensor([[True, False], [False, False]]))


if __name__ == "__main__":
    unittest.main()
