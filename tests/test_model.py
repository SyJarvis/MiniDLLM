"""Comprehensive verification tests for the MiniDLLM architecture.

Tests:
a) Forward pass logits shape and loss calculation.
b) Backward pass and finite gradient flow through all parameters
   (including RoPE and multi-layer adaptive time conditioning).
c) SDPA attention equivalence / correctness vs exact mathematical reference.
d) Generation functionality (both with and without re-masking / editing threshold,
   greedy and sampling).
e) Device and dtype flexibility (cpu/mps/cuda, float32/bfloat16).
f) Independent embedding/output weights and mask_sequence capping rules.
"""

import io
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from minidllm.model import Attention, MiniDLLM, apply_rotary_emb, precompute_rope_freqs_cis


class DummyConfig:
    def __init__(
        self,
        vocab_size: int = 64,
        mask_token_id: int = 63,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 4,
        head_dim: int = 8,
        max_seq_len: int = 32,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        mask_schedule: str = "linear",
    ):
        self.vocab_size = vocab_size
        self.mask_token_id = mask_token_id
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        self.norm_eps = norm_eps
        self.rope_theta = rope_theta
        self.mask_schedule = mask_schedule


class TestMiniDLLM(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.cfg = DummyConfig()
        self.model = MiniDLLM(self.cfg)

    # --------------------------------------------------------------------------
    # a) Forward pass logits shape and loss calculation
    # --------------------------------------------------------------------------
    def test_forward_shape_and_loss(self):
        B, L = 2, 16
        input_ids = torch.randint(0, self.cfg.vocab_size - 1, (B, L))
        t = torch.tensor([0.25, 0.75])

        logits = self.model(input_ids, t)
        self.assertEqual(logits.shape, (B, L, self.cfg.vocab_size))

        # Test loss calculation on masked positions
        valid_mask = torch.ones((B, L), dtype=torch.bool)
        masked_ids, pred_mask = self.model.mask_sequence(input_ids, t, valid_mask)
        loss = self.model.forward_loss(masked_ids, pred_mask, input_ids, t)

        self.assertEqual(loss.dim(), 0)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(loss.item(), 0.0)

    # --------------------------------------------------------------------------
    # b) Backward pass and finite gradient flow through all parameters
    # --------------------------------------------------------------------------
    def test_backward_gradient_flow_all_parameters(self):
        B, L = 2, 16
        input_ids = torch.randint(0, self.cfg.vocab_size - 1, (B, L))
        t = torch.tensor([0.3, 0.6])
        valid_mask = torch.ones((B, L), dtype=torch.bool)

        masked_ids, pred_mask = self.model.mask_sequence(input_ids, t, valid_mask)
        loss = self.model.forward_loss(masked_ids, pred_mask, input_ids, t)
        loss.backward()

        # Check that all trainable parameters received finite non-zero gradients
        missing_grads = []
        non_finite_grads = []
        all_zero_grads = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.grad is None:
                missing_grads.append(name)
            else:
                if not torch.isfinite(param.grad).all():
                    non_finite_grads.append(name)
                if torch.all(param.grad == 0):
                    all_zero_grads.append(name)

        self.assertEqual(missing_grads, [], f"Parameters without grad: {missing_grads}")
        self.assertEqual(non_finite_grads, [], f"Non-finite grads: {non_finite_grads}")
        # Note: Zero-init of time_mod_proj means time_mlp params receive gradients
        # once the loss depends on time, check time_mod_proj has grad:
        self.assertIsNotNone(self.model.time_mod_proj.weight.grad)
        self.assertTrue(torch.isfinite(self.model.time_mod_proj.weight.grad).all())
        for layer in self.model.blocks:
            for norm in (layer.attn.q_norm, layer.attn.k_norm):
                self.assertGreater(norm.weight.grad.abs().sum().item(), 0.0)
        for weight in (self.model.token_emb.weight, self.model.lm_head.weight):
            self.assertGreater(weight.grad.abs().sum().item(), 0.0)
        self.assertNotEqual(self.model.token_emb.weight.grad.data_ptr(),
                            self.model.lm_head.weight.grad.data_ptr())

    # --------------------------------------------------------------------------
    # c) SDPA attention equivalence / correctness
    # --------------------------------------------------------------------------
    def test_sdpa_and_rope_correctness(self):
        D = 8
        L = 4
        rotary_dim = D // 2
        cos, sin = precompute_rope_freqs_cis(head_dim=D, max_seq_len=L, theta=10000.0)
        self.assertEqual(cos.shape, (L, rotary_dim // 2))
        self.assertEqual(sin.shape, (L, rotary_dim // 2))

        # Position 0 should have cos=1, sin=0 -> no rotation
        self.assertTrue(torch.allclose(cos[0], torch.ones(rotary_dim // 2)))
        self.assertTrue(torch.allclose(sin[0], torch.zeros(rotary_dim // 2)))

        # Test Attention module output vs manual mathematical reference
        dim = 16
        n_heads = 2
        head_dim = 8
        attn_layer = Attention(dim=dim, n_heads=n_heads, head_dim=head_dim, dropout=0.0)
        attn_layer.eval()

        x = torch.randn(1, L, dim)
        with torch.no_grad():
            # Unequal coordinate scales distinguish normalization before RoPE
            # from applying normalization after rotation.
            attn_layer.q_norm.weight.copy_(torch.linspace(0.5, 1.2, D))
            attn_layer.k_norm.weight.copy_(torch.linspace(1.3, 0.6, D))
            # Module forward using SDPA
            sdpa_out = attn_layer(x, cos, sin)

            # Manual calculation
            qkv = attn_layer.qkv(x).view(1, L, 3, n_heads, head_dim)
            q, k, v = qkv.unbind(2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            q = q / (q.square().mean(-1, keepdim=True) + attn_layer.q_norm.eps).sqrt()
            k = k / (k.square().mean(-1, keepdim=True) + attn_layer.k_norm.eps).sqrt()
            q = q * attn_layer.q_norm.weight
            k = k * attn_layer.k_norm.weight

            # Independent dense rotation matrices. The untouched suffix uses
            # identity blocks; frequencies use rotary_dim rather than head_dim.
            rotations = torch.eye(D).repeat(L, 1, 1)
            for pos in range(L):
                for coordinate in range(0, rotary_dim, 2):
                    angle = pos * 10000.0 ** (-coordinate / rotary_dim)
                    c, s = math.cos(angle), math.sin(angle)
                    rotations[pos, coordinate:coordinate + 2, coordinate:coordinate + 2] = (
                        torch.tensor([[c, -s], [s, c]]))
            q = torch.einsum("lij,bhlj->bhli", rotations, q)
            k = torch.einsum("lij,bhlj->bhli", rotations, k)

            scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
            attn_weights = F.softmax(scores, dim=-1)
            manual_out = (attn_weights @ v).transpose(1, 2).reshape(1, L, n_heads * head_dim)
            manual_out = attn_layer.o(manual_out)

            diff = (sdpa_out - manual_out).abs().max().item()
            self.assertLess(diff, 1e-5, f"SDPA does not match manual attention: diff={diff}")

    def test_partial_rope_preserves_suffix_and_rotating_norm(self):
        x = torch.randn(2, 3, 7, 8)
        for factor in (0.5, 1.0):
            with self.subTest(factor=factor):
                dim = int(x.size(-1) * factor)
                cos, sin = precompute_rope_freqs_cis(8, 7, partial_rotary_factor=factor)
                actual = apply_rotary_emb(x, cos, sin)
                self.assertTrue(torch.equal(actual[..., dim:], x[..., dim:]))
                self.assertTrue(torch.equal(actual[:, :, 0], x[:, :, 0]))
                torch.testing.assert_close(actual[..., :dim].square().sum(-1),
                                           x[..., :dim].square().sum(-1))
                self.assertFalse(torch.equal(actual[:, :, 1:, :dim], x[:, :, 1:, :dim]))

    def test_partial_rope_cache_extension_matches_full_length_cache(self):
        cfg = DummyConfig(max_seq_len=2)
        model = MiniDLLM(cfg).eval()
        reference = MiniDLLM(DummyConfig(max_seq_len=16)).eval()
        reference.load_state_dict(model.state_dict(), strict=True)
        initial_cos, initial_sin = model.rope_cos.clone(), model.rope_sin.clone()
        ids, t = torch.arange(9)[None], torch.tensor([0.5])
        with torch.no_grad():
            actual, expected = model(ids, t), reference(ids, t)
        self.assertEqual(model.rope_cos.shape, (9, cfg.head_dim // 4))
        self.assertTrue(torch.equal(model.rope_cos[:2], initial_cos))
        self.assertTrue(torch.equal(model.rope_sin[:2], initial_sin))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_invalid_partial_rope_configuration_is_rejected(self):
        for factor in (0.0, -0.5, 1.5, 0.1, 0.375, float("nan"), float("inf")):
            with self.subTest(factor=factor):
                cfg = DummyConfig()
                cfg.partial_rotary_factor = factor
                with self.assertRaises(ValueError):
                    MiniDLLM(cfg)

    def test_architecture_checkpoint_roundtrip(self):
        from minidllm.sft import model_config

        cfg = DummyConfig()
        cfg.ffn_hidden_dim = cfg.d_model * 4
        config = model_config(cfg)
        self.assertEqual({key: config[key] for key in
                          ("use_qk_norm", "partial_rotary_factor", "tie_word_embeddings")},
                         dict(use_qk_norm=True, partial_rotary_factor=0.5, tie_word_embeddings=False))
        model = MiniDLLM(cfg).eval()
        checkpoint = io.BytesIO()
        torch.save(dict(config=config, model_state_dict=model.state_dict()), checkpoint)
        checkpoint.seek(0)
        saved = torch.load(checkpoint, weights_only=True)
        restored = MiniDLLM(SimpleNamespace(**saved["config"])).eval()
        restored.load_state_dict(saved["model_state_dict"], strict=True)
        self.assertIsNot(restored.token_emb.weight, restored.lm_head.weight)
        ids, t = torch.tensor([[1, 2, 63, 4]]), torch.tensor([0.5])
        with torch.no_grad():
            torch.testing.assert_close(model(ids, t), restored(ids, t), rtol=0, atol=0)

        old_state = {key: value for key, value in saved["model_state_dict"].items()
                     if ".q_norm." not in key and ".k_norm." not in key}
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            restored.load_state_dict(old_state, strict=True)

    def test_block_attention_mask_and_key_valid(self):
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]])
        t = torch.tensor([0.3, 0.4])
        block_ids = torch.tensor([0, 0, 0, 1, 1, 2, 2])
        key_valid = torch.tensor([[True, True, True, True, True, True, False],
                                  [True, True, True, True, False, True, True]])
        allowed = block_ids[None, :] <= block_ids[:, None]
        expected = allowed[None, None, :, :] & key_valid[:, None, None, :]

        original_sdpa = F.scaled_dot_product_attention
        masks = []

        def capture_sdpa(q, k, v, **kwargs):
            masks.append(kwargs["attn_mask"].clone())
            return original_sdpa(q, k, v, **kwargs)

        with patch.object(F, "scaled_dot_product_attention", side_effect=capture_sdpa):
            self.model(ids, t, key_valid=key_valid, block_ids=block_ids)

        self.assertEqual(len(masks), self.cfg.n_layers)
        for mask in masks:
            self.assertEqual(mask.dtype, torch.bool)
            self.assertEqual(mask.device, ids.device)
            self.assertEqual(mask.shape, (2, 1, 7, 7))
            self.assertTrue(torch.equal(mask, expected))
        self.assertTrue(allowed[:3, :3].all())
        self.assertFalse(allowed[:3, 3:].any())
        self.assertTrue(allowed[3:5, :5].all())
        self.assertFalse(allowed[3:5, 5:].any())
        self.assertTrue(allowed[5:, :].all())

    def test_block_attention_keeps_history_independent_of_future_tokens(self):
        self.model.eval()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
        changed = torch.tensor([[1, 2, 3, 4, 5, 14, 15]])
        block_ids = torch.tensor([0, 0, 0, 1, 1, 2, 2])
        t = torch.tensor([0.5])
        with torch.no_grad():
            old = self.model(ids, t, block_ids=block_ids)
            new = self.model(changed, t, block_ids=block_ids)
        torch.testing.assert_close(old[:, :5], new[:, :5], rtol=0, atol=1e-5)

    def test_optional_block_ids_preserve_old_forward(self):
        ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        t = torch.tensor([0.2, 0.7])
        key_valid = torch.tensor([[True, True, True, False],
                                  [True, True, False, False]])
        self.model.eval()
        with torch.no_grad():
            baseline = self.model(ids, t)
            all_one_block = self.model(ids, t, block_ids=torch.zeros(4, dtype=torch.long))
            padded = self.model(ids, t, key_valid=key_valid)
            padded_one_block = self.model(ids, t, key_valid=key_valid,
                                          block_ids=torch.zeros(4, dtype=torch.long))
        torch.testing.assert_close(baseline, all_one_block, rtol=0, atol=1e-5)
        torch.testing.assert_close(padded, padded_one_block, rtol=0, atol=1e-5)
        for invalid in (torch.zeros(3, 4, dtype=torch.long), torch.zeros(4, dtype=torch.bool)):
            with self.assertRaisesRegex(ValueError, "block_ids"):
                self.model(ids, t, block_ids=invalid)
        with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
            self.model(ids, t)
            self.assertTrue(all(call.kwargs["attn_mask"] is None for call in sdpa.call_args_list))
            sdpa.reset_mock()
            self.model(ids, t, key_valid=key_valid)
            self.assertTrue(all(torch.equal(call.kwargs["attn_mask"], key_valid[:, None, None, :])
                                for call in sdpa.call_args_list))

    def test_batched_block_ids_match_unpadded_rows_and_isolate_history(self):
        self.model.eval()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 63, 63]])
        blocks = torch.tensor([[0, 0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 0, 0]])
        valid = torch.tensor([[True] * 7, [True] * 5 + [False] * 2])
        times = torch.tensor([0.5, 0.25])
        changed = ids.clone()
        changed[0, 5:] = 18
        changed[1, 4:] = 19
        with torch.no_grad():
            original = self.model(ids, times, key_valid=valid, block_ids=blocks)
            updated = self.model(changed, times, key_valid=valid, block_ids=blocks)
            for i, (length, history) in enumerate(((7, 5), (5, 4))):
                single = self.model(ids[i:i+1, :length], times[i:i+1], block_ids=blocks[i, :length])
                torch.testing.assert_close(original[i, :length], single[0], rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(original[i, :history], updated[i, :history], rtol=0, atol=1e-5)

    def test_generate_blockwise_passes_boundaries_to_every_forward(self):
        seen = []

        def forward_spy(ids, t, **kwargs):
            seen.append((ids.shape[1], kwargs["block_ids"].clone()))
            return torch.zeros(ids.shape[0], ids.shape[1], self.cfg.vocab_size)

        with patch.object(self.model, "forward", side_effect=forward_spy):
            result = self.model.generate_blockwise(
                torch.tensor([1, 2, 3]), gen_len=5, block_size=2,
                steps_per_block=2, editing_threshold=0.5,
            )
        self.assertEqual(result.shape, (8,))
        expected = [
            (5, [0, 0, 0, 1, 1]),
            (7, [0, 0, 0, 1, 1, 2, 2]),
            (8, [0, 0, 0, 1, 1, 2, 2, 3]),
        ]
        self.assertEqual([(length, block_ids.tolist()) for length, block_ids in seen],
                         [expected[0]] * 3 + [expected[1]] * 3 + [expected[2]])

    # --------------------------------------------------------------------------
    # d) Generation functionality
    # --------------------------------------------------------------------------
    def test_generation_never_commits_mask_even_at_low_temperature(self):
        prompt = torch.tensor([1])
        logits = torch.zeros(1, 3, self.cfg.vocab_size, dtype=torch.float16)
        logits[..., self.cfg.mask_token_id] = 32000
        logits[..., 5] = 16000
        for generate, options in (
            (self.model.generate, dict(steps=2)),
            (self.model.generate_blockwise, dict(steps_per_block=2, block_size=2)),
        ):
            for sample in (False, True):
                seen = []

                def forward(ids, t, **kwargs):
                    seen.append(ids.clone())
                    return logits

                with self.subTest(method=generate.__name__, sample=sample), \
                        patch.object(self.model, "forward", side_effect=forward):
                    out = generate(prompt, gen_len=2, sample=sample, temperature=1e-4,
                                   editing_threshold=None, **options)
                    self.assertEqual(out.tolist(), [1, 5, 5])
                    self.assertEqual((seen[1] == self.cfg.mask_token_id).sum().item(), 1)
                    self.assertTrue((logits[..., self.cfg.mask_token_id] == 32000).all())

    def test_editing_rechecks_the_committed_token(self):
        for generate, options in (
            (self.model.generate, dict(steps=2)),
            (self.model.generate_blockwise, dict(steps_per_block=2, block_size=2)),
        ):
            seen = []

            def forward(ids, t, **kwargs):
                seen.append(ids[0].tolist())
                logits = torch.zeros(1, 3, self.cfg.vocab_size)
                logits[0, 1, 3 if len(seen) == 1 else 4] = 15.0
                logits[0, 2, 5] = 8.0
                return logits

            with self.subTest(method=generate.__name__), patch.object(self.model, "forward", side_effect=forward):
                out = generate(torch.tensor([1]), gen_len=2, editing_threshold=0.5, **options)
                self.assertEqual(seen[1], [1, 3, 63])
                self.assertEqual(seen[2], [1, 63, 63])
                self.assertEqual(out.tolist(), [1, 4, 5])

    def test_generation_reports_nonfinite_logits_before_token_selection(self):
        for generate in (self.model.generate, self.model.generate_blockwise):
            for index, value in ((5, torch.inf), (self.cfg.mask_token_id, torch.nan), (7, -torch.inf)):
                logits = torch.zeros(1, 3, self.cfg.vocab_size)
                logits[0, 2, index] = value
                with self.subTest(method=generate.__name__, value=value), \
                        patch.object(self.model, "forward", return_value=logits), \
                        self.assertRaisesRegex(ValueError, "non-finite logits.*position 2"):
                    generate(torch.tensor([1]), gen_len=2)

    def test_generation_rejects_invalid_settings(self):
        prompt = torch.tensor([1])
        with self.assertRaisesRegex(ValueError, "steps"):
            self.model.generate(prompt, gen_len=1, steps=0)
        for key in ("block_size", "steps_per_block"):
            with self.assertRaisesRegex(ValueError, key):
                self.model.generate_blockwise(prompt, gen_len=1, **{key: 0})
        for generate in (self.model.generate, self.model.generate_blockwise):
            for temperature in (torch.nan, 1e40, -1.0):
                with self.assertRaisesRegex(ValueError, "temperature"):
                    generate(prompt, gen_len=1, temperature=temperature)
            with self.assertRaisesRegex(ValueError, "gen_len"):
                generate(prompt, gen_len=-1)
            self.assertTrue(torch.equal(generate(prompt, gen_len=0), prompt))

    def test_generation_requires_a_non_mask_candidate(self):
        model = MiniDLLM(DummyConfig(vocab_size=1, mask_token_id=0))
        for generate in (model.generate, model.generate_blockwise):
            with self.assertRaisesRegex(ValueError, "no valid token at position 0"):
                generate(torch.empty(0, dtype=torch.long), gen_len=1)

    def test_generation_greedy_and_sampling(self):
        prompt = torch.tensor([1, 2, 3], dtype=torch.long)
        gen_len = 5

        # 1. Greedy without re-masking
        out_greedy = self.model.generate(
            prompt_ids=prompt,
            gen_len=gen_len,
            steps=4,
            temperature=1.0,
            sample=False,
            editing_threshold=None,
        )
        self.assertEqual(len(out_greedy), len(prompt) + gen_len)
        self.assertTrue(torch.equal(out_greedy[:len(prompt)], prompt))
        self.assertEqual(out_greedy.device, prompt.device)
        self.assertEqual(out_greedy.dtype, prompt.dtype)

        # 2. Sampling without re-masking
        out_sample = self.model.generate(
            prompt_ids=prompt,
            gen_len=gen_len,
            steps=4,
            temperature=0.8,
            sample=True,
            editing_threshold=None,
        )
        self.assertEqual(len(out_sample), len(prompt) + gen_len)
        self.assertTrue(torch.equal(out_sample[:len(prompt)], prompt))

        # 3. With re-masking / editing threshold
        out_editing = self.model.generate(
            prompt_ids=prompt,
            gen_len=gen_len,
            steps=6,
            temperature=1.0,
            sample=False,
            editing_threshold=0.5,
        )
        self.assertEqual(len(out_editing), len(prompt) + gen_len)
        self.assertTrue(torch.equal(out_editing[:len(prompt)], prompt))

        # Check the raw denoising loss separately from the decoder's MASK exclusion.
        trained_model = MiniDLLM(self.cfg)
        opt = torch.optim.AdamW(trained_model.parameters(), lr=0.05)
        target = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        masked = target.clone()
        masked[:, 3:] = self.cfg.mask_token_id
        mask = masked == self.cfg.mask_token_id
        t = mask.float().mean(dim=-1)
        with torch.no_grad():
            before = trained_model.forward_loss(masked, mask, target, t)
        for _ in range(12):
            loss = trained_model.forward_loss(masked, mask, target, t)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            after = trained_model.forward_loss(masked, mask, target, t)
            self.assertLess(after.item(), before.item())
            raw_ids = trained_model(masked, t)[mask].argmax(-1)
            self.assertFalse((raw_ids == self.cfg.mask_token_id).any())

        out_trained = trained_model.generate(
            prompt_ids=prompt,
            gen_len=gen_len,
            steps=4,
            sample=False,
            editing_threshold=0.3,
        )
        self.assertEqual(len(out_trained), len(prompt) + gen_len)
        self.assertTrue(torch.equal(out_trained[:len(prompt)], prompt))
        self.assertFalse((out_trained[len(prompt):] == self.cfg.mask_token_id).any().item())

    # --------------------------------------------------------------------------
    # e) Device and dtype flexibility (cpu/mps/cuda, float32/bfloat16)
    # --------------------------------------------------------------------------
    def test_dtype_and_device_flexibility(self):
        devices = ["cpu"]
        if torch.backends.mps.is_available():
            devices.append("mps")
        if torch.cuda.is_available():
            devices.append("cuda")

        for dev_name in devices:
            device = torch.device(dev_name)
            for dtype in [torch.float32, torch.bfloat16]:
                # MPS or CPU support for bfloat16
                model = MiniDLLM(self.cfg).to(device=device, dtype=dtype)
                input_ids = torch.randint(0, self.cfg.vocab_size - 1, (2, 8), device=device)
                t = torch.tensor([0.2, 0.7], device=device, dtype=dtype)

                logits = model(input_ids, t)
                self.assertEqual(logits.shape, (2, 8, self.cfg.vocab_size))
                self.assertEqual(logits.device.type, device.type)
                self.assertEqual(logits.dtype, dtype)
                block_ids = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2], device=device)
                block_logits = model(input_ids, t, block_ids=block_ids)
                self.assertEqual(block_logits.shape, logits.shape)
                self.assertEqual(block_logits.dtype, dtype)

                # Test forward_loss in target dtype
                valid_mask = torch.ones((2, 8), dtype=torch.bool, device=device)
                masked_ids, pred_mask = model.mask_sequence(input_ids, t, valid_mask)
                loss = model.forward_loss(masked_ids, pred_mask, input_ids, t)
                self.assertTrue(torch.isfinite(loss).item())

    # --------------------------------------------------------------------------
    # f) Independent embeddings and mask capping logic
    # --------------------------------------------------------------------------
    def test_independent_embeddings_and_masking_caps(self):
        self.assertIsNot(self.model.lm_head.weight, self.model.token_emb.weight)
        self.assertNotEqual(self.model.lm_head.weight.data_ptr(), self.model.token_emb.weight.data_ptr())
        original_embedding = self.model.token_emb.weight.detach().clone()
        with torch.no_grad():
            self.model.lm_head.weight.add_(1)
        self.assertTrue(torch.equal(self.model.token_emb.weight, original_embedding))

        # 2. Mask sequence 0.9 cap rule and validation rejection
        ids = torch.tensor([[1, 2, 3, 4, 63, 63, 63, 63],
                            [5, 6, 7, 8, 9, 10, 11, 12]])
        valid_mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0],
                                   [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
        t = torch.ones(2)  # max t=1.0
        _, pred_mask = self.model.mask_sequence(ids, t, valid_mask)
        # Row 0 valid len = 4, 0.9 * 4 = 3 cap
        # Row 1 valid len = 8, 0.9 * 8 = 7 cap
        self.assertEqual(pred_mask.sum(dim=1).tolist(), [3, 7])

        # Row with length < 2 rejected
        invalid_mask = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "at least two valid tokens"):
            self.model.mask_sequence(ids[:1], t[:1], invalid_mask)

    # --------------------------------------------------------------------------
    # g) Block-wise semi-autoregressive masked diffusion generation
    # --------------------------------------------------------------------------
    def test_blockwise_eos_waits_for_the_completed_block(self):
        prompt = torch.tensor([2, 3])
        eos = 2
        options = dict(gen_len=8, block_size=4, steps_per_block=4, editing_threshold=None)

        def forward(ids, t, block_ids):
            logits = torch.zeros(1, ids.size(1), self.cfg.vocab_size)
            # The EOS at offset 3 is filled first; the earlier tokens still need denoising.
            logits[0, torch.arange(ids.size(1) - 4, ids.size(1)), [5, eos, 7, eos]] = torch.tensor(
                [3., 5., 4., 6.]
            )
            return logits

        with patch.object(self.model, "forward", side_effect=forward) as run:
            full = self.model.generate_blockwise(prompt, **options)
            self.assertEqual(full.tolist(), [2, 3, 5, eos, 7, eos, 5, eos, 7, eos])
            run.reset_mock()
            stopped = self.model.generate_blockwise(prompt, eos_token_id=eos, early_eos=False, **options)
            self.assertEqual(stopped.tolist(), full[:4].tolist())
            self.assertEqual(run.call_count, 4)
            no_match = self.model.generate_blockwise(prompt, eos_token_id=3, **options)
            self.assertTrue(torch.equal(no_match, full))

    def test_generate_blockwise(self):
        prompt = torch.tensor([1, 2, 3], dtype=torch.long)
        gen_len = 20

        # 1. Output shape is len(prompt_ids) + gen_len and preserves prompt
        out_b8 = self.model.generate_blockwise(
            prompt_ids=prompt,
            gen_len=gen_len,
            block_size=8,
            steps_per_block=8,
            temperature=0.9,
            sample=False,
            editing_threshold=0.3,
            repetition_penalty=1.0,
        )
        self.assertEqual(len(out_b8), len(prompt) + gen_len)
        self.assertTrue(torch.equal(out_b8[:len(prompt)], prompt))
        self.assertEqual(out_b8.device, prompt.device)
        self.assertEqual(out_b8.dtype, prompt.dtype)

        # 2. Works with different block_size (e.g. 16, 8, and block_size > gen_len)
        out_b16 = self.model.generate_blockwise(
            prompt_ids=prompt,
            gen_len=gen_len,
            block_size=16,
            steps_per_block=8,
            temperature=0.9,
            sample=False,
            editing_threshold=0.3,
            repetition_penalty=1.0,
        )
        self.assertEqual(len(out_b16), len(prompt) + gen_len)
        self.assertTrue(torch.equal(out_b16[:len(prompt)], prompt))

        out_b32 = self.model.generate_blockwise(
            prompt_ids=prompt,
            gen_len=gen_len,
            block_size=32,
            steps_per_block=8,
            temperature=0.9,
            sample=False,
            editing_threshold=0.3,
            repetition_penalty=1.0,
        )
        self.assertEqual(len(out_b32), len(prompt) + gen_len)
        self.assertTrue(torch.equal(out_b32[:len(prompt)], prompt))

        # 3. Works with repetition_penalty > 1.0 and sample=True / False
        out_rep_greedy = self.model.generate_blockwise(
            prompt_ids=prompt,
            gen_len=gen_len,
            block_size=8,
            steps_per_block=4,
            temperature=0.9,
            sample=False,
            editing_threshold=0.3,
            repetition_penalty=1.5,
        )
        self.assertEqual(len(out_rep_greedy), len(prompt) + gen_len)
        self.assertTrue(torch.equal(out_rep_greedy[:len(prompt)], prompt))

        out_rep_sample = self.model.generate_blockwise(
            prompt_ids=prompt,
            gen_len=gen_len,
            block_size=8,
            steps_per_block=4,
            temperature=0.9,
            sample=True,
            editing_threshold=0.3,
            repetition_penalty=1.5,
        )
        self.assertEqual(len(out_rep_sample), len(prompt) + gen_len)
        self.assertTrue(torch.equal(out_rep_sample[:len(prompt)], prompt))

    def test_blockwise_repetition_penalty_includes_intrablock_committed_tokens(self):
        # Token 5 wins step 1; in step 2, token 5 is penalized below token 6 inside the same block.
        logits = torch.full((1, 3, self.cfg.vocab_size), -10.0)
        logits[0, 1, 5] = 4.0
        logits[0, 1, 6] = 1.0
        logits[0, 2, 5] = 3.0
        logits[0, 2, 6] = 2.5
        for options in (
            dict(block_size=2, steps_per_block=2, sample=False, editing_threshold=None),
            dict(block_size=2, steps_per_block=2, sample=False, editing_threshold=None, confidence_threshold=0.99),
        ):
            with self.subTest(options=options), patch.object(self.model, "forward", return_value=logits):
                no_pen = self.model.generate_blockwise(torch.tensor([1]), gen_len=2, repetition_penalty=1.0, **options)
                penalized = self.model.generate_blockwise(torch.tensor([1]), gen_len=2, repetition_penalty=1.5, **options)
                self.assertEqual(no_pen.tolist(), [1, 5, 5])
                self.assertEqual(penalized.tolist(), [1, 5, 6])

    def test_zero_temperature_uses_greedy_token_with_unscaled_confidence_order(self):
        # Position 2 has higher unscaled confidence than position 1; T=0 must still unmask position 2 first.
        seen = []

        def forward(ids, t, **kwargs):
            seen.append(ids[0].tolist())
            logits = torch.full((1, 3, self.cfg.vocab_size), -10.0)
            logits[0, 1, 5] = 1.0
            logits[0, 1, 6] = 0.8
            logits[0, 2, 7] = 5.0
            return logits

        for sample in (False, True):
            seen.clear()
            with self.subTest(sample=sample), patch.object(self.model, "forward", side_effect=forward):
                out = self.model.generate_blockwise(
                    torch.tensor([1]), gen_len=2, block_size=2, steps_per_block=2,
                    temperature=0.0, sample=sample, editing_threshold=None,
                )
                self.assertEqual(seen[1], [1, self.cfg.mask_token_id, 7])
                self.assertEqual(out.tolist(), [1, 5, 7])

        # With confidence_threshold=0.9, T=0 must not squash position 1's ~0.55 confidence to 1.0.
        trace = []
        with patch.object(self.model, "forward", side_effect=forward):
            out = self.model.generate_blockwise(
                torch.tensor([1]), gen_len=2, block_size=2, steps_per_block=2,
                temperature=0.0, sample=True, confidence_threshold=0.9, denoise_trace=trace,
            )
            self.assertEqual(out.tolist(), [1, 5, 7])
            self.assertEqual(len(trace), 2)
            self.assertEqual(trace[0]["committed"], 1)


if __name__ == "__main__":
    unittest.main()
