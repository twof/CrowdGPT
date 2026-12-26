"""Regression tests for tensor-driven dimensions in _attn_chunked and _chunk_ce."""
import sys
import unittest
from pathlib import Path

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
    import torch.nn.functional as F
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from crowdgpt.client.core import config  # noqa: E402
from crowdgpt.client.model import kernels  # noqa: E402
from crowdgpt.client.training import cross_entropy  # noqa: E402


class ChunkedAttnScaleAndVocabDimTests(unittest.TestCase):
    def test_attn_chunked_scales_by_input_head_dim_not_v16_constant(self):
        # Verify forward and backward parity with SDPA for head_dims that differ from config.HEAD_DIM (96).
        for head_dim in (32, 64, 128):
            self.assertNotEqual(head_dim, config.HEAD_DIM)
            with self.subTest(head_dim=head_dim):
                g = torch.Generator().manual_seed(head_dim)
                q0 = torch.randn(2, 4, 24, head_dim, generator=g)
                k0 = torch.randn(2, 2, 24, head_dim, generator=g)
                v0 = torch.randn(2, 2, 24, head_dim, generator=g)

                q_ref, k_ref, v_ref = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
                ref = kernels._attn_sdpa_expanded(q_ref, k_ref, v_ref)
                ref.square().sum().backward()

                q_got, k_got, v_got = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
                got = kernels._attn_chunked(q_got, k_got, v_got, cs=8)
                got.square().sum().backward()

                torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(q_got.grad, q_ref.grad, atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(k_got.grad, k_ref.grad, atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(v_got.grad, v_ref.grad, atol=1e-4, rtol=1e-4)

    def test_chunk_ce_uses_weight_vocab_dim_without_mutating_config(self):
        vocab = 73
        self.assertNotEqual(vocab, config.VOCAB_SIZE)
        g = torch.Generator().manual_seed(7)
        xs = torch.randn(2, 19, 16, generator=g, requires_grad=True)
        w = torch.randn(vocab, 16, generator=g, requires_grad=True)
        ys = torch.randint(0, vocab, (2, 19), generator=g)

        got = cross_entropy._chunk_ce(xs, w, ys, pos_step=6)
        want = F.cross_entropy(F.linear(xs, w).reshape(-1, vocab).float(), ys.reshape(-1))
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
