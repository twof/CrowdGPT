"""Fused Metal flash attention for MPS: applicability gates and numeric parity.

The gates must return None (caller falls back to SDPA) on anything the Metal
kernel does not support, and the kernel must match SDPA forward and autograd on
MPS. The MPS cases are skipped where MPS is unavailable (CI).

Run:  python3 -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import crowd_flash  # noqa: E402

MPS = torch.backends.mps.is_available()


def _t(*shape, dtype=torch.float32, dev="cpu"):
    return torch.randn(*shape, dtype=dtype, device=dev)


class GateTest(unittest.TestCase):
    def setUp(self):
        self.q = _t(1, 4, 64, 96)
        self.k = _t(1, 4, 64, 96)
        self.v = _t(1, 4, 64, 96)

    def test_cpu_falls_back(self):
        self.assertIsNone(crowd_flash.attention(self.q, self.k, self.v))

    def test_env_opt_out(self):
        with mock.patch.dict(os.environ, {"CROWDBPT_FLASH_METAL": "0"}):
            self.assertIsNone(crowd_flash.attention(self.q, self.k, self.v))

    def test_sequence_not_multiple_of_block_falls_back(self):
        q, k, v = _t(1, 4, 63, 96), _t(1, 4, 63, 96), _t(1, 4, 63, 96)
        self.assertIsNone(crowd_flash.attention(q, k, v))

    def test_other_head_dim_falls_back(self):
        q, k, v = _t(1, 4, 64, 64), _t(1, 4, 64, 64), _t(1, 4, 64, 64)
        self.assertIsNone(crowd_flash.attention(q, k, v))

    def test_half_precision_falls_back(self):
        q, k, v = _t(1, 4, 64, 96, dtype=torch.bfloat16), _t(1, 4, 64, 96, dtype=torch.bfloat16), _t(1, 4, 64, 96, dtype=torch.bfloat16)
        self.assertIsNone(crowd_flash.attention(q, k, v))

    def test_gqa_not_divisible_falls_back(self):
        q, k, v = _t(1, 5, 64, 96), _t(1, 4, 64, 96), _t(1, 4, 64, 96)
        self.assertIsNone(crowd_flash.attention(q, k, v))

    def test_non_causal_falls_back(self):
        self.assertIsNone(crowd_flash.attention(self.q, self.k, self.v, causal=False))

    def test_compile_failure_falls_back(self):
        with mock.patch.object(crowd_flash, "_usable", return_value=True), \
             mock.patch.object(crowd_flash, "_library", side_effect=RuntimeError("no metal")):
            self.assertIsNone(crowd_flash.attention(self.q, self.k, self.v))


class RopeGateTest(unittest.TestCase):
    def test_cpu_falls_back(self):
        x = _t(1, 4, 64, 96)
        self.assertIsNone(crowd_flash.rope(x, _t(64, 96), _t(64, 96)))

    def test_env_opt_out(self):
        x = _t(1, 4, 64, 96)
        with mock.patch.dict(os.environ, {"CROWDBPT_FLASH_METAL": "0"}):
            self.assertIsNone(crowd_flash.rope(x, _t(64, 96), _t(64, 96)))


@unittest.skipUnless(MPS, "needs an MPS device")
class MpsParityTest(unittest.TestCase):
    def test_rope_matches_reference(self):
        B, H, T, D = 2, 4, 64, 96
        x = _t(B, T, H, D, dev="mps").transpose(1, 2).detach().requires_grad_(True)
        ang = torch.arange(T, device="mps").float()[:, None] * (10000 ** (-torch.arange(0, D // 2, device="mps") / (D // 2)))
        cos = torch.cat((ang.cos(), ang.cos()), -1)
        sin = torch.cat((ang.sin(), ang.sin()), -1)
        y = crowd_flash.rope(x, cos, sin)
        self.assertIsNotNone(y)

        def ref_fn(xx):
            c, s = cos.view(1, 1, T, D), sin.view(1, 1, T, D)
            return xx * c + torch.cat((-xx[..., D // 2:], xx[..., :D // 2]), -1) * s

        self.assertLess(float((y - ref_fn(x)).abs().max()), 1e-5)
        g = torch.randn_like(y)
        y.backward(g)
        x2 = x.detach().clone().requires_grad_(True)
        ref_fn(x2).backward(g)
        rel = float((x.grad - x2.grad).abs().max() / x2.grad.abs().max())
        self.assertLess(rel, 1e-5)

    def test_forward_and_backward_match_sdpa(self):
        import torch.nn.functional as F
        dev = "mps"
        torch.manual_seed(0)
        B, H, KVH, T, D = 1, 4, 2, 64, 96
        # the client's native layout: [B, T, H, D] viewed as [B, H, T, D]
        q = _t(B, T, H, D, dev=dev).transpose(1, 2)
        k = _t(B, T, KVH, D, dev=dev).transpose(1, 2)
        v = _t(B, T, KVH, D, dev=dev).transpose(1, 2)

        q1, k1, v1 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        out = crowd_flash.attention(q1, k1, v1)
        self.assertIsNotNone(out)
        do = torch.randn(B, H, T, D, device=dev)
        out.backward(do.transpose(1, 2))   # out is the native [B, T, H, D] layout

        q2, k2, v2 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        ref = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True, enable_gqa=True)
        ref.backward(do)

        self.assertLess(float((out.transpose(1, 2) - ref).abs().max()), 1e-5)
        for got, want, name in ((q1.grad, q2.grad, "dq"), (k1.grad, k2.grad, "dk"), (v1.grad, v2.grad, "dv")):
            rel = float((got - want).abs().max() / want.abs().max())
            self.assertLess(rel, 1e-4, name)


if __name__ == "__main__":
    unittest.main()
