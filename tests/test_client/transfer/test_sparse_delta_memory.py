"""Regression tests for bounded-memory chunked feeding in sparse_delta."""
import sys
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import numpy as np
    import torch
    import torch.nn as nn
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch and numpy: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from crowdgpt.client.transfer import sparse, sparse_delta, spk2  # noqa: E402


class _TinyModel(nn.Module):
    def __init__(self, wte_rows=64, dim=32, extra=256):
        super().__init__()
        self.wte = nn.Embedding(wte_rows, dim)
        self.proj = nn.Linear(dim, extra, bias=False)


class SparseDeltaChunkedFeedTests(unittest.TestCase):
    def test_spk2_chunked_streaming_is_bit_identical_and_bounds_feed_slice_size(self):
        torch.manual_seed(11)
        model = _TinyModel(wte_rows=128, dim=64, extra=96)  # wte=8192, proj=6144, total=14336
        before_params = {n: p.detach().clone() for n, p in model.named_parameters()}
        iw_bf16 = torch.cat([p.detach().reshape(-1) for _, p in model.named_parameters()]).to(torch.bfloat16)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        after_params = {n: p.detach().clone() for n, p in model.named_parameters()}
        cfg = sparse.SparseConfig(frac=0.0625, error_feedback=True)

        # Reference: single-piece feed (chunk larger than every tensor)
        res_ref = np.zeros(iw_bf16.numel(), dtype=np.float16)
        with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 10 ** 9):
            blk_ref, stats_ref = sparse_delta._spk2_base_block(model, iw_bf16, cfg, res_ref)

        # Streamed: force multi-slice streaming over wte and proj (non-multiple chunk size too)
        res_stream = np.zeros(iw_bf16.numel(), dtype=np.float16)
        seen_sizes = []
        real_feed = spk2.SPK2Writer.feed

        def spy_feed(writer, arr):
            seen_sizes.append(int(arr.size))
            return real_feed(writer, arr)

        with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 1500), \
             mock.patch.object(spk2.SPK2Writer, "feed", spy_feed):
            blk_stream, stats_stream = sparse_delta._spk2_base_block(model, iw_bf16, cfg, res_stream)

        self.assertEqual(blk_stream, blk_ref)
        self.assertEqual(stats_stream, stats_ref)
        self.assertTrue(np.array_equal(res_stream, res_ref))
        self.assertTrue(seen_sizes and max(seen_sizes) <= 1500, seen_sizes)
        # In-place subtraction must never mutate CPU float32 model parameters.
        for n, p in model.named_parameters():
            self.assertTrue(torch.equal(p.detach(), after_params[n]), n)
            self.assertFalse(torch.equal(p.detach(), before_params[n]), n)

    def test_sk1_chunked_iw_subtraction_matches_unchunked_and_preserves_cpu_fp32_weights(self):
        torch.manual_seed(17)
        model = _TinyModel(wte_rows=64, dim=32, extra=48)
        iw_bf16 = torch.cat([p.detach().reshape(-1) for _, p in model.named_parameters()]).to(torch.bfloat16)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        after_params = {n: p.detach().clone() for n, p in model.named_parameters()}
        cfg = sparse.SparseConfig(frac=0.05, error_feedback=False)

        with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 10 ** 9):
            blk_ref, stats_ref = sparse_delta._sparse_base_block(model, iw_bf16, cfg, None)
        with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 500):
            blk_chunk, stats_chunk = sparse_delta._sparse_base_block(model, iw_bf16, cfg, None)

        self.assertEqual(blk_chunk, blk_ref)
        self.assertEqual(stats_chunk, stats_ref)
        for n, p in model.named_parameters():
            self.assertTrue(torch.equal(p.detach(), after_params[n]), n)

    def test_spk2_lora_and_spk3_control_paths_match_under_small_chunk(self):
        from crowdgpt.client.training.paradigms.relora import LoRALinear
        from crowdgpt.client.transfer import spk3

        class _LoRAModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.wte = nn.Embedding(64, 32)
                self.lin = LoRALinear(nn.Linear(32, 48, bias=False), rank=2)

        torch.manual_seed(23)
        model = _LoRAModel()
        with torch.no_grad():
            model.lin.A.normal_(0.0, 0.05)
            model.lin.B.normal_(0.0, 0.05)
        iw_bf16 = torch.cat([
            model.wte.weight.detach().reshape(-1),
            model.lin.base.weight.detach().reshape(-1),
        ]).to(torch.bfloat16)
        with torch.no_grad():
            model.wte.weight.add_(0.03)
        base_before = model.lin.base.weight.detach().clone()
        cfg = sparse.SparseConfig(frac=0.0625, error_feedback=False)

        with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 10 ** 9):
            blk_ref, stats_ref = sparse_delta._spk2_base_block(model, iw_bf16, cfg, None)
        with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 300):
            blk_chunk, stats_chunk = sparse_delta._spk2_base_block(model, iw_bf16, cfg, None)

        self.assertEqual(blk_chunk, blk_ref)
        self.assertEqual(stats_chunk, stats_ref)
        self.assertTrue(torch.equal(model.lin.base.weight.detach(), base_before))

        # SPK3 protect=True keeps small control tensors intact while streaming larger ones.
        class _ControlModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.ctrl = nn.Parameter(torch.randn(16) * 0.02)
                self.big = nn.Parameter(torch.randn(4096) * 0.02)

        cm = _ControlModel()
        iw_ctrl = torch.zeros(4112, dtype=torch.bfloat16)
        # Verify spans and controls passed to spk3.pack match identically between chunked and unchunked.
        captured = []

        def fake_pack(spans, controls, body):
            captured.append((list(spans), [c.copy() for c in controls], body))
            return b"P" + body

        with mock.patch.object(spk3, "MODEL", 4112), \
             mock.patch.object(spk3, "COMPACT", 4096), \
             mock.patch.object(spk3, "CONTROLS", 16), \
             mock.patch.object(spk3, "MAX_CONTROL_SIZE", 64), \
             mock.patch.object(spk3, "pack", side_effect=fake_pack), \
             mock.patch.object(spk3, "block_bytes", side_effect=lambda: len(captured[-1][2]) + 1):
            with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 10 ** 9):
                b1, s1 = sparse_delta._spk2_base_block(cm, iw_ctrl, cfg, None, protect=True)
            with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 700):
                b2, s2 = sparse_delta._spk2_base_block(cm, iw_ctrl, cfg, None, protect=True)

        self.assertEqual(b1, b2)
        self.assertEqual(s1, s2)
        self.assertEqual(captured[0][0], [(0, 16)])
        self.assertEqual(captured[1][0], [(0, 16)])
        self.assertTrue(np.array_equal(captured[0][1][0], captured[1][1][0]))


if __name__ == "__main__":
    unittest.main()
