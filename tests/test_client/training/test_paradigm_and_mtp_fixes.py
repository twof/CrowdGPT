"""Regression tests for MOSAIC, MTP, registry._ce, and DUST fixes."""
import copy
import sys
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from crowdgpt.client.training import mtp as M  # noqa: E402
from crowdgpt.client.training.paradigms import dust as D  # noqa: E402
from crowdgpt.client.training.paradigms import mosaic as MO  # noqa: E402
from crowdgpt.client.training.paradigms import registry as R  # noqa: E402
from support.fake_models import _FakeModel, _batch  # noqa: E402


class _Forwarding(_FakeModel):
    def forward(self, idx):
        return F.linear(self.ln_f(self.run_blocks(self.embed(idx))), self.head_weight())


class MosaicFixesTests(unittest.TestCase):
    def test_fit_head_honors_lr_argument(self):
        torch.manual_seed(0)
        base = _Forwarding(modules=2)
        MO.attach(base, MO.MosaicConfig(slices=2, local_steps=1))
        x, y = _batch(2, 6)

        m_slow = copy.deepcopy(base)
        m_fast = copy.deepcopy(base)
        seen_lrs = []
        real_adamw = torch.optim.AdamW

        def spy_adamw(*args, **kwargs):
            opt = real_adamw(*args, **kwargs)
            seen_lrs.append(opt.param_groups[0]["lr"])
            return opt

        with mock.patch.object(torch.optim, "AdamW", side_effect=spy_adamw):
            MO.fit_head(m_slow, slices=m_slow.mosaic_splits, k=0, x=x, y=y, steps=3, lr=1e-4, loss_chunk=4)
            MO.fit_head(m_fast, slices=m_fast.mosaic_splits, k=0, x=x, y=y, steps=3, lr=5e-2, loss_chunk=4)

        self.assertEqual(seen_lrs, [1e-4, 5e-2])
        diff_slow = (m_slow.solo_heads["0"].phi.weight - base.solo_heads["0"].phi.weight).abs().max().item()
        diff_fast = (m_fast.solo_heads["0"].phi.weight - base.solo_heads["0"].phi.weight).abs().max().item()
        self.assertGreater(diff_fast, diff_slow * 5.0)

    def test_attach_places_solo_heads_on_main_device_when_embedding_differs(self):
        model = _Forwarding(modules=2)
        model.main_device = torch.device("meta")
        self.assertEqual(model.wte.weight.device.type, "cpu")
        MO.attach(model, MO.MosaicConfig(slices=2, local_steps=1))
        self.assertEqual(model.solo_heads["0"].phi.weight.device.type, "meta")

    def test_registry_mosaic_step_preserves_solo_head_updates_and_skips_engram_clone(self):
        torch.manual_seed(0)
        model = _Forwarding(modules=2)
        model.engram = nn.Module()
        model.engram.table = nn.Embedding(16, 16)
        para = R.select("mosaic", mosaic_slices=2, mosaic_local_steps=3, mosaic_inner_lr=1e-2)
        para.attach(model)
        head_before = {n: p.detach().clone() for n, p in model.solo_heads["0"].named_parameters()}
        engram_before = model.engram.table.weight.detach().clone()

        x, y = _batch(2, 6)
        loss = para.step(model, x, y, loss_chunk=4)
        self.assertTrue(loss > 0.0)
        # Slice 1 must not overwrite solo_heads.0 back to its pre-step random weights.
        moved = [
            float((p.detach() - head_before[n]).abs().max())
            for n, p in model.solo_heads["0"].named_parameters()
            if not n.startswith("skip.")
        ]
        self.assertTrue(all(v > 0.0 for v in moved), moved)
        self.assertTrue(torch.equal(model.engram.table.weight, engram_before))


class RegistryAndDustCeTests(unittest.TestCase):
    def test_registry_ce_scores_all_tokens_including_last_and_chunks_identically(self):
        g = torch.Generator().manual_seed(42)
        logits = torch.randn(2, 7, 13, generator=g, requires_grad=True)
        target = torch.randint(0, 13, (2, 7), generator=g)

        expected = F.cross_entropy(logits.reshape(-1, 13), target.reshape(-1))
        full = R._ce(logits, target, chunk=256)
        chunked = R._ce(logits, target, chunk=3)
        torch.testing.assert_close(full, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(chunked, expected, atol=1e-6, rtol=1e-6)

        # Single-token sequence (T=1) must produce a finite loss instead of NaN.
        one = R._ce(logits[:, :1, :], target[:, :1], chunk=2)
        self.assertTrue(torch.isfinite(one))
        torch.testing.assert_close(
            one, F.cross_entropy(logits[:, :1, :].reshape(-1, 13), target[:, :1].reshape(-1))
        )

        # Partial ignore_index=-100 targets match F.cross_entropy across chunk boundaries.
        masked = target.clone()
        masked[:, 1:4] = -100
        torch.testing.assert_close(
            R._ce(logits, masked, chunk=3),
            F.cross_entropy(logits.reshape(-1, 13), masked.reshape(-1)),
            atol=1e-6,
            rtol=1e-6,
        )

    def test_dust_default_loss_scores_single_token_sequence_without_dropping_last(self):
        class TinyLin(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(4, 5)

            def forward(self, x):
                return self.fc(x)

        torch.manual_seed(0)
        m = TinyLin()
        x = torch.randn(2, 1, 4)
        y = torch.randint(0, 5, (2, 1))
        loss = D.dust_step(m, x, y, cfg=D.DustConfig(population=2, sigma=0.05))
        self.assertTrue(loss == loss and loss > 0.0)
        self.assertIsNotNone(m.fc.weight.grad)
        self.assertTrue(torch.isfinite(m.fc.weight.grad).all())


class MtpLossChunkTests(unittest.TestCase):
    def test_mtp_config_rejects_non_positive_loss_chunk(self):
        with self.assertRaises(ValueError):
            M.MTPConfig(tokens=2, loss_chunk=0)
        with self.assertRaises(ValueError):
            M.MTPConfig(tokens=2, loss_chunk=-4)

    def test_mtp_loss_honors_loss_chunk_and_matches_unchunked_value_and_grads(self):
        torch.manual_seed(3)
        m_full = _Forwarding(modules=2)
        M.attach(m_full, M.MTPConfig(tokens=3, weight=0.5, loss_chunk=256))
        m_chunk = copy.deepcopy(m_full)
        x, y = _batch(2, 11)

        seen_widths = []
        real_predict = M.predict_logits

        def spy_predict(model, h, depth):
            seen_widths.append(int(h.shape[1]))
            return real_predict(model, h, depth)

        loss_full = M.mtp_loss(m_full, x, y, M.MTPConfig(tokens=3, weight=0.5, loss_chunk=256))
        loss_full.backward()

        with mock.patch.object(M, "predict_logits", side_effect=spy_predict):
            loss_chunk = M.mtp_loss(m_chunk, x, y, M.MTPConfig(tokens=3, weight=0.5, loss_chunk=4))
        loss_chunk.backward()

        self.assertTrue(seen_widths)
        self.assertTrue(all(w <= 4 for w in seen_widths), seen_widths)
        torch.testing.assert_close(loss_chunk, loss_full, atol=1e-5, rtol=1e-5)
        for k in ("1", "2", "3"):
            torch.testing.assert_close(
                m_chunk.mtp_projs[k].weight.grad,
                m_full.mtp_projs[k].weight.grad,
                atol=1e-5,
                rtol=1e-5,
            )

    def test_mtp_loss_handles_ignore_index_and_full_sequence_predict_logits_stub(self):
        torch.manual_seed(9)
        m = _Forwarding(modules=2)
        M.attach(m, M.MTPConfig(tokens=2, weight=1.0, loss_chunk=3))
        x, y = _batch(2, 9)
        y_masked = y.clone()
        y_masked[:, 2:5] = -100
        fakes = {d: torch.randn(2, 9, m.wte.weight.shape[0], requires_grad=True) for d in (1, 2)}

        with mock.patch.object(M, "predict_logits", side_effect=lambda _m, _h, d: fakes[d]):
            got = M.mtp_loss(m, x, y_masked, M.MTPConfig(tokens=2, weight=1.0, loss_chunk=3),
                             hidden=torch.zeros(2, 9, m.wte.weight.shape[1]))
        want = sum(
            F.cross_entropy(fakes[d][:, : 9 - d, :].reshape(-1, fakes[d].shape[-1]),
                            y_masked[:, d:].reshape(-1))
            for d in (1, 2)
        ) / 2.0
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)

        all_ignored = torch.full_like(y, -100)
        zero = M.mtp_loss(m, x, all_ignored, M.MTPConfig(tokens=2, weight=1.0, loss_chunk=3))
        self.assertEqual(float(zero), 0.0)


if __name__ == "__main__":
    unittest.main()
