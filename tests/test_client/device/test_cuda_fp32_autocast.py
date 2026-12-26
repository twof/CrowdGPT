"""Pre-Ampere NVIDIA CUDA GPUs (sm < 8.0) prefer fp32: bf16 there is software-emulated.

PyTorch 2.4+ defaults ``torch.cuda.is_bf16_supported()`` to ``including_emulation=True``,
returning ``True`` even on Pascal (sm_61) and Turing (sm_75). Measured on GTX 1080 Ti
(sm_61, PyTorch 2.5.1+cu124): neither Flash nor Mem-Efficient SDPA supports bf16 below sm_80,
so SDPA falls back to ``math`` attention (1-2 GiB SxS matrix -> OOM even at bs=1, ckpt=28/28),
Inductor refuses to compile bf16 below sm_80, and emulated-bf16 DeltaNet is 42% slower than
fp32. ``_pick_autocast("CUDA")`` therefore skips emulated bf16 when ``cc_major < 8`` unless
``CROWDGPT_AUTOCAST=bf16`` explicitly forces it.
"""
from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from support.stub_client import client


def _fake_cuda(cap=None, bf16=True, available=True, cap_raise=False):
    def _get_cap(idx=0):
        if cap_raise:
            raise RuntimeError("capability probe failed")
        return cap
    ns = SimpleNamespace(
        is_available=lambda: available,
        is_bf16_supported=lambda: bf16,
    )
    if cap is not None or cap_raise:
        ns.get_device_capability = _get_cap
    return ns


class CudaPickAutocastTest(unittest.TestCase):
    def setUp(self):
        self._saved_cuda = getattr(client.torch, "cuda", None)
        self.addCleanup(setattr, client.torch, "cuda", self._saved_cuda)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("CROWDGPT_AUTOCAST", None)

    def picks_bf16(self, **cuda):
        client.torch.cuda = _fake_cuda(**cuda)
        use, _dtype = client.accel._pick_autocast("CUDA")
        return bool(use)

    def test_pre_ampere_cuda_prefers_fp32(self):
        for cap in ((5, 2), (6, 0), (6, 1), (7, 0), (7, 5)):
            with self.subTest(cap=cap):
                self.assertFalse(self.picks_bf16(cap=cap))

    def test_ampere_and_newer_cuda_keep_bf16(self):
        for cap in ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)):
            with self.subTest(cap=cap):
                self.assertTrue(self.picks_bf16(cap=cap))

    def test_force_bf16_overrides_pre_ampere_rule(self):
        with mock.patch.dict(os.environ, {"CROWDGPT_AUTOCAST": "bf16"}):
            self.assertTrue(self.picks_bf16(cap=(6, 1)))
            self.assertTrue(self.picks_bf16(cap=(7, 5)))

    def test_force_fp32_applies_to_ampere_and_newer(self):
        with mock.patch.dict(os.environ, {"CROWDGPT_AUTOCAST": "fp32"}):
            self.assertFalse(self.picks_bf16(cap=(8, 9)))

    def test_missing_or_failing_capability_keeps_old_behavior(self):
        self.assertTrue(self.picks_bf16(cap=None))
        self.assertTrue(self.picks_bf16(cap_raise=True))
        self.assertFalse(self.picks_bf16(cap=(6, 1), bf16=False))

    def test_multi_gpu_inspects_selected_train_device(self):
        caps = {0: (6, 1), 1: (8, 9)}
        seen = []
        client.torch.cuda = SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
            current_device=lambda: 0,
            get_device_capability=lambda idx=0: (seen.append(idx), caps[idx])[1],
        )
        with mock.patch.object(client.device_state, "train_device", SimpleNamespace(type="cuda", index=1)):
            self.assertTrue(client.accel._pick_autocast("CUDA")[0])
        self.assertEqual(seen, [1])

        seen.clear()
        with mock.patch.object(client.device_state, "train_device", SimpleNamespace(type="cuda", index=0)):
            self.assertFalse(client.accel._pick_autocast("CUDA")[0])
        self.assertEqual(seen, [0])


if __name__ == "__main__":
    unittest.main()
