"""The R9700 profile must respect both the pool recipe and the device budget."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("needs torch") from exc

import client
from crowdgpt.client.training import adamw, r9700, trainstep

GIB = 2 ** 30


class R9700Tests(unittest.TestCase):
    def setUp(self):
        def start(p):
            self.addCleanup(p.stop)
            return p.start()

        start(patch.dict(os.environ, CROWDGPT_R9700_FLA="1", CROWDGPT_DISABLE_BNB="0"))
        start(patch.object(r9700.storage, "_MULTI_GPU_INDICES", []))
        start(patch.multiple(r9700.device_state, train_backend="ROCM", memory_config={"ram_gb": 28.8}))
        self.name = start(patch.object(torch.cuda, "get_device_name", return_value="AMD Radeon AI PRO R9700"))
        self.memory = start(patch.object(torch.cuda, "mem_get_info", return_value=(26 * GIB, 32 * GIB)))
        start(patch.object(torch.cuda, "memory_reserved", return_value=4 * GIB))
        self.emit = Mock()
        self.model = SimpleNamespace(
            _is_crowd_v17=True, main_device=torch.device("cuda:1"), deltanet_kernel="fla",
            optim_offload=False, head_on_gpu=True, serial_cohort_rows=False, use_loss_ckpt=True,
            hidden_size=1536, vocab_size=65536, n_layers=20, effective_layers=28,
            model_cfg={"mlpHidden": 4352}, gpu_layers=20, _compiled_blocks=set(range(20)),
            ckpt_blocks=17, parameters=lambda: (),
        )

    def configure(self, mode="adamw8bit", bs=2, sl=4096, dtype=None):
        r9700.configure(self.model, bs, sl, dtype or (True, torch.bfloat16), mode, self.emit)

    def test_explicit_opt_in(self):
        for flag, value in (("CROWDGPT_R9700_FLA", "0"), ("CROWDGPT_DISABLE_BNB", "1")):
            with patch.dict(os.environ, {flag: value}):
                self.configure()
        self.name.assert_not_called()
        self.assertEqual(self.model.ckpt_blocks, 17)

    def test_saved_ui_option_enables_profile_without_env(self):
        with patch.dict(os.environ, {"CROWDGPT_R9700_FLA": ""}), \
                patch.object(r9700.training_opts, "load", return_value={"attn": "auto", "r9700_fla": True}):
            self.configure()
        self.assertEqual(self.model.ckpt_blocks, 8)
        self.emit.assert_called_once()

    def test_no_other_devices_or_recipes(self):
        for key, value in (("_is_crowd_v17", False), ("deltanet_kernel", "torch"),
                           ("optim_offload", True), ("head_on_gpu", False), ("gpu_layers", 19),
                           ("_compiled_blocks", set()), ("model_cfg", {"mlpHidden": 8192}),
                           ("serial_cohort_rows", True), ("use_loss_ckpt", False)):
            with self.subTest(key=key), patch.object(self.model, key, value):
                self.configure()
        with patch.object(r9700.device_state, "train_backend", "CUDA"):
            self.configure()
        with patch.object(r9700.storage, "_MULTI_GPU_INDICES", [0, 1]):
            self.configure()
        self.configure(bs=1)
        self.configure(sl=2048)
        self.configure(dtype=(False, None))
        self.configure(dtype=(True, torch.float16))
        self.name.return_value = "Radeon RX 9070 XT"
        self.configure()
        self.memory.assert_not_called()
        self.assertFalse(hasattr(self.model, "_r9700_fp32_moments"))
        self.emit.assert_not_called()

    def test_busy_or_capped_device_falls_back(self):
        for budget in (28.79, float("nan"), None):
            with patch.dict(r9700.device_state.memory_config, ram_gb=budget):
                self.configure()
        self.memory.assert_not_called()
        self.memory.return_value = (20 * GIB, 32 * GIB)
        self.configure()
        self.memory.side_effect = RuntimeError("no device")
        self.configure()
        self.assertEqual(self.model.ckpt_blocks, 17)
        self.emit.assert_not_called()

    def test_forced_8bit_preserves_optimizer_and_oom_retry(self):
        self.configure()
        self.name.assert_called_once_with(self.model.main_device)
        self.assertFalse(self.model._r9700_fp32_moments)
        self.assertEqual(self.model.ckpt_blocks, 8)
        self.assertTrue(trainstep._v17_step_up_checkpointing(self.model, self.emit))
        self.assertGreater(self.model.ckpt_blocks, 8)

    def test_optimizer_type_lr_and_resume_boundary(self):
        # A fake CUDA parameter lets the real factory run on CPU-only CI.
        param = SimpleNamespace(device=torch.device("cuda:1"), dim=lambda: 2, shape=(2, 2))
        self.model.named_parameters = lambda: [("proj.weight", param)]

        class AdamW8bit:
            def __init__(self, groups, **kwargs):
                self.param_groups = groups
                self.kwargs = kwargs

        class AdamW32bit(AdamW8bit):
            pass

        bnb = SimpleNamespace(optim=SimpleNamespace(AdamW8bit=AdamW8bit, AdamW32bit=AdamW32bit))
        with patch.dict(sys.modules, bitsandbytes=bnb), patch.object(adamw.engram_adam, "_EngramAdam"), \
                patch.object(adamw.optim_capability, "_optimizer_8bit_available", return_value=True):
            for mode in (None, "adamw32"):
                self.configure(mode=mode)
                self.assertEqual(self.model.ckpt_blocks, 13)
                opt, _ = adamw._build_optimizers(self.model, lr=0.0004, force_mode=mode, force_lr=True)
                self.assertIs(type(opt.opts[0]), AdamW32bit)
                self.assertEqual(opt.opts[0].kwargs["lr"], 0.0004)
            forced, _ = adamw._build_optimizers(self.model, force_mode="adamw8bit")
            self.assertIs(type(forced.opts[0]), AdamW8bit)
            with self.assertRaisesRegex(ValueError, "layout changed"):
                forced.check_state_dict({"layout": opt._layout()})
