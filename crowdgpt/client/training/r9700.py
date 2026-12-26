"""Opt-in single-device Crowd-v1.7 profile for the 32 GiB Radeon AI PRO R9700."""
import math
import os
import re

import torch

from crowdgpt.client.core import storage, training_opts
from crowdgpt.client.device import device_state


def configure(model, bs, sl, autocast, optim_mode, emit):
    """Apply once after compilation. The existing OOM ladder may add checkpoints again."""
    if not training_opts.effective_r9700_fla() or os.getenv("CROWDGPT_DISABLE_BNB") == "1":
        return
    if (device_state.train_backend != "ROCM" or len(storage._MULTI_GPU_INDICES) > 1
            or not getattr(model, "_is_crowd_v17", False)
            or (bs, sl) != (2, 4096) or autocast != (True, torch.bfloat16)
            or model.deltanet_kernel != "fla" or model.optim_offload
            or not model.head_on_gpu or model.serial_cohort_rows or not model.use_loss_ckpt
            or model.model_cfg.get("mlpHidden") != 4352
            or (model.hidden_size, model.vocab_size, model.n_layers, model.effective_layers)
            != (1536, 65536, 20, 28)
            or model.gpu_layers != model.n_layers
            or len(getattr(model, "_compiled_blocks", ())) != model.n_layers
            or optim_mode not in (None, "adamw32", "adamw8bit")):
        return
    dev = model.main_device
    try:
        budget = float(device_state.memory_config["ram_gb"])
        if not math.isfinite(budget) or budget < 28.8 or dev.type != "cuda":
            return
        if not re.search(r"\bR9700\b", torch.cuda.get_device_name(dev), re.I):
            return
        # A second workload may have arrived while the trainer was compiling.
        free, total = torch.cuda.mem_get_info(dev)
        if total < 30 * 2**30 or free + torch.cuda.memory_reserved(dev) < 28.8 * 2**30:
            return
    except (KeyError, TypeError, ValueError, RuntimeError, OSError):
        return

    # SENECA 4.10 used full-precision base moments. A pool requesting
    # AdamW8bit keeps its quantized states and can use the space for activations.
    model._r9700_fp32_moments = optim_mode != "adamw8bit"
    model.ckpt_blocks = 13 if model._r9700_fp32_moments else 8
    model.use_ckpt = True
    moments = "FP32" if model._r9700_fp32_moments else "cohort AdamW8bit"
    emit("log", f"[R9700] BF16 FLA, {moments} base moments, "
                f"checkpointing {model.ckpt_blocks}/{model.effective_layers} blocks + loss")
