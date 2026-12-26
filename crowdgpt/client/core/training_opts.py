"""Persisted opt-in training optimizations (attention kernel and R9700 FLA profile)."""
import json
import logging
import os
import re
import threading

from crowdgpt.client.core import storage

log = logging.getLogger("client")

ATTN_MODES = ("auto", "cudnn", "fastest")
_HW_ORDER = ("cuda", "rocm", "mps", "xpu", "directml", "cpu")
_R9700_MIN_VRAM_GB = 29.5
_R9700_MIN_BUDGET_GB = 28.8
_LOCK = threading.Lock()
_UNSET = object()


def opts_file():
    return storage.CHECKPOINT_DIR / "training_options.json"


def normalize_attn(value):
    s = str(value or "auto").strip().lower()
    return s if s in ATTN_MODES else "auto"


def load():
    """Saved opt-in training options; defaults when missing or unreadable."""
    try:
        raw = json.loads(opts_file().read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {"attn": "auto", "r9700_fla": False}
        return {
            "attn": normalize_attn(raw.get("attn")),
            "r9700_fla": bool(raw.get("r9700_fla", False)),
        }
    except Exception:
        return {"attn": "auto", "r9700_fla": False}


def save(*, attn=_UNSET, r9700_fla=_UNSET):
    """Persist one or both training options atomically and return the saved dict."""
    with _LOCK:
        cur = load()
        if attn is not _UNSET:
            cur["attn"] = normalize_attn(attn)
        if r9700_fla is not _UNSET:
            cur["r9700_fla"] = bool(r9700_fla)
        try:
            storage._write_private(opts_file(), json.dumps(cur))
        except OSError as exc:
            log.warning("[settings] could not save training options: %s", exc)
        return cur


def env_overrides():
    """Active environment overrides, or None for each option not forced by env."""
    raw_attn = (os.environ.get("CROWDGPT_ATTN") or "").strip().lower()
    raw_r9700 = (os.environ.get("CROWDGPT_R9700_FLA") or "").strip()
    return {
        "attn": raw_attn or None,
        "r9700_fla": (raw_r9700 == "1") if raw_r9700 else None,
    }


def effective_attn(saved=None):
    """Attention policy for model setup: CROWDGPT_ATTN env beats saved UI choice."""
    env = (os.environ.get("CROWDGPT_ATTN") or "").strip().lower()
    if env:
        return env
    opts = load() if saved is None else saved
    return normalize_attn(opts.get("attn"))


def effective_r9700_fla(saved=None):
    """Whether the R9700 FLA profile is enabled: CROWDGPT_R9700_FLA env beats UI choice."""
    raw = (os.environ.get("CROWDGPT_R9700_FLA") or "").strip()
    if raw:
        return raw == "1"
    opts = load() if saved is None else saved
    return bool(opts.get("r9700_fla", False))


def _r9700_gpu_compat(gpus, selected_gpus=None):
    if len(storage._MULTI_GPU_INDICES) > 1 or (selected_gpus and len(selected_gpus) > 1):
        return False, "Requires single-GPU training on a 32 GB Radeon AI PRO R9700 (disabled in multi-GPU mode)."
    gpu_list = list(gpus or ())
    if selected_gpus:
        picked = [g for g in gpu_list if g.get("idx") in selected_gpus]
        if picked:
            gpu_list = picked
    for g in gpu_list:
        name = str(g.get("name") or "")
        try:
            vram = float(g.get("vram_gb") or 0.0)
        except (TypeError, ValueError):
            vram = 0.0
        if re.search(r"\bR9700\b", name, re.I) and vram >= _R9700_MIN_VRAM_GB and g.get("arch_ok", True):
            return True, ""
    return False, "Requires a single 32 GB Radeon AI PRO R9700 on ROCm."


def event_payload(*, available=None, selected_backend="auto", gpus=None,
                  selected_gpus=None, vram_gb=0.0, probing=False, is_native=None):
    """State and hardware-compatibility payload emitted to client.html."""
    saved = load()
    env = env_overrides()
    eff_attn = effective_attn(saved)
    eff_r9700 = effective_r9700_fla(saved)

    avail = dict(available or {})
    sel = str(selected_backend or "auto").strip().lower()
    native = sel.startswith(("burn-", "rs-")) if is_native is None else bool(is_native)
    if native:
        eff_be = sel
    elif sel in ("", "auto"):
        eff_be = next((b for b in _HW_ORDER if avail.get(b)), "cpu")
    else:
        eff_be = sel

    if probing:
        attn_supported = False
        attn_reason = "Detecting hardware…"
        cudnn_supported = False
        cudnn_reason = "Detecting hardware…"
        r9700_supported = False
        r9700_reason = "Detecting hardware…"
    elif native:
        attn_supported = False
        attn_reason = "Not used by the Burn/Rust backend (PyTorch only)."
        cudnn_supported = False
        cudnn_reason = "Not used by the Burn/Rust backend (PyTorch only)."
        r9700_supported = False
        r9700_reason = "Not used by the Burn/Rust backend (PyTorch ROCm only)."
    else:
        attn_supported = True
        attn_reason = ""
        cudnn_supported = eff_be == "cuda" and bool(avail.get("cuda"))
        cudnn_reason = "" if cudnn_supported else "cuDNN requires NVIDIA CUDA (BF16/FP16) with the PyTorch backend."
        if os.getenv("CROWDGPT_DISABLE_BNB") == "1":
            r9700_supported = False
            r9700_reason = "Disabled because CROWDGPT_DISABLE_BNB=1 is set."
        elif eff_be != "rocm" or not avail.get("rocm"):
            r9700_supported = False
            r9700_reason = "Requires a single 32 GB Radeon AI PRO R9700 on ROCm."
        else:
            r9700_supported, r9700_reason = _r9700_gpu_compat(gpus, selected_gpus)

    try:
        cap = float(vram_gb or 0.0)
    except (TypeError, ValueError):
        cap = 0.0
    r9700_vram_warning = bool(r9700_supported and 0.0 < cap < _R9700_MIN_BUDGET_GB)

    return {
        "attn": eff_attn,
        "saved_attn": saved["attn"],
        "attn_env": env["attn"],
        "attn_supported": attn_supported,
        "attn_reason": attn_reason,
        "cudnn_supported": cudnn_supported,
        "cudnn_reason": cudnn_reason,
        "r9700_fla": eff_r9700,
        "saved_r9700_fla": saved["r9700_fla"],
        "r9700_env": env["r9700_fla"],
        "r9700_supported": r9700_supported,
        "r9700_reason": r9700_reason,
        "r9700_vram_warning": r9700_vram_warning,
        "probing": bool(probing),
    }
