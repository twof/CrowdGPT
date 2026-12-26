"""Zero-dependency NVIDIA CUDA runtime PTX compiler and launcher (NVRTC + Driver API).

Compiles inline CUDA C++ / inline PTX sources to PTX at runtime using PyTorch's
bundled ``libnvrtc`` and loads them directly via the NVIDIA driver library
(``libcuda.so.1`` on Linux, ``nvcuda.dll`` on Windows) with zero external
``nvcc``, CUDA Toolkit, or Triton dependencies.

Fails closed (``is_available() == False``) unless opted in via
``CROWDGPT_CUDA_KERNELS=1`` (or the Settings -> Training toggle), on non-CUDA
platforms, ROCm/HIP builds, compute capability < 6.0, or environments where
``libcuda`` / ``libnvrtc`` cannot be loaded.
"""
import ctypes
import glob
import logging
import os
import sys
import threading

import torch

log = logging.getLogger("client")

_LOCK = threading.RLock()
_INIT_DONE = False
_LIBCUDA = None
_NVRTC = None
_SUPPORTED_ARCHS = ()
_DLL_DIR_HANDLES = []
_AVAIL_CACHE = {}    # device_index -> bool (includes driver PTX load probe)
_OPT_IN_SYNCED = False
_CUBLAS_INIT_DONE = False
_LIBCUBLAS = None
_MODULE_CACHE = {}   # (device_index, key) -> (CUmodule_handle, {fn_name: CUfunction_handle})
_PTX_CACHE = {}      # (arch, key) -> bytes (NUL-terminated PTX)

_PROBE_SRC = r'extern "C" __global__ void _crowdgpt_rtc_probe(int *p) { if (threadIdx.x == 0 && p) *p = 0; }'


def _is_rocm():
    ver = getattr(torch, "version", None)
    return bool(getattr(ver, "hip", None))


def _cuda_major():
    ver = getattr(getattr(torch, "version", None), "cuda", None)
    if not ver:
        return None
    maj = str(ver).split(".", 1)[0].strip()
    return maj if maj.isdigit() else None


def _register_win_dll_dir(cand_path):
    if sys.platform != "win32" or not os.path.isabs(cand_path):
        return
    d = os.path.dirname(cand_path)
    if d and os.path.isdir(d) and hasattr(os, "add_dll_directory"):
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(d))
        except OSError:
            pass


def _load_libcuda():
    candidates = ("nvcuda.dll",) if sys.platform == "win32" else ("libcuda.so.1", "libcuda.so")
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
            lib.cuModuleLoadData.restype = ctypes.c_int
            lib.cuModuleGetFunction.argtypes = [
                ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p,
            ]
            lib.cuModuleGetFunction.restype = ctypes.c_int
            lib.cuLaunchKernel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
            ]
            lib.cuLaunchKernel.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    return None


def _nvrtc_candidates():
    paths = []
    maj = _cuda_major()
    maj_order = [maj] + [m for m in ("13", "12", "11") if m != maj] if maj else ["13", "12", "11"]
    if sys.platform == "win32":
        patterns = tuple(f"nvrtc64_{m}*.dll" for m in maj_order)
        sub = "bin"
    else:
        patterns = tuple(f"libnvrtc.so.{m}*" for m in maj_order) + ("libnvrtc.so",)
        sub = "lib"

    # 1. PyTorch's bundled nvidia-cuda-nvrtc wheel (nvidia/cuda_nvrtc/{lib,bin})
    try:
        import nvidia.cuda_nvrtc as _nvrtc_pkg  # type: ignore
        for base in getattr(_nvrtc_pkg, "__path__", ()):
            d = os.path.join(base, sub)
            for pat in patterns:
                paths.extend(sorted(glob.glob(os.path.join(d, pat)), reverse=True))
    except Exception:
        pass

    # 2. Alongside torch/lib (common in Windows and manylinux wheels)
    try:
        tdir = os.path.dirname(torch.__file__)
        for d in (os.path.join(tdir, "lib"), os.path.join(tdir, "..", "nvidia", "cuda_nvrtc", sub)):
            for pat in patterns:
                paths.extend(sorted(glob.glob(os.path.join(d, pat)), reverse=True))
    except Exception:
        pass

    # 3. Standard dynamic linker search names (prioritize PyTorch's CUDA major)
    if sys.platform == "win32":
        fallback = {"13": "nvrtc64_130_0.dll", "12": "nvrtc64_120_0.dll", "11": "nvrtc64_112_0.dll"}
        paths.extend(fallback[m] for m in maj_order if m in fallback)
    else:
        fallback = {"13": "libnvrtc.so.13", "12": "libnvrtc.so.12", "11": "libnvrtc.so.11.2"}
        paths.extend(fallback[m] for m in maj_order if m in fallback)
        paths.append("libnvrtc.so")

    seen = set()
    out = []
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _load_nvrtc():
    for cand in _nvrtc_candidates():
        try:
            _register_win_dll_dir(cand)
            lib = ctypes.CDLL(cand)
            lib.nvrtcCreateProgram.argtypes = [
                ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
                ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.nvrtcCreateProgram.restype = ctypes.c_int
            lib.nvrtcCompileProgram.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
            ]
            lib.nvrtcCompileProgram.restype = ctypes.c_int
            lib.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            lib.nvrtcGetProgramLogSize.restype = ctypes.c_int
            lib.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            lib.nvrtcGetProgramLog.restype = ctypes.c_int
            lib.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            lib.nvrtcGetPTXSize.restype = ctypes.c_int
            lib.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            lib.nvrtcGetPTX.restype = ctypes.c_int
            lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            lib.nvrtcDestroyProgram.restype = ctypes.c_int
            archs = ()
            if hasattr(lib, "nvrtcGetNumSupportedArchs") and hasattr(lib, "nvrtcGetSupportedArchs"):
                lib.nvrtcGetNumSupportedArchs.argtypes = [ctypes.POINTER(ctypes.c_int)]
                lib.nvrtcGetNumSupportedArchs.restype = ctypes.c_int
                lib.nvrtcGetSupportedArchs.argtypes = [ctypes.POINTER(ctypes.c_int)]
                lib.nvrtcGetSupportedArchs.restype = ctypes.c_int
                n = ctypes.c_int(0)
                if lib.nvrtcGetNumSupportedArchs(ctypes.byref(n)) == 0 and n.value > 0:
                    buf = (ctypes.c_int * n.value)()
                    if lib.nvrtcGetSupportedArchs(buf) == 0:
                        archs = tuple(sorted(int(buf[i]) for i in range(n.value)))
            return lib, archs
        except OSError:
            continue
    return None, ()


def _ensure_init():
    global _INIT_DONE, _LIBCUDA, _NVRTC, _SUPPORTED_ARCHS
    if _INIT_DONE:
        return _LIBCUDA is not None and _NVRTC is not None
    with _LOCK:
        if _INIT_DONE:
            return _LIBCUDA is not None and _NVRTC is not None
        try:
            if not _is_rocm() and hasattr(torch, "cuda") and torch.cuda.is_available():
                lc = _load_libcuda()
                nv, archs = _load_nvrtc() if lc is not None else (None, ())
                _LIBCUDA = lc
                _NVRTC = nv
                _SUPPORTED_ARCHS = archs
        except Exception as exc:  # pragma: no cover - defensive probe
            log.debug(f"cuda_rtc probe failed: {exc}")
            _LIBCUDA = None
            _NVRTC = None
            _SUPPORTED_ARCHS = ()
        _INIT_DONE = True
    return _LIBCUDA is not None and _NVRTC is not None


def _select_compute_arch(device_index):
    cc_major, cc_minor = torch.cuda.get_device_capability(device_index)
    target = cc_major * 10 + cc_minor
    if _SUPPORTED_ARCHS:
        elig = [a for a in _SUPPORTED_ARCHS if a <= target]
        if elig:
            return elig[-1]
        return None
    return min(target, 90)


def _probe_device_available(dev_idx):
    with _LOCK:
        cached = _AVAIL_CACHE.get(dev_idx)
        if cached is not None:
            return cached
        ok = False
        try:
            if _ensure_init():
                cc_major, _ = torch.cuda.get_device_capability(dev_idx)
                arch = _select_compute_arch(dev_idx)
                if cc_major >= 6 and arch is not None:
                    # Verify end-to-end NVRTC compile (including Windows nvrtc-builtins) + driver PTX load.
                    load_module(
                        _PROBE_SRC, "_crowdgpt_rtc_probe_v1", ("_crowdgpt_rtc_probe",),
                        device=torch.device("cuda", dev_idx), name="probe.cu",
                    )
                    ok = True
        except Exception as exc:
            log.debug(f"cuda_rtc device probe failed on cuda:{dev_idx}: {exc}")
            ok = False
        _AVAIL_CACHE[dev_idx] = ok
        return ok


try:
    _dynamo_disable = torch._dynamo.disable
except Exception:
    def _dynamo_disable(fn):
        return fn


@_dynamo_disable
def _probe_device_cold(dev_idx):
    return _probe_device_available(dev_idx)


@_dynamo_disable
def _sync_opt_in_cold():
    global _OPT_IN_SYNCED
    try:
        from crowdgpt.client.core import training_opts
        training_opts.load()
    except Exception:
        pass
    _OPT_IN_SYNCED = True


def refresh_opt_in():
    """Reload saved UI opt-in preference (called at round/model setup)."""
    _sync_opt_in_cold()


def is_enabled():
    """True when the experimental custom CUDA/PTX kernels are opted in.

    ``CROWDGPT_CUDA_KERNELS`` environment variable takes precedence over the
    persisted Settings -> Training toggle (both default to disabled / opt-in).
    Uses an in-memory cache synced out-of-graph so ``torch.compile`` sees zero
    disk I/O and zero graph breaks.
    """
    raw = (os.environ.get("CROWDGPT_CUDA_KERNELS") or "").strip().lower()
    if raw:
        return raw in ("1", "true", "yes", "on")
    if not _OPT_IN_SYNCED:
        _sync_opt_in_cold()
    try:
        from crowdgpt.client.core import training_opts
        return bool(training_opts._SAVED_CUDA_KERNELS)
    except Exception:
        return False


def is_available(device=None):
    """True when zero-dependency NVRTC -> PTX -> cuLaunchKernel is enabled and works on ``device``."""
    if not is_enabled():
        return False
    if _is_rocm():
        return False
    if device is not None and getattr(device, "type", None) != "cuda":
        return False
    idx = getattr(device, "index", None) if device is not None else None
    if idx is None:
        if not (hasattr(torch, "cuda") and torch.cuda.is_available()):
            return False
        idx = torch.cuda.current_device()
    cached = _AVAIL_CACHE.get(idx)
    if cached is not None:
        return cached
    return _probe_device_cold(idx)


def compile_ptx(src, cache_key, *, arch, name="kernel.cu", extra_opts=()):
    """Compile CUDA C++ source ``src`` to a NUL-terminated PTX buffer (cached)."""
    key = (int(arch), cache_key)
    cached = _PTX_CACHE.get(key)
    if cached is not None:
        return cached
    with _LOCK:
        cached = _PTX_CACHE.get(key)
        if cached is not None:
            return cached
        if not _ensure_init():
            raise RuntimeError("cuda_rtc is unavailable")
        src_bytes = src.encode("utf-8") if isinstance(src, str) else src
        prog = ctypes.c_void_p()
        rc = _NVRTC.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, name.encode("utf-8"), 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed (rc={rc})")
        try:
            opts = [f"--gpu-architecture=compute_{int(arch)}".encode("utf-8")]
            for o in extra_opts:
                opts.append(o.encode("utf-8") if isinstance(o, str) else o)
            c_opts = (ctypes.c_char_p * len(opts))(*opts)
            rc = _NVRTC.nvrtcCompileProgram(prog, len(opts), c_opts)
            if rc != 0:
                lsz = ctypes.c_size_t(0)
                _NVRTC.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                _NVRTC.nvrtcGetProgramLog(prog, lbuf)
                raise RuntimeError(f"nvrtcCompileProgram failed (rc={rc}):\n{lbuf.value.decode('utf-8', 'replace')}")
            psz = ctypes.c_size_t(0)
            rc = _NVRTC.nvrtcGetPTXSize(prog, ctypes.byref(psz))
            if rc != 0 or psz.value == 0:
                raise RuntimeError(f"nvrtcGetPTXSize failed (rc={rc})")
            pbuf = ctypes.create_string_buffer(psz.value)
            rc = _NVRTC.nvrtcGetPTX(prog, pbuf)
            if rc != 0:
                raise RuntimeError(f"nvrtcGetPTX failed (rc={rc})")
            ptx_bytes = pbuf.raw[:psz.value]
            if not ptx_bytes.endswith(b"\x00"):
                ptx_bytes += b"\x00"
        finally:
            _NVRTC.nvrtcDestroyProgram(ctypes.byref(prog))
        _PTX_CACHE[key] = ptx_bytes
        return ptx_bytes


def load_module(src, cache_key, fn_names, *, device=None, name="kernel.cu", extra_opts=()):
    """Compile (if needed) and load a CUDA module for ``device``, returning ``{fn_name: handle}``."""
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    mkey = (dev_idx, cache_key)
    cached = _MODULE_CACHE.get(mkey)
    if cached is not None:
        return cached[1]
    with _LOCK:
        cached = _MODULE_CACHE.get(mkey)
        if cached is not None:
            return cached[1]
        if not _ensure_init():
            raise RuntimeError("cuda_rtc is unavailable")
        # Ensure PyTorch's primary CUDA context is active on dev_idx before cuModuleLoadData.
        with torch.cuda.device(dev_idx):
            _ = torch.empty(1, dtype=torch.uint8, device=f"cuda:{dev_idx}")
            arch = _select_compute_arch(dev_idx)
            if arch is None:
                raise RuntimeError(f"No supported NVRTC compute arch for cuda:{dev_idx}")
            ptx_bytes = compile_ptx(src, cache_key, arch=arch, name=name, extra_opts=extra_opts)
            pbuf = ctypes.create_string_buffer(ptx_bytes)
            mod = ctypes.c_void_p()
            rc = _LIBCUDA.cuModuleLoadData(ctypes.byref(mod), pbuf)
            if rc != 0:
                raise RuntimeError(f"cuModuleLoadData failed (rc={rc}, arch=compute_{arch})")
            fns = {}
            for fn_name in fn_names:
                fn = ctypes.c_void_p()
                rc = _LIBCUDA.cuModuleGetFunction(ctypes.byref(fn), mod, fn_name.encode("utf-8"))
                if rc != 0:
                    raise RuntimeError(f"cuModuleGetFunction({fn_name!r}) failed (rc={rc})")
                fns[fn_name] = fn
            _MODULE_CACHE[mkey] = (mod, fns)
            return fns


def launch(fn, grid, block, *raw_args, shared_mem=0, stream=None, device=None):
    """Launch a ``CUfunction`` on the target device's active CUDA context and PyTorch stream."""
    if isinstance(grid, int):
        gx, gy, gz = grid, 1, 1
    elif len(grid) == 2:
        gx, gy, gz = grid[0], grid[1], 1
    else:
        gx, gy, gz = grid[0], grid[1], grid[2]

    if isinstance(block, int):
        bx, by, bz = block, 1, 1
    elif len(block) == 2:
        bx, by, bz = block[0], block[1], 1
    else:
        bx, by, bz = block[0], block[1], block[2]

    dev = device
    c_args = []
    for a in raw_args:
        if isinstance(a, torch.Tensor):
            if dev is None and a.is_cuda:
                dev = a.device
            c_args.append(ctypes.c_void_p(a.data_ptr()))
        elif isinstance(a, int):
            c_args.append(ctypes.c_int(a))
        elif isinstance(a, float):
            c_args.append(ctypes.c_float(a))
        else:
            raise TypeError(f"Unsupported kernel argument type: {type(a).__name__}")

    ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(x) for x in c_args])
    dev_idx = (
        dev.index if (dev is not None and dev.index is not None)
        else (torch.device(dev).index if dev is not None else torch.cuda.current_device())
    )
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    if dev_idx != torch.cuda.current_device():
        with torch.cuda.device(dev_idx):
            st = torch.cuda.current_stream(dev_idx).cuda_stream if stream is None else int(stream)
            rc = _LIBCUDA.cuLaunchKernel(
                fn,
                int(gx), int(gy), int(gz),
                int(bx), int(by), int(bz),
                int(shared_mem), ctypes.c_void_p(st), ptrs, None,
            )
    else:
        st = torch.cuda.current_stream(dev_idx).cuda_stream if stream is None else int(stream)
        rc = _LIBCUDA.cuLaunchKernel(
            fn,
            int(gx), int(gy), int(gz),
            int(bx), int(by), int(bz),
            int(shared_mem), ctypes.c_void_p(st), ptrs, None,
        )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel failed (rc={rc}, grid=({gx},{gy},{gz}), block=({bx},{by},{bz}))")


def _cublas_candidates():
    # Match PyTorch's exact CUDA major version so we never pass a cuBLAS N handle to cuBLAS M.
    maj = _cuda_major()
    if not maj:
        return []
    paths = []
    if sys.platform == "win32":
        patterns = (f"cublas64_{maj}*.dll",)
        sub = "bin"
    else:
        patterns = (f"libcublas.so.{maj}*",)
        sub = "lib"
    try:
        import nvidia.cublas as _cublas_pkg  # type: ignore
        for base in getattr(_cublas_pkg, "__path__", ()):
            d = os.path.join(base, sub)
            for pat in patterns:
                paths.extend(sorted(glob.glob(os.path.join(d, pat)), reverse=True))
    except Exception:
        pass
    try:
        tdir = os.path.dirname(torch.__file__)
        for d in (os.path.join(tdir, "lib"), os.path.join(tdir, "..", "nvidia", "cublas", sub)):
            for pat in patterns:
                paths.extend(sorted(glob.glob(os.path.join(d, pat)), reverse=True))
    except Exception:
        pass
    if sys.platform == "win32":
        paths.append(f"cublas64_{maj}.dll")
    else:
        paths.append(f"libcublas.so.{maj}")
    seen = set()
    out = []
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _get_cublas():
    global _CUBLAS_INIT_DONE, _LIBCUBLAS
    if _CUBLAS_INIT_DONE:
        return _LIBCUBLAS
    with _LOCK:
        if _CUBLAS_INIT_DONE:
            return _LIBCUBLAS
        lib = None
        if not _is_rocm() and hasattr(torch, "cuda") and hasattr(torch.cuda, "current_blas_handle"):
            for cand in _cublas_candidates():
                try:
                    _register_win_dll_dir(cand)
                    c = ctypes.CDLL(cand)
                    c.cublasGemmEx.argtypes = [
                        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int,
                    ]
                    c.cublasGemmEx.restype = ctypes.c_int
                    lib = c
                    break
                except (OSError, AttributeError):
                    continue
        _LIBCUBLAS = lib
        _CUBLAS_INIT_DONE = True
    return _LIBCUBLAS


def cublas_bf16_tn_fp32(a_bf16, b_bf16, c_fp32, *, beta=0.0, a_col_offset=0, a_ld=None):
    """Compute ``c_fp32 = a_slice.T @ b_bf16 + beta * c_fp32`` in-place via ``cublasGemmEx``.

    ``a_bf16`` is contiguous ``[M, V_total]`` bfloat16 (using columns
    ``[a_col_offset : a_col_offset + V]`` where ``V = c_fp32.shape[0]`` and
    ``a_ld = V_total``), ``b_bf16`` is contiguous ``[M, D]`` bfloat16, and
    ``c_fp32`` is contiguous ``[V, D]`` float32. Writes full FP32 output directly
    from Tensor-Core FP32 accumulation without a BF16 temporary or cast kernel.
    Returns ``True`` on success, or ``False`` if ``cublasGemmEx`` is unavailable.
    """
    lib = _get_cublas()
    if lib is None:
        return False
    M = a_bf16.shape[0]
    V, D = c_fp32.shape
    if V == 0 or D == 0:
        return True
    if M == 0:
        if float(beta) == 0.0:
            c_fp32.zero_()
        elif float(beta) != 1.0:
            c_fp32.mul_(float(beta))
        return True
    V_tot = a_bf16.shape[1] if a_ld is None else int(a_ld)
    dev_idx = a_bf16.device.index if a_bf16.device.index is not None else torch.cuda.current_device()
    alpha_c = ctypes.c_float(1.0)
    beta_c = ctypes.c_float(float(beta))
    a_ptr = a_bf16.data_ptr() + int(a_col_offset) * 2
    # Row-major C[V,D] = A_slice^T[V,M] @ B[M,D] + beta*C
    # == Col-major C'[D,V] = B'[D,M] @ (A_slice'[V,M])^T + beta*C'
    if dev_idx != torch.cuda.current_device():
        with torch.cuda.device(dev_idx):
            handle = torch.cuda.current_blas_handle()
            rc = lib.cublasGemmEx(
                ctypes.c_void_p(handle),
                0, 1,  # CUBLAS_OP_N, CUBLAS_OP_T
                int(D), int(V), int(M),
                ctypes.byref(alpha_c),
                ctypes.c_void_p(b_bf16.data_ptr()), 14, int(D),      # CUDA_R_16BF
                ctypes.c_void_p(a_ptr), 14, int(V_tot),              # CUDA_R_16BF (strided!)
                ctypes.byref(beta_c),
                ctypes.c_void_p(c_fp32.data_ptr()), 0, int(D),       # CUDA_R_32F
                68, 99,  # CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            )
    else:
        handle = torch.cuda.current_blas_handle()
        rc = lib.cublasGemmEx(
            ctypes.c_void_p(handle),
            0, 1,  # CUBLAS_OP_N, CUBLAS_OP_T
            int(D), int(V), int(M),
            ctypes.byref(alpha_c),
            ctypes.c_void_p(b_bf16.data_ptr()), 14, int(D),      # CUDA_R_16BF
            ctypes.c_void_p(a_ptr), 14, int(V_tot),              # CUDA_R_16BF (strided!)
            ctypes.byref(beta_c),
            ctypes.c_void_p(c_fp32.data_ptr()), 0, int(D),       # CUDA_R_32F
            68, 99,  # CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        )
    return rc == 0


def cublas_bf16_tn_add_fp32(a_bf16, b_bf16, c_fp32):
    """Accumulate ``c_fp32 += a_bf16.T @ b_bf16`` in-place via ``cublasGemmEx``."""
    return cublas_bf16_tn_fp32(a_bf16, b_bf16, c_fp32, beta=1.0)
