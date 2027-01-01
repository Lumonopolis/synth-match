from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_DLP = ctypes.c_void_p
_I32P = ctypes.c_void_p

_LIB: ctypes.CDLL | None = None
_TRIED = False


def _lib_ext() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    if sys.platform.startswith("win"):
        return ".dll"
    return ".so"


def _resolve_build_dir(here: Path) -> Path:
    if os.access(here, os.W_OK):
        return here
    cache_dir = Path(tempfile.gettempdir()) / "synth-match-native"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def load_native_lib() -> ctypes.CDLL | None:
    """Load optional C99 fastcore shared library (auto-compiling once if cc is available); returns None to fall back to NumPy."""
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True

    here = Path(__file__).resolve().parent
    src = here / "_fastcore.c"
    if not src.exists():
        return None
    arch = platform.machine().lower()
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:10]
    build_dir = _resolve_build_dir(here)
    lib_path = build_dir / f"_fastcore_{sys.platform}_{arch}_{src_hash}{_lib_ext()}"

    if not lib_path.exists():
        cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        if cc is None or sys.platform.startswith("win"):
            return None
        tmp_out = build_dir / f"._fastcore_tmp_{os.getpid()}_{arch}{_lib_ext()}"
        cmd = [cc, "-O3", "-fno-math-errno", "-fno-trapping-math", "-fPIC", "-shared", str(src), "-o", str(tmp_out), "-lm"]
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=20, check=False)
            if res.returncode == 0 and tmp_out.exists():
                tmp_out.replace(lib_path)
            else:
                tmp_out.unlink(missing_ok=True)
                return None
        except Exception:
            tmp_out.unlink(missing_ok=True)
            return None

    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.dx7_fast_sin_arr.argtypes = [_DLP, _DLP, ctypes.c_int, _DLP]
        lib.dx7_fast_sin_arr.restype = None

        lib.dx7_mul_env_scale.argtypes = [_DLP, _DLP, ctypes.c_double, ctypes.c_int, _DLP, _DLP]
        lib.dx7_mul_env_scale.restype = None

        lib.dx7_scale_arr.argtypes = [_DLP, ctypes.c_double, ctypes.c_int, _DLP]
        lib.dx7_scale_arr.restype = None

        lib.dx7_mix_carriers.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, _DLP]
        lib.dx7_mix_carriers.restype = None

        lib.dx7_self_fb_unit.argtypes = [_DLP, _DLP, _DLP, ctypes.c_int, ctypes.c_double, _DLP, _DLP, _DLP]
        lib.dx7_self_fb_unit.restype = None

        lib.dx7_engine_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double]
        lib.dx7_engine_create.restype = ctypes.c_void_p

        lib.dx7_engine_destroy.argtypes = [ctypes.c_void_p]
        lib.dx7_engine_destroy.restype = None

        lib.dx7_engine_render_into.argtypes = [ctypes.c_void_p, _I32P, ctypes.c_int, _DLP]
        lib.dx7_engine_render_into.restype = None

        lib.dx7_engine_eval_fast_c.argtypes = [
            ctypes.c_void_p, _I32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _DLP, _DLP, _DLP,
            _I32P, _I32P, _I32P, _DLP,
            _DLP, _DLP, ctypes.c_double, ctypes.c_int,
            _DLP, _DLP, _DLP,
        ]
        lib.dx7_engine_eval_fast_c.restype = ctypes.c_double

        lib.dx7_engine_eval_full_c.argtypes = [
            ctypes.c_void_p, _I32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _DLP, _DLP, _DLP, _DLP,
            _I32P, _I32P, _I32P, _DLP,
            _DLP, ctypes.c_int, _DLP, _DLP, _DLP,
        ]
        lib.dx7_engine_eval_full_c.restype = ctypes.c_double

        lib.fast_loss_ds_c.argtypes = [
            _DLP, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _DLP, _DLP, _DLP,
            _I32P, _I32P, _I32P, _DLP,
            _DLP, _DLP, ctypes.c_double, ctypes.c_int,
            _DLP, _DLP, _DLP,
        ]
        lib.fast_loss_ds_c.restype = ctypes.c_double

        lib.full_loss_16k_c.argtypes = [
            _DLP, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _DLP, _DLP, _DLP, _DLP,
            _I32P, _I32P, _I32P, _DLP,
            _DLP, ctypes.c_int, _DLP, _DLP, _DLP,
        ]
        lib.full_loss_16k_c.restype = ctypes.c_double
        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def pack_sparse_mel(mel_fb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack dense [n_mels, n_bins] triangular Mel matrix into flat C-friendly sparse CSR arrays."""
    n_mels, n_bins = mel_fb.shape
    starts = np.empty(n_mels, dtype=np.int32)
    ends = np.empty(n_mels, dtype=np.int32)
    offsets = np.empty(n_mels, dtype=np.int32)
    weights_list: list[np.ndarray] = []
    cur_off = 0
    for m in range(n_mels):
        nz = np.flatnonzero(mel_fb[m] > 0.0)
        if nz.size == 0:
            starts[m] = 0
            ends[m] = 0
            offsets[m] = cur_off
        else:
            s = int(nz[0])
            e = int(nz[-1]) + 1
            starts[m] = s
            ends[m] = e
            offsets[m] = cur_off
            w = np.ascontiguousarray(mel_fb[m, s:e], dtype=np.float64)
            weights_list.append(w)
            cur_off += e - s
    weights = np.concatenate(weights_list) if weights_list else np.zeros(1, dtype=np.float64)
    return (
        np.ascontiguousarray(starts, dtype=np.int32),
        np.ascontiguousarray(ends, dtype=np.int32),
        np.ascontiguousarray(offsets, dtype=np.int32),
        np.ascontiguousarray(weights, dtype=np.float64),
    )


def dptr(arr: np.ndarray | None) -> int:
    return 0 if arr is None else int(arr.ctypes.data)


def iptr(arr: np.ndarray) -> int:
    return int(arr.ctypes.data)
