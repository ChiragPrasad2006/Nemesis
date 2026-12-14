"""Minimal ``ctypes`` binding for the prebuilt ``llama.dll`` (llama.cpp).

Why not ``llama-cpp-python``?
-----------------------------
The project venv has **no CUDA toolkit** (``nvcc`` is absent) and the machine is
an RTX 5060 Ti (Blackwell, ``sm_120``), so ``llama-cpp-python`` cannot be built
with CUDA support here and no prebuilt Windows CUDA wheel exists. The official
llama.cpp Windows CUDA binaries (build 13075, commit ``c0bdc415b``) are already
installed in ``D:\\llama.cpp``, so this module binds ``llama.dll`` directly.
That gives the engine exactly what Phase 3 needs - a persistent KV cache plus
precise ``llama_memory_seq_rm`` / ``llama_memory_seq_add`` control for the
header-preserving 9-token chunk eviction - which the ``llama-server`` HTTP API
does not expose.

The struct layouts below mirror ``include/llama.h`` **of that exact commit**
(downloaded to ``D:\\MLops\\nemesis_exports\\llama_cpp\\include\\llama.h``).
Every struct is passed by value or pointer with the C ABI, so a layout mismatch
is fatal - :func:`load_library` therefore sanity-checks the default parameter
structs on load.
"""
from __future__ import annotations

import ctypes
import os
import sys
from ctypes import (
    POINTER,
    Structure,
    c_bool,
    c_char_p,
    c_float,
    c_int32,
    c_int64,
    c_size_t,
    c_uint32,
    c_void_p,
)
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from ..paths import REPO_ROOT, runtime_dir, user_data_root

# --- enums used below ------------------------------------------------------
LLAMA_FLASH_ATTN_TYPE_AUTO = -1
LLAMA_FLASH_ATTN_TYPE_DISABLED = 0
LLAMA_FLASH_ATTN_TYPE_ENABLED = 1

LLAMA_PROCESS_TYPE_ENCODE = 0
LLAMA_PROCESS_TYPE_DECODE = 1

LLAMA_ATTENTION_TYPE_UNSPECIFIED = -1
LLAMA_ATTENTION_TYPE_CAUSAL = 0

LLAMA_SPLIT_MODE_NONE = 0

#: ``llama_ftype`` values for the file types Phase 3 produces.
LLAMA_FTYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
}

#: Candidate install locations for the prebuilt Windows binaries.
DEFAULT_SEARCH_DIRS: Tuple[str, ...] = (
    r"D:\llama.cpp",
    r"C:\llama.cpp",
    r"D:\MLops\llama.cpp",
    r"D:\tools\llama.cpp",
)


class LlamaModelParams(Structure):
    """``struct llama_model_params`` (commit c0bdc415b)."""

    _fields_ = [
        ("devices", c_void_p),
        ("tensor_buft_overrides", c_void_p),
        ("n_gpu_layers", c_int32),
        ("split_mode", c_int32),
        ("load_mode", c_int32),
        ("lazy_mode", c_int32),
        ("main_gpu", c_int32),
        ("tensor_split", c_void_p),
        ("progress_callback", c_void_p),
        ("progress_callback_user_data", c_void_p),
        ("kv_overrides", c_void_p),
        ("vocab_only", c_bool),
        ("check_tensors", c_bool),
        ("use_extra_bufts", c_bool),
        ("no_host", c_bool),
        ("no_alloc", c_bool),
        ("load_mtp", c_bool),
    ]


class LlamaContextParams(Structure):
    """``struct llama_context_params`` (commit c0bdc415b)."""

    _fields_ = [
        ("n_ctx", c_uint32),
        ("n_batch", c_uint32),
        ("n_ubatch", c_uint32),
        ("n_seq_max", c_uint32),
        ("n_rs_seq", c_uint32),
        ("n_outputs_max", c_uint32),
        ("n_outputs_max_per_seq", c_uint32),
        ("n_threads", c_int32),
        ("n_threads_batch", c_int32),
        ("ctx_type", c_int32),
        ("rope_scaling_type", c_int32),
        ("pooling_type", c_int32),
        ("attention_type", c_int32),
        ("flash_attn_type", c_int32),
        ("rope_freq_base", c_float),
        ("rope_freq_scale", c_float),
        ("yarn_ext_factor", c_float),
        ("yarn_attn_factor", c_float),
        ("yarn_beta_fast", c_float),
        ("yarn_beta_slow", c_float),
        ("yarn_orig_ctx", c_uint32),
        ("cb_eval", c_void_p),
        ("cb_eval_user_data", c_void_p),
        ("type_k", c_int32),
        ("type_v", c_int32),
        ("moe_cache_size", c_size_t),
        ("moe_cache_cpu_share", c_float),
        ("abort_callback", c_void_p),
        ("abort_callback_data", c_void_p),
        ("embeddings", c_bool),
        ("offload_kqv", c_bool),
        ("no_perf", c_bool),
        ("op_offload", c_bool),
        ("swa_full", c_bool),
        ("kv_unified", c_bool),
        ("samplers", c_void_p),
        ("n_samplers", c_size_t),
        ("ctx_other", c_void_p),
    ]


def _find_library_dir() -> Path:
    env = os.environ.get("NEMESIS_LLAMA_DIR")
    candidates: List[Path] = []
    if env:
        candidates.append(Path(env))
    candidates.extend([
        runtime_dir() / "llama.cpp",
        REPO_ROOT / "runtime" / "llama.cpp",
        REPO_ROOT / "llama.cpp",
        user_data_root() / "runtime" / "llama.cpp",
    ])
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend([
            exe_dir / "runtime" / "llama.cpp",
            exe_dir / "llama.cpp",
        ])
    candidates.extend(Path(p) for p in DEFAULT_SEARCH_DIRS)
    for candidate in candidates:
        if (candidate / "llama.dll").exists():
            return candidate
    raise FileNotFoundError(
        "llama.dll not found. Run NemesisSetup.exe (or scripts/download_model.py --llama) "
        "to download the llama.cpp b13075 runtime, or set NEMESIS_LLAMA_DIR "
        f"(searched: {[str(c) for c in candidates]})"
    )


class LlamaLibrary:
    """Typed wrapper over the ``llama.dll`` C API (the subset Phase 3 uses)."""

    def __init__(self, lib_dir: Optional[Path] = None):
        self.lib_dir = Path(lib_dir) if lib_dir is not None else _find_library_dir()
        if hasattr(os, "add_dll_directory"):
            self._dll_dir_handle = os.add_dll_directory(str(self.lib_dir))
            # ggml/cublas DLLs sit next to llama.dll; make the loader find them.
            os.environ["PATH"] = str(self.lib_dir) + os.pathsep + os.environ.get("PATH", "")
        else:  # pragma: no cover - non-Windows
            self._dll_dir_handle = None
        self.lib = ctypes.CDLL(str(self.lib_dir / "llama.dll"))
        self._load_backends()
        self._declare()
        if hasattr(self.lib, "llama_log_set"):
            self.lib.llama_log_set.argtypes = [_LOG_CALLBACK, c_void_p]
            self.lib.llama_log_set.restype = None
            self.lib.llama_log_set(_log_to_stderr, None)
        self.lib.llama_backend_init()

    def _load_backends(self) -> None:
        """Register the ggml backends (CPU + CUDA DLLs sit next to llama.dll).

        Build 13075 does not auto-register them inside ``llama_backend_init``;
        without this call ``llama_model_load_from_file`` fails with
        "no backends are loaded".
        """
        self.ggml = None
        ggml_path = self.lib_dir / "ggml.dll"
        if not ggml_path.exists():
            return
        self.ggml = ctypes.CDLL(str(ggml_path))
        if hasattr(self.ggml, "ggml_backend_load_all_from_path"):
            self.ggml.ggml_backend_load_all_from_path.argtypes = [c_char_p]
            self.ggml.ggml_backend_load_all_from_path.restype = None
            self.ggml.ggml_backend_load_all_from_path(str(self.lib_dir).encode("utf-8"))
        elif hasattr(self.ggml, "ggml_backend_load_all"):
            self.ggml.ggml_backend_load_all.argtypes = []
            self.ggml.ggml_backend_load_all.restype = None
            self.ggml.ggml_backend_load_all()

    def devices(self) -> List[str]:
        """Names of the registered ggml devices (``CUDA0``, ``CPU``, ...)."""
        if self.ggml is None or not hasattr(self.ggml, "ggml_backend_dev_count"):
            return []
        lib = self.ggml
        lib.ggml_backend_dev_count.argtypes = []
        lib.ggml_backend_dev_count.restype = c_size_t
        count = int(lib.ggml_backend_dev_count())
        if count <= 0 or not hasattr(lib, "ggml_backend_dev_get"):
            return []
        lib.ggml_backend_dev_get.argtypes = [c_size_t]
        lib.ggml_backend_dev_get.restype = c_void_p
        name_fn = getattr(lib, "ggml_backend_dev_name", None)
        if name_fn is None and (self.lib_dir / "ggml-base.dll").exists():
            name_fn = getattr(
                ctypes.CDLL(str(self.lib_dir / "ggml-base.dll")), "ggml_backend_dev_name", None
            )
        names: List[str] = []
        for index in range(count):
            device = lib.ggml_backend_dev_get(index)
            if not device or name_fn is None:
                names.append(f"dev{index}")
                continue
            name_fn.argtypes = [c_void_p]
            name_fn.restype = c_char_p
            raw = name_fn(device)
            names.append(raw.decode("utf-8", "replace") if raw else f"dev{index}")
        return names

    # ------------------------------------------------------------- prototypes
    def _declare(self) -> None:
        lib = self.lib

        lib.llama_backend_init.argtypes = []
        lib.llama_backend_init.restype = None

        lib.llama_supports_gpu_offload.argtypes = []
        lib.llama_supports_gpu_offload.restype = c_bool

        lib.llama_model_default_params.argtypes = []
        lib.llama_model_default_params.restype = LlamaModelParams

        lib.llama_context_default_params.argtypes = []
        lib.llama_context_default_params.restype = LlamaContextParams

        lib.llama_model_load_from_file.argtypes = [c_char_p, LlamaModelParams]
        lib.llama_model_load_from_file.restype = c_void_p

        lib.llama_model_free.argtypes = [c_void_p]
        lib.llama_model_free.restype = None

        lib.llama_init_from_model.argtypes = [c_void_p, LlamaContextParams]
        lib.llama_init_from_model.restype = c_void_p

        lib.llama_free.argtypes = [c_void_p]
        lib.llama_free.restype = None

        lib.llama_n_ctx.argtypes = [c_void_p]
        lib.llama_n_ctx.restype = c_uint32

        lib.llama_n_batch.argtypes = [c_void_p]
        lib.llama_n_batch.restype = c_uint32

        lib.llama_model_get_vocab.argtypes = [c_void_p]
        lib.llama_model_get_vocab.restype = c_void_p

        lib.llama_vocab_n_tokens.argtypes = [c_void_p]
        lib.llama_vocab_n_tokens.restype = c_int32

        lib.llama_model_desc.argtypes = [c_void_p, c_char_p, c_size_t]
        lib.llama_model_desc.restype = c_int32

        lib.llama_model_ftype.argtypes = [c_void_p]
        lib.llama_model_ftype.restype = c_int32

        lib.llama_tokenize.argtypes = [
            c_void_p, c_char_p, c_int32, POINTER(c_int32), c_int32, c_bool, c_bool
        ]
        lib.llama_tokenize.restype = c_int32

        lib.llama_get_memory.argtypes = [c_void_p]
        lib.llama_get_memory.restype = c_void_p

        lib.llama_memory_clear.argtypes = [c_void_p, c_bool]
        lib.llama_memory_clear.restype = None

        lib.llama_memory_seq_rm.argtypes = [c_void_p, c_int32, c_int32, c_int32]
        lib.llama_memory_seq_rm.restype = c_bool

        lib.llama_memory_seq_add.argtypes = [c_void_p, c_int32, c_int32, c_int32, c_int32]
        lib.llama_memory_seq_add.restype = None

        lib.llama_memory_seq_pos_max.argtypes = [c_void_p, c_int32]
        lib.llama_memory_seq_pos_max.restype = c_int32

        lib.llama_batch_ext_init.argtypes = [c_void_p]
        lib.llama_batch_ext_init.restype = c_void_p

        lib.llama_batch_ext_free.argtypes = [c_void_p]
        lib.llama_batch_ext_free.restype = None

        lib.llama_batch_ext_clear.argtypes = [c_void_p]
        lib.llama_batch_ext_clear.restype = None

        lib.llama_batch_ext_add_token.argtypes = [c_void_p, c_int32, c_int32]
        lib.llama_batch_ext_add_token.restype = c_int32

        lib.llama_batch_ext_set_pos.argtypes = [c_void_p, c_int32, POINTER(c_int32)]
        lib.llama_batch_ext_set_pos.restype = c_bool

        lib.llama_batch_ext_set_output_logits.argtypes = [c_void_p, c_int32, c_bool]
        lib.llama_batch_ext_set_output_logits.restype = c_bool

        lib.llama_process.argtypes = [c_void_p, c_int32, c_void_p]
        lib.llama_process.restype = c_int32

        lib.llama_get_logits_ith.argtypes = [c_void_p, c_int32]
        lib.llama_get_logits_ith.restype = POINTER(c_float)

    # ------------------------------------------------------------- helpers
    def check_defaults(self) -> dict:
        """Sanity-check that the struct layouts match this DLL."""
        model_params = self.lib.llama_model_default_params()
        ctx_params = self.lib.llama_context_default_params()
        # A layout mismatch shows up as nonsense here long before it crashes.
        if not (0 < ctx_params.n_ctx <= 1 << 24):
            raise RuntimeError(
                f"llama_context_params layout mismatch (n_ctx={ctx_params.n_ctx}) - "
                "the ctypes struct does not match llama.dll"
            )
        if not (0 < ctx_params.n_batch <= 1 << 24):
            raise RuntimeError("llama_context_params layout mismatch (n_batch)")
        return {
            "devices": self.devices(),
            "default_n_ctx": int(ctx_params.n_ctx),
            "default_n_batch": int(ctx_params.n_batch),
            "default_n_ubatch": int(ctx_params.n_ubatch),
            "default_n_gpu_layers": int(model_params.n_gpu_layers),
            "gpu_offload_supported": bool(self.lib.llama_supports_gpu_offload()),
        }

    def model_desc(self, model: int) -> str:
        buf = ctypes.create_string_buffer(256)
        self.lib.llama_model_desc(model, buf, ctypes.sizeof(buf))
        return buf.value.decode("utf-8", "replace")

    def tokenize(self, vocab: int, text: str, parse_special: bool = True) -> List[int]:
        data = text.encode("utf-8")
        capacity = max(8, len(data) + 8)
        tokens = (c_int32 * capacity)()
        count = self.lib.llama_tokenize(
            vocab, data, len(data), tokens, capacity, False, parse_special
        )
        if count < 0:
            raise RuntimeError(f"tokenize({text!r}) failed: {count}")
        return [int(tokens[i]) for i in range(count)]


#: ``ggml_log_level`` values of the callback below.
GGML_LOG_LEVEL_DEBUG = 1
GGML_LOG_LEVEL_INFO = 2
GGML_LOG_LEVEL_WARN = 3
GGML_LOG_LEVEL_ERROR = 4
GGML_LOG_LEVEL_CONT = 5

#: Only WARN and above is shown unless ``NEMESIS_LLAMA_VERBOSE`` is set.
MIN_LOG_LEVEL = GGML_LOG_LEVEL_DEBUG if os.environ.get("NEMESIS_LLAMA_VERBOSE") else GGML_LOG_LEVEL_WARN

_LOG_CALLBACK = ctypes.CFUNCTYPE(None, c_int32, c_char_p, c_void_p)


@_LOG_CALLBACK
def _log_to_stderr(level: int, text, user_data) -> None:  # noqa: ANN001
    """Forward llama.cpp/ggml log lines at ``>= MIN_LOG_LEVEL``.

    The default handler prints every graph-building line, which floods the
    console (and any redirected log file) during the per-turn decode loop.
    """
    if text is None or level < MIN_LOG_LEVEL:
        return
    import sys

    sys.stderr.write(text.decode("utf-8", "replace"))
    sys.stderr.flush()


_LIBRARY: Optional[LlamaLibrary] = None


def get_library(lib_dir: Optional[str] = None) -> LlamaLibrary:
    """Load (once) and return the shared :class:`LlamaLibrary`."""
    global _LIBRARY
    if _LIBRARY is None:
        _LIBRARY = LlamaLibrary(Path(lib_dir) if lib_dir else None)
        _LIBRARY.check_defaults()
    return _LIBRARY
