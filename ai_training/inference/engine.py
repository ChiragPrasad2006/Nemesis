"""Persistent-KV incremental engine for the quantised Gemma 3 1B Red policy.

Token contract (identical to ``ai_training/gemma3_qlora/adapter.py``)
--------------------------------------------------------------------
A bout is a 2-token header followed by 9-token turn blocks::

    header : [CTRL_ROUND_START, STYLE_X]
    turn   : [dist, ring, angle, stamina, status, hp_diff, clock, RED_ACT, BLUE_ACT]

* ``reset`` feeds the 2-token header once.
* A decision tick feeds **only the delta since the last prediction**: the
  previous turn's ``[RED_ACT] [BLUE_ACT]`` plus the 7 observation tokens of the
  current turn = 9 tokens, in **one** decode pass. The logits of the last token
  predict ``RED_ACT`` for that turn. (The very first turn of a bout has no
  previous turn, so its delta is the 7 observation tokens.)
* ``commit`` appends the resolved 9-token chunk to the window.
* Eviction is **header-preserving**: when the window holds more than
  ``max_turns = (380 - 2 - 7) // 9 = 41`` complete chunks, the oldest whole
  9-token chunk is removed from the KV cache at offsets ``2..10`` and every
  later position is shifted down by 9. The header stays at positions ``0..1``
  and the 9-token stride never drifts.

Backends
--------
``llama-cpp-python`` cannot be built here (no ``nvcc``, Blackwell ``sm_120``,
no Windows CUDA wheel), so the engine drives the official prebuilt
``llama.dll`` through :mod:`ai_training.inference.llama_ctypes`. That is also
the only backend that exposes ``llama_memory_seq_rm`` / ``llama_memory_seq_add``
for the eviction contract above; the ``llama-server`` HTTP API does not.
"""
from __future__ import annotations

import ctypes
import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from ..gemma3_qlora.config import GEMMA_RED_ACT_TOKEN_IDS, GEMMA_UNUSED_BASE
from ..paths import ensure_boxing_sim_on_path, gguf_dir, gguf_search_dirs

ensure_boxing_sim_on_path()

from boxing_sim.actions import STAMINA_GATED  # noqa: E402
from boxing_sim.vocab import (  # noqa: E402
    HEADER_TOKENS,
    ID_TO_SYMBOL,
    MOVE_ID,
    RED_ACT_OFFSET,
    STAM_ID,
    SYMBOL_TO_ID,
    TURN_TOKENS,
    WINDOW_TOKENS,
)

from .llama_ctypes import (  # noqa: E402
    LLAMA_ATTENTION_TYPE_CAUSAL,
    LLAMA_FLASH_ATTN_TYPE_AUTO,
    LLAMA_FLASH_ATTN_TYPE_DISABLED,
    LLAMA_FLASH_ATTN_TYPE_ENABLED,
    LLAMA_FTYPE_NAMES,
    LLAMA_PROCESS_TYPE_DECODE,
    LLAMA_SPLIT_MODE_NONE,
    get_library,
)

#: Preferred directory holding quantised GGUF artefacts.
GGUF_ROOT = gguf_dir()
Q4_PATH = GGUF_ROOT / "nemesis_gemma3_1b_q4_k_m.gguf"
Q8_PATH = GGUF_ROOT / "nemesis_gemma3_1b_q8_0.gguf"

#: Default context: the 380-token window plus headroom for the delta pass.
DEFAULT_N_CTX = 512

#: Number of ``RED_ACT`` candidates (boxing ids 0..20).
N_ACTIONS = 21

#: Observation token slots inside a turn block (0..6).
OBS_SLOTS = 7

#: Slot of the stamina token inside the observation part of a turn block.
STAMINA_SLOT = 3

#: ``RS_LOW`` boxing id - the only bucket where the stamina gate is active.
RS_LOW_ID = STAM_ID["RS_LOW"]

#: The three stamina-gated moves, as boxing ids (``M_DASH``, ``A_HKR``, ``A_UPP``).
GATED_ACTION_IDS: Tuple[int, ...] = tuple(MOVE_ID[name] for name in sorted(STAMINA_GATED))

STYLE_SYMBOLS: Tuple[str, ...] = (
    "STYLE_ADAPTIVE",
    "STYLE_COUNTER",
    "STYLE_SWARMER",
    "STYLE_OUTBOXER",
)

_ZERO_CHUNK = [0] * TURN_TOKENS


def gated_action_ids() -> Tuple[int, ...]:
    """The three actions that ``RS_LOW`` must never emit."""
    return GATED_ACTION_IDS


def available_models() -> Dict[str, Path]:
    """The quantised artefacts that exist on disk across portable search paths."""
    found: Dict[str, Path] = {}
    filenames = (
        ("Q4_K_M", "nemesis_gemma3_1b_q4_k_m.gguf"),
        ("Q8_0", "nemesis_gemma3_1b_q8_0.gguf"),
    )
    for directory in gguf_search_dirs():
        for name, filename in filenames:
            if name in found:
                continue
            candidate = Path(directory) / filename
            if candidate.exists():
                found[name] = candidate
    return found


def release_gpu_memory() -> int:
    """Free every cached GGUF from CUDA VRAM.

    The Phase 5 handshake: on an 8 GB card the quantised model and the QLoRA
    update cannot both live on the GPU, so the inference model has to be out
    of VRAM before the training starts. Returns the number of models freed.
    """
    return _SharedModel.release_all()


def resolve_model_path(quant: str | os.PathLike | None = None) -> Path:
    """Resolve a quantisation name (``Q4_K_M`` / ``Q8_0``) or an explicit path."""
    if quant is None:
        models = available_models()
        if not models:
            raise FileNotFoundError(f"no quantised GGUF found in {GGUF_ROOT}")
        return models["Q4_K_M"] if "Q4_K_M" in models else next(iter(models.values()))
    if isinstance(quant, (str, os.PathLike)) and Path(quant).exists():
        return Path(quant)
    models = available_models()
    key = str(quant).upper()
    if key in models:
        return models[key]
    raise FileNotFoundError(f"unknown quantisation {quant!r}; have {list(models)}")


@dataclass
class StepResult:
    """One decision tick."""

    action: str
    action_id: int
    logits: List[float]
    latency_ms: float
    ctx_len: int
    temperature: float
    masked: Tuple[int, ...] = ()
    ctx_len_peak: int = 0

    def as_dict(self) -> Dict[str, object]:
        return {
            "action": self.action,
            "action_id": self.action_id,
            "latency_ms": self.latency_ms,
            "ctx_len": self.ctx_len,
            "temperature": self.temperature,
        }


@dataclass
class _Session:
    """Mutable KV-cache + window state of one bout."""

    buffer: Deque[List[int]] = field(default_factory=deque)
    pending_obs: List[int] = field(default_factory=list)
    pending_red: Optional[int] = None
    pending_blue: Optional[int] = None
    last_action: Optional[int] = None
    style: str = "STYLE_ADAPTIVE"
    position: int = 0  # tokens decoded into the KV cache
    turns: int = 0
    evictions: int = 0


# --------------------------------------------------------------------- model
class _SharedModel:
    """A ``llama_model`` loaded once per (path, layers) and shared by contexts."""

    _cache: Dict[Tuple[str, int, str], "_SharedModel"] = {}

    def __init__(self, path: Path, n_gpu_layers: int, lib_dir: Optional[str] = None):
        self.lib = get_library(lib_dir)
        defaults = self.lib.check_defaults()
        devs = list(defaults.get("devices") or [])
        self.devices = devs
        self.has_cuda = any("CUDA" in d.upper() for d in devs)
        self.has_gpu_backend = bool(defaults.get("gpu_offload_supported")) and any(
            not d.upper().startswith("CPU") and not d.startswith("dev") for d in devs
        )
        effective_layers = n_gpu_layers if self.has_gpu_backend else 0
        self.path = str(path)
        t0 = time.time()
        params = self.lib.lib.llama_model_default_params()
        params.n_gpu_layers = effective_layers
        params.main_gpu = 0
        params.split_mode = LLAMA_SPLIT_MODE_NONE
        self.model = self.lib.lib.llama_model_load_from_file(
            self.path.encode("utf-8"), params
        )
        if not self.model:
            raise RuntimeError(f"llama_model_load_from_file failed: {self.path}")
        self.load_seconds = round(time.time() - t0, 2)
        self.vocab = self.lib.lib.llama_model_get_vocab(self.model)
        self.n_vocab = int(self.lib.lib.llama_vocab_n_tokens(self.vocab))
        self.ftype = int(self.lib.lib.llama_model_ftype(self.model))
        self.desc = self.lib.model_desc(self.model)
        self.n_gpu_layers = effective_layers
        self.references = 0

    @classmethod
    def get(
        cls, path: Path, n_gpu_layers: int, lib_dir: Optional[str] = None
    ) -> "_SharedModel":
        key = (str(Path(path).resolve()), n_gpu_layers, lib_dir or "")
        shared = cls._cache.get(key)
        if shared is None:
            shared = cls(path, n_gpu_layers, lib_dir)
            cls._cache[key] = shared
        shared.references += 1
        return shared

    @property
    def quantization(self) -> str:
        name = LLAMA_FTYPE_NAMES.get(self.ftype)
        if name:
            return name
        return Path(self.path).stem

    def release(self) -> None:
        """Free the llama model, releasing its CUDA VRAM.

        The model is only freed when nothing references it any more, so a
        connection that still holds a context keeps working.
        """
        if self.model and self.references <= 0:
            self.lib.lib.llama_model_free(self.model)
            self.model = None

    @classmethod
    def release_all(cls) -> int:
        """Free every cached model that has no live reference.

        Returns the number of models that were freed. This is the VRAM
        handshake the Phase 5 adaptation needs: the GGUF must be out of the
        GPU before the QLoRA update starts.
        """
        freed = 0
        for key, shared in list(cls._cache.items()):
            if shared.references <= 0 and shared.model:
                shared.release()
                del cls._cache[key]
                freed += 1
        return freed


# -------------------------------------------------------------------- engine
class Gemma3GGUFEngine:
    """Incremental, persistent-KV Red policy over a quantised Gemma 3 1B GGUF.

    The engine is a *session*: call :meth:`reset` to start a bout, then drive it
    with :meth:`step` (server protocol) or with
    :meth:`observe_decision` + :meth:`commit` (``boxing_sim`` policy contract).
    """

    def __init__(
        self,
        model_path: str | os.PathLike | None = None,
        n_ctx: int = DEFAULT_N_CTX,
        n_gpu_layers: int = -1,
        flash_attn: bool = True,
        n_batch: Optional[int] = None,
        n_ubatch: Optional[int] = None,
        n_threads: int = 4,
        temperature: float = 0.3,
        seed: Optional[int] = None,
        window_tokens: int = WINDOW_TOKENS,
        lib_dir: Optional[str] = None,
        verify_token_map: bool = True,
        verbose: bool = False,
    ):
        self.model_path = resolve_model_path(model_path)
        self.n_ctx = int(n_ctx)
        self.n_gpu_layers = int(n_gpu_layers)
        self.flash_attn = bool(flash_attn)
        self.n_batch = int(n_batch) if n_batch else self.n_ctx
        self.n_ubatch = int(n_ubatch) if n_ubatch else self.n_ctx
        self.n_threads = int(n_threads)
        self.temperature = float(temperature)
        self.window_tokens = int(window_tokens)
        self.verbose = verbose

        self._shared = _SharedModel.get(self.model_path, self.n_gpu_layers, lib_dir)
        self.n_gpu_layers = self._shared.n_gpu_layers
        if not self._shared.has_gpu_backend and n_threads == 4:
            self.n_threads = max(4, min(8, os.cpu_count() or 4))
        self.lib = self._shared.lib
        self._ctx = self._make_context()
        self._session = _Session()
        self._rng = random.Random(seed)
        self._token_ids = self._resolve_token_ids(verify=verify_token_map)
        self._warm = False
        self._ctx_peak = 0
        #: Bumped by the server on every model swap; a session engine whose
        #: generation is stale is rebuilt from the newly loaded model.
        self.generation = 0
        #: (n_ctx - header - observation tokens) // 9 == 41 for a 380 window.
        self.max_turns = max(
            1, (self.window_tokens - HEADER_TOKENS - OBS_SLOTS) // TURN_TOKENS
        )

    # ------------------------------------------------------------------ setup
    def _make_context(self) -> int:
        lib = self.lib.lib
        params = self.lib.lib.llama_context_default_params()
        params.n_ctx = self.n_ctx
        params.n_batch = self.n_batch
        params.n_ubatch = self.n_ubatch
        params.n_seq_max = 1
        params.n_threads = self.n_threads
        params.n_threads_batch = self.n_threads
        params.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL
        if not self.flash_attn:
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED
        elif self._shared.has_cuda:
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED
        else:
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO
        params.offload_kqv = bool(self._shared.has_gpu_backend)
        params.no_perf = True
        ctx = lib.llama_init_from_model(self._shared.model, params)
        if not ctx:
            raise RuntimeError(
                f"llama_init_from_model failed (n_ctx={self.n_ctx}, "
                f"flash_attn={self.flash_attn})"
            )
        return ctx

    def _resolve_token_ids(self, verify: bool = True) -> Dict[int, int]:
        """Map boxing id ``0..62`` to the GGUF token id of ``<unusedN>``."""
        ids: Dict[int, int] = {}
        for boxing_id in range(63):
            text = f"<unused{boxing_id}>"
            found = self.lib.tokenize(self._shared.vocab, text, parse_special=True)
            if len(found) != 1:
                raise RuntimeError(
                    f"{text} tokenizes to {found} - it must be a single token"
                )
            ids[boxing_id] = int(found[0])
        if verify:
            expected = list(GEMMA_RED_ACT_TOKEN_IDS)
            actual = [ids[i] for i in range(N_ACTIONS)]
            if actual != expected:
                raise RuntimeError(
                    "GGUF <unused0..20> ids do not match the HF mapping "
                    f"({actual} != {expected})"
                )
        return ids

    # -------------------------------------------------------------- lifecycle
    def close(self) -> None:
        if self._ctx:
            self.lib.lib.llama_free(self._ctx)
            self._ctx = 0
            self._shared.references -= 1

    def __del__(self):  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass

    @property
    def quantization(self) -> str:
        return self._shared.quantization

    @property
    def model_desc(self) -> str:
        return self._shared.desc

    @property
    def ctx_len(self) -> int:
        return self._session.position

    @property
    def ctx_peak(self) -> int:
        return self._ctx_peak

    def health(self) -> Dict[str, object]:
        session = self._session
        return {
            "model_path": str(self.model_path),
            "quantization": self.quantization,
            "model_desc": self.model_desc,
            "ftype": self._shared.ftype,
            "n_ctx": self.n_ctx,
            "n_gpu_layers": self.n_gpu_layers,
            "flash_attn": self.flash_attn,
            "gpu_offload_supported": self.lib.check_defaults()["gpu_offload_supported"],
            "gpu_offload_active": self._shared.has_gpu_backend,
            "devices": list(self._shared.devices),
            "backend": "llama.dll (ctypes)",
            "warm": self._warm,
            "ctx_len": session.position,
            "ctx_peak": self._ctx_peak,
            "window_tokens": self.window_tokens,
            "max_turns": self.max_turns,
            "turns": session.turns,
            "evictions": session.evictions,
            "style": session.style,
            "tokens_in_cache": session.position,
        }

    # ------------------------------------------------------------------ reset
    def reset(self, red_style: str = "STYLE_ADAPTIVE") -> Dict[str, object]:
        """Clear the KV cache and prime the 2-token header."""
        if red_style not in STYLE_SYMBOLS:
            raise ValueError(f"unknown red style {red_style!r}")
        t0 = time.perf_counter()
        mem = self.lib.lib.llama_get_memory(self._ctx)
        self.lib.lib.llama_memory_clear(mem, True)
        self._session = _Session(style=red_style)
        header = [self._token_ids[SYMBOL_TO_ID["CTRL_ROUND_START"]],
                  self._token_ids[SYMBOL_TO_ID[red_style]]]
        self._session.position = 0
        self._decode(header, want_logits=False)
        self._ctx_peak = max(self._ctx_peak, self._session.position)
        return {
            "ok": True,
            "red_style": red_style,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "ctx_len": self._session.position,
        }

    def new_round(self, red_style: Optional[str] = None) -> None:
        """Round boundary: the simulator resets positions, so drop the window."""
        self.reset(red_style or self._session.style or "STYLE_ADAPTIVE")

    # ----------------------------------------------------------------- decode
    def _decode(self, ids: Sequence[int], want_logits: bool) -> Optional[List[float]]:
        """Feed ``ids`` as one causal pass and return the 21 RED_ACT logits."""
        lib = self.lib.lib
        if not ids:
            return None
        batch = lib.llama_batch_ext_init(self._ctx)
        if not batch:
            raise RuntimeError("llama_batch_ext_init returned NULL")
        try:
            base = self._session.position
            last = len(ids) - 1
            for offset, token in enumerate(ids):
                index = lib.llama_batch_ext_add_token(batch, 0, int(token))
                if index < 0:
                    raise RuntimeError(f"llama_batch_ext_add_token failed: {index}")
                position = ctypes.c_int32(base + offset)
                if not lib.llama_batch_ext_set_pos(batch, index, ctypes.byref(position)):
                    raise RuntimeError("llama_batch_ext_set_pos failed")
                if want_logits and offset == last:
                    lib.llama_batch_ext_set_output_logits(batch, index, True)
            code = lib.llama_process(self._ctx, LLAMA_PROCESS_TYPE_DECODE, batch)
        finally:
            lib.llama_batch_ext_free(batch)
        if code != 0:
            raise RuntimeError(f"llama_process returned {code} (n_ctx={self.n_ctx})")
        self._session.position = base + len(ids)
        self._ctx_peak = max(self._ctx_peak, self._session.position)
        if not want_logits:
            return None
        return self._read_logits()

    def _read_logits(self) -> List[float]:
        lib = self.lib.lib
        pointer = lib.llama_get_logits_ith(self._ctx, -1)
        if not pointer:
            raise RuntimeError("llama_get_logits_ith returned NULL")
        row = (ctypes.c_float * self._shared.n_vocab).from_address(
            ctypes.addressof(pointer.contents)
        )
        return [float(row[self._token_ids[a]]) for a in range(N_ACTIONS)]

    # --------------------------------------------------------------- sampling
    def _sample(
        self,
        logits: Sequence[float],
        stamina_id: int,
        temperature: float,
    ) -> Tuple[int, Tuple[int, ...]]:
        """Mask the stamina-gated moves, then sample (greedy when ``T == 0``)."""
        masked: Tuple[int, ...] = ()
        values = list(logits)
        if stamina_id == RS_LOW_ID:
            masked = GATED_ACTION_IDS
            for action_id in GATED_ACTION_IDS:
                values[action_id] = float("-inf")

        if temperature <= 0.0:
            best = max(range(N_ACTIONS), key=lambda i: values[i])
            return best, masked

        top = max(values)
        weights = [math.exp((v - top) / temperature) for v in values]
        total = sum(weights)
        if not math.isfinite(total) or total <= 0.0:  # pragma: no cover - defensive
            return max(range(N_ACTIONS), key=lambda i: values[i]), masked
        draw = self._rng.random() * total
        running = 0.0
        for action_id, weight in enumerate(weights):
            running += weight
            if draw <= running:
                return action_id, masked
        return N_ACTIONS - 1, masked

    def _resolve_token(self, token: str | int) -> int:
        """A symbol or a boxing id -> GGUF token id."""
        if isinstance(token, str):
            if token not in SYMBOL_TO_ID:
                raise ValueError(f"unknown boxing symbol {token!r}")
            boxing_id = SYMBOL_TO_ID[token]
        else:
            boxing_id = int(token)
            if not 0 <= boxing_id < 63:
                raise ValueError(f"boxing id out of range: {boxing_id}")
        return self._token_ids[boxing_id]

    # --------------------------------------------------------------- eviction
    def _evict_if_needed(self) -> int:
        """Drop the oldest whole 9-token chunk, keeping the header at 0..1."""
        session = self._session
        evicted = 0
        while len(session.buffer) > self.max_turns and session.buffer:
            session.buffer.popleft()
            mem = self.lib.lib.llama_get_memory(self._ctx)
            if not self.lib.lib.llama_memory_seq_rm(
                mem, 0, HEADER_TOKENS, HEADER_TOKENS + TURN_TOKENS
            ):
                raise RuntimeError("llama_memory_seq_rm failed on a 9-token chunk")
            self.lib.lib.llama_memory_seq_add(
                mem, 0, HEADER_TOKENS + TURN_TOKENS, -1, -TURN_TOKENS
            )
            session.position -= TURN_TOKENS
            session.evictions += 1
            evicted += 1
        return evicted

    def _append_chunk(self) -> None:
        """Move the just-decided observation + resolved actions into the window."""
        session = self._session
        if len(session.pending_obs) != OBS_SLOTS or session.pending_red is None:
            return
        blue = session.pending_blue
        session.buffer.append(
            list(session.pending_obs) + [session.pending_red, blue]
        )
        session.pending_obs = []
        session.pending_red = None
        session.pending_blue = None
        session.turns += 1
        self._evict_if_needed()

    # ------------------------------------------------------------------- step
    def step(
        self,
        prev_blue_act: str | int | None = None,
        obs: Sequence[str | int] | None = None,
        red_stam: str | int | None = None,
        temperature: float | None = None,
    ) -> StepResult:
        """One decision tick: feed ``[prev RED_ACT][prev BLUE_ACT] + 7 obs``.

        ``prev_blue_act`` is the Blue action of the turn that just resolved; it
        is ``None`` for the first turn of a bout.
        """
        if obs is None or len(obs) != OBS_SLOTS:
            raise ValueError(f"obs must hold {OBS_SLOTS} tokens")
        session = self._session
        t0 = time.perf_counter()

        obs_ids = [self._resolve_token(token) for token in obs]
        delta: List[int] = []
        if session.pending_red is not None:
            if prev_blue_act is None:
                raise ValueError("prev_blue_act is required after the first turn")
            blue_id = self._resolve_token(prev_blue_act)
            session.pending_blue = blue_id
            delta.extend([session.pending_red, blue_id])
        delta.extend(obs_ids)

        logits = self._decode(delta, want_logits=True)
        if delta and session.pending_blue is not None:
            self._append_chunk()

        stamina_token = red_stam if red_stam is not None else obs[STAMINA_SLOT]
        stamina_id = (
            SYMBOL_TO_ID[stamina_token]
            if isinstance(stamina_token, str)
            else int(stamina_token)
        )
        temp = self.temperature if temperature is None else float(temperature)
        action_id, masked = self._sample(logits, stamina_id, temp)

        session.pending_obs = obs_ids
        session.pending_red = self._token_ids[action_id]
        session.pending_blue = None
        session.last_action = action_id
        self._warm = True

        return StepResult(
            action=ID_TO_SYMBOL[action_id],
            action_id=action_id,
            logits=list(logits),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            ctx_len=session.position,
            temperature=temp,
            masked=masked,
            ctx_len_peak=self._ctx_peak,
        )

    # ------------------------------------------------- boxing_sim policy API
    def observe_decision(self, observation) -> Tuple[int, None]:
        """``boxing_sim`` policy entry point (no leakage: only an Observation)."""
        obs = [
            observation.dist,
            observation.ring,
            observation.angle,
            observation.red_stamina,
            observation.status,
            observation.hp_diff,
            observation.clock,
        ]
        result = self.step(prev_blue_act=None, obs=obs, temperature=self.temperature)
        return result.action_id, None

    def decide(self, observation) -> int:
        return self.observe_decision(observation)[0]

    def commit(self, action_symbol: str, blue_symbol: str) -> None:
        """Append the resolved turn and push its 2 action tokens into the cache."""
        session = self._session
        if len(session.pending_obs) != OBS_SLOTS:
            return
        red_id = self._resolve_token(action_symbol)
        blue_id = self._resolve_token(blue_symbol)
        self._decode([red_id, blue_id], want_logits=False)
        session.pending_red = red_id
        session.pending_blue = blue_id
        self._append_chunk()

    # ------------------------------------------------------------ diagnostics
    def cache_length(self) -> int:
        """Tokens currently decoded into the KV cache."""
        return self._session.position

    def window_length(self) -> int:
        """Tokens the policy logically sees (header + whole chunks + pending)."""
        return (
            HEADER_TOKENS
            + TURN_TOKENS * len(self._session.buffer)
            + len(self._session.pending_obs)
        )

    def sequence_positions(self) -> Tuple[int, int]:
        """``(min, max)`` absolute positions held by the KV memory."""
        mem = self.lib.lib.llama_get_memory(self._ctx)
        return (
            0,
            int(self.lib.lib.llama_memory_seq_pos_max(mem, 0)),
        )

    # ----------------------------------------------------------------- warmup
    def warmup(self, turns: int = 24, style: str = "STYLE_ADAPTIVE") -> Dict[str, object]:
        """Prime the CUDA kernels so the first real fight tick has no cold spike."""
        self.reset(style)
        stamps = ("RS_HIGH", "RS_MID", "RS_LOW")
        dists = ("D_CLINCH", "D_CLOSE", "D_MID", "D_FAR")
        rings = ("R_CENTER", "R_RED_ROPE", "R_BLUE_ROPE")
        angles = ("ANG_ALIGNED", "ANG_B_FLANK_L", "ANG_CUT_R")
        statuses = ("ST_NEUTRAL", "ST_RED_CHAIN", "ST_BLUE_GASSED")
        hps = ("HP_EVEN", "HP_RED_LEAD", "HP_BLUE_LEAD")
        clocks = ("CLK_EARLY", "CLK_MID", "CLK_LATE", "CLK_FINAL_LATE")
        previous_blue: Optional[str] = "N_IDL"
        t0 = time.perf_counter()
        result = None
        for index in range(max(1, turns)):
            obs = [
                dists[index % len(dists)],
                rings[index % len(rings)],
                angles[index % len(angles)],
                stamps[index % len(stamps)],
                statuses[index % len(statuses)],
                hps[index % len(hps)],
                clocks[index % len(clocks)],
            ]
            result = self.step(prev_blue_act=previous_blue, obs=obs)
            previous_blue = result.action
        self.reset(style)
        self._warm = True
        return {
            "turns": int(turns),
            "wall_ms": (time.perf_counter() - t0) * 1000.0,
            "last_latency_ms": 0.0 if result is None else result.latency_ms,
        }
