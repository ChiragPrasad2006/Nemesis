"""Closed-loop Gemma 3 policy + adapter (de)serialisation.

``Gemma3RedPolicy`` implements exactly the same contract as the Phase 1
``MiniTransformerRedPolicy``:

* ``observe_decision(obs) -> (action_id, predicted_blue_action)`` - the only
  entry point receives an :class:`Observation`, which has no field for Blue's
  *current* action, so no leakage is possible;
* ``decide(obs) -> action_id``;
* ``commit(action_symbol, blue_symbol)`` - called *after* the turn resolves.

Window discipline
-----------------
The simulator emits one 9-token block per turn::

    [dist, ring, angle, stamina, status, hp, clock, RED_ACT, BLUE_ACT]

Red commits at slot 7 and Blue is revealed at slot 8, so a live policy can
only ever have seen slots 0-7 of the turn it is deciding on. The policy keeps
a **strict 9-token sliding window**: the 7 tokens known for the current turn
plus the previously resolved turns, and evicts the oldest *whole* 9-token
chunk when the window overflows.

KV cache
--------
Gemma 3 uses a hybrid cache (alternating sliding- and full-attention layers),
so eviction has to trim **every** layer by the same number of tokens.
:func:`trim_cache_head` does that and keeps the sliding layers' bookkeeping
(``cumulative_length``) in sync.

Position ids stay **absolute and monotonic** across evictions. Gemma 3 uses
RoPE, which is relative, so an absolute offset does not change the attention
scores - but restarting the positions at the (shortened) cache length *does*
misalign the query against the cached keys, because the retained keys were
rotated with their original positions. Keeping the positions monotonic makes
the incremental decode equivalent to a fresh forward over the same retained
window (verified in ``ai_training/tests/test_phase2.py``).
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence, Tuple

import torch

from ..paths import ensure_boxing_sim_on_path

ensure_boxing_sim_on_path()

from boxing_sim.actions import legal_actions  # noqa: E402
from boxing_sim.policies.observation import Observation  # noqa: E402
from boxing_sim.vocab import (  # noqa: E402
    HEADER_TOKENS,
    ID_TO_SYMBOL,
    SYMBOL_TO_ID,
    TURN_TOKENS,
    WINDOW_TOKENS,
)

from .config import GEMMA_RED_ACT_TOKEN_IDS, GEMMA_UNUSED_BASE

#: Tokens of a turn that are known *before* Red commits (slots 0-6).
KNOWN_TURN_TOKENS = TURN_TOKENS - 2

#: Slot of the RED_ACT token inside a 9-token turn block.
RED_ACT_SLOT = 7

STYLE_TOKEN_IDS = {
    "STYLE_ADAPTIVE": SYMBOL_TO_ID["STYLE_ADAPTIVE"],
    "STYLE_COUNTER": SYMBOL_TO_ID["STYLE_COUNTER"],
    "STYLE_SWARMER": SYMBOL_TO_ID["STYLE_SWARMER"],
    "STYLE_OUTBOXER": SYMBOL_TO_ID["STYLE_OUTBOXER"],
}

HEADER_CTRL = SYMBOL_TO_ID["CTRL_ROUND_START"]


def boxing_to_gemma(token_id: int) -> int:
    """Boxing id (``0..62``) -> Gemma id (``6..68``)."""
    return token_id + GEMMA_UNUSED_BASE


def gemma_to_boxing(token_id: int) -> int:
    """Gemma id (``6..68``) -> boxing id (``0..62``)."""
    return token_id - GEMMA_UNUSED_BASE


def trim_cache_head(cache, offset: int, count: int) -> None:
    """Remove ``count`` tokens starting at absolute index ``offset``.

    Every layer of a hybrid cache is trimmed by the same amount, and the
    sliding-window layers' ``cumulative_length`` bookkeeping is corrected so
    that the mask sizes stay consistent.
    """
    if count <= 0:
        return
    for layer in cache.layers:
        layer.keys = torch.cat(
            [layer.keys[:, :, :offset, :], layer.keys[:, :, offset + count:, :]], dim=2
        ).contiguous()
        layer.values = torch.cat(
            [layer.values[:, :, :offset, :], layer.values[:, :, offset + count:, :]], dim=2
        ).contiguous()
        if hasattr(layer, "cumulative_length"):
            layer.cumulative_length -= count


@dataclass
class Decision:
    """Bookkeeping for one live decision (used by the evaluator)."""

    turn: int
    action_id: int
    action_symbol: str
    legal_ids: Tuple[int, ...]


class Gemma3RedPolicy:
    """Live Red policy backed by the fine-tuned Gemma 3 1B adapter.

    Parameters
    ----------
    model : the PEFT-wrapped Gemma 3 model (4-bit + LoRA + trainable tokens)
    style : one of the four teacher personas; it is fed to the model through
            the header token so the network knows which persona to imitate.
    temperature : softmax temperature for sampling the action.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        style: str,
        device: torch.device | str = "cuda:0",
        temperature: float = 0.3,
        seed: Optional[int] = None,
        window_tokens: int = WINDOW_TOKENS,
    ):
        if style not in STYLE_TOKEN_IDS:
            raise ValueError(f"unknown red style {style!r}")
        self.model = model
        self.style = style
        self.style_id = STYLE_TOKEN_IDS[style]
        self.device = torch.device(device)
        self.temperature = temperature
        self.rng = random.Random(seed)
        self.generator = torch.Generator(device=self.device)
        if seed is not None:
            self.generator.manual_seed(seed)
        self.window_tokens = window_tokens
        # header + completed turns + the 7 tokens known for the current turn
        # must fit inside the window.
        self.max_turns = max(
            1, (window_tokens - HEADER_TOKENS - KNOWN_TURN_TOKENS) // TURN_TOKENS
        )
        # A plain deque (not maxlen) so the eviction stays in lock-step with
        # the KV-cache trimming below.
        self._buffer: Deque[List[int]] = deque()
        self._pending_turn: List[int] = []
        self._header: List[int] = [HEADER_CTRL, self.style_id]
        self.last_prediction: Optional[str] = None
        self.history: List[Decision] = []

        # --- incremental decoding state -----------------------------------
        self._cache = None
        self._cached_ids: List[int] = []  # Gemma ids currently in the cache
        self._position = 0  # absolute position of the next token

    # ------------------------------------------------------------------ setup
    def reset(self) -> None:
        """Start a fresh bout (new round header, empty window)."""
        self._buffer.clear()
        self._pending_turn = []
        self._header = [HEADER_CTRL, self.style_id]
        self.last_prediction = None
        self.history.clear()
        self._reset_cache()

    def new_round(self) -> None:
        """Round boundary: the sim resets positions, so drop the window."""
        self._buffer.clear()
        self._pending_turn = []
        self._header = [HEADER_CTRL, self.style_id]
        self._reset_cache()

    def _reset_cache(self) -> None:
        self._cache = None
        self._cached_ids = []
        self._position = 0

    # ------------------------------------------------------------- internals
    def _obs_tokens(self, obs: Observation) -> List[int]:
        return [
            SYMBOL_TO_ID[obs.dist],
            SYMBOL_TO_ID[obs.ring],
            SYMBOL_TO_ID[obs.angle],
            SYMBOL_TO_ID[obs.red_stamina],
            SYMBOL_TO_ID[obs.status],
            SYMBOL_TO_ID[obs.hp_diff],
            SYMBOL_TO_ID[obs.clock],
        ]

    def _context_ids(self) -> List[int]:
        """The token ids the model sees (header + buffered turns + pending)."""
        ids: List[int] = list(self._header)
        for chunk in self._buffer:
            ids.extend(chunk)
        ids.extend(self._pending_turn)
        return ids

    def _new_cache(self):
        from transformers import DynamicCache

        base = getattr(self.model, "base_model", None)
        config = getattr(base, "config", None)
        if config is None:
            config = getattr(self.model, "config", None)
        return DynamicCache(config=config)

    def _forward_ids(self, ids: Sequence[int]) -> torch.Tensor:
        """Feed ``ids`` incrementally and return the logits of the last one.

        ``logits_to_keep=1`` materialises only the final position's logits.
        Gemma 3 has a 262 144-token vocabulary, so the unrestricted head
        would allocate ``7 x 262 144`` floats per forward (and 5.8 GiB for a
        full 380-token window). The restricted head is *bit-identical* to
        the unrestricted one for that position (verified: max abs diff 0.0)
        and keeps the peak VRAM flat.
        """
        if self._cache is None:
            self._cache = self._new_cache()

        gemma_ids = [boxing_to_gemma(i) for i in ids]
        tensor = torch.tensor(gemma_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        positions = torch.arange(
            self._position, self._position + len(gemma_ids), device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            out = self.model(
                input_ids=tensor,
                position_ids=positions,
                past_key_values=self._cache,
                use_cache=True,
                logits_to_keep=1,
            )
        self._position += len(gemma_ids)
        self._cached_ids.extend(gemma_ids)
        return out.logits[0, -1]

    def _evict_if_needed(self) -> None:
        """Drop the oldest whole 9-token turn chunk when the window overflows.

        The KV cache is trimmed by exactly one chunk, so the cache length
        always stays a multiple of the chunk size (plus the header).
        """
        while len(self._buffer) > self.max_turns and self._buffer:
            self._buffer.popleft()
            if self._cache is not None:
                trim_cache_head(self._cache, HEADER_TOKENS, TURN_TOKENS)
                del self._cached_ids[HEADER_TOKENS : HEADER_TOKENS + TURN_TOKENS]

    # --------------------------------------------------------------- policy API
    def observe_decision(self, obs: Observation) -> Tuple[int, Optional[str]]:
        """Pick an action for ``obs`` (never sees Blue's current action)."""
        self._pending_turn = self._obs_tokens(obs)
        self.last_prediction = None

        # The cache holds the header plus the resolved turns; the 7 tokens of
        # the current turn are new input. The logits of the last position
        # predict the RED_ACT token (slot 7 of the turn block).
        if self._cache is None:
            # First turn: prime the cache with the header.
            self._forward_ids(self._header)
        logits = self._forward_ids(self._pending_turn)

        # Legal moves for the current stamina.
        allowed = tuple(SYMBOL_TO_ID[name] for name in legal_actions(obs.stam_red))
        allowed = tuple(a for a in allowed if 0 <= a < 21)
        if not allowed:
            allowed = tuple(range(21))

        action_id = self._sample(logits, allowed)
        symbol = ID_TO_SYMBOL[action_id]
        self.history.append(
            Decision(
                turn=obs.turn,
                action_id=action_id,
                action_symbol=symbol,
                legal_ids=allowed,
            )
        )
        return action_id, self.last_prediction

    def _sample(self, logits: torch.Tensor, allowed: Sequence[int]) -> int:
        """Sample an action id from the logits restricted to ``allowed``."""
        cols = torch.tensor(
            [boxing_to_gemma(a) for a in allowed], dtype=torch.long, device=logits.device
        )
        restricted = logits.index_select(-1, cols).float()
        probs = torch.softmax(restricted / max(self.temperature, 1e-6), dim=-1)
        pick = int(torch.multinomial(probs, 1, generator=self.generator).item())
        return allowed[pick]

    def decide(self, obs: Observation) -> int:
        """No-leak entry point: the only argument is the observation snapshot."""
        return self.observe_decision(obs)[0]

    def commit(self, action_symbol: str, blue_symbol: str) -> None:
        """Append the resolved turn to the window.

        Called by the evaluator *after* the simulator has resolved the turn,
        so the 9-token chunk matches the training layout exactly:
        ``[obs7, red_act, blue_act]``.
        """
        if len(self._pending_turn) != KNOWN_TURN_TOKENS:
            return
        chunk = list(self._pending_turn)
        chunk.append(SYMBOL_TO_ID[action_symbol])
        chunk.append(SYMBOL_TO_ID[blue_symbol])
        self._buffer.append(chunk)
        self._pending_turn = []

        # The two remaining tokens of the turn (RED_ACT, BLUE_ACT) are now
        # known, so they can be pushed into the KV cache.
        if self._cache is not None:
            self._forward_ids(chunk[-2:])

        self._evict_if_needed()

    # ------------------------------------------------------------ diagnostics
    def cache_length(self) -> int:
        """Number of tokens currently held by the KV cache."""
        return len(self._cached_ids)

    def window_length(self) -> int:
        """Number of tokens the policy logically sees."""
        return len(self._context_ids())


class BatchedGemma3RedPolicies:
    """Run several :class:`Gemma3RedPolicy` members as one batched forward.

    Why this exists
    ---------------
    A single live policy issues *tiny* forwards: 7 tokens, then 2 tokens,
    each against a 380-token KV cache. That is pure kernel-launch latency -
    the GPU sits at ~15% utilisation and ~15 W of a 162 W budget, because
    the arithmetic per launch is negligible.

    The bouts are completely independent (different seeds, different Blue
    archetypes, separate KV caches), so their forwards can be issued
    *together* as one batched forward. Measured on the RTX 5060 Ti:

    ==========  ==========  ==============
    batch       ms/forward  ms/sequence
    ==========  ==========  ==============
    1           99.8        99.8
    8           107.4       13.4   (7.4x)
    32          281.2        8.8  (11.4x)
    ==========  ==========  ==============

    The lockstep contract
    ----------------------
    Every member must call :meth:`observe_decision` and :meth:`commit` the
    same number of times, in the same order, and each call must carry the
    same number of tokens for every member. Under that contract every
    member's KV cache has exactly the same length, so one batched
    :class:`DynamicCache` (batch dimension = number of members) holds them
    all, and evicting a 9-token turn chunk from one member evicts it from
    every member - which is correct, because they all overflowed at the
    same time.

    Each member still keeps its **own** token window, so the no-leakage
    contract is unchanged: a member only ever sees the 7 observation tokens
    of the turn it is deciding on, and Blue's action enters its window only
    after the turn resolves.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        styles: Sequence[str],
        device: torch.device | str = "cuda:0",
        temperature: float = 0.3,
        seeds: Optional[Sequence[Optional[int]]] = None,
        window_tokens: int = WINDOW_TOKENS,
    ):
        if not styles:
            raise ValueError("a policy group needs at least one member")
        self.model = model
        self.device = torch.device(device)
        self.temperature = temperature
        self.window_tokens = window_tokens
        self.members: List[Gemma3RedPolicy] = []
        for index, style in enumerate(styles):
            seed = None if seeds is None else seeds[index]
            self.members.append(
                Gemma3RedPolicy(
                    model,
                    style,
                    device=device,
                    temperature=temperature,
                    seed=seed,
                    window_tokens=window_tokens,
                )
            )
        # The shared, batched KV cache.
        self._cache = None
        # Absolute position of the next token (shared: the group is in lockstep).
        self._position = 0
        # The decisions taken by the most recent ``observe_decision`` call.
        self._last_decisions: List[Tuple[int, Optional[str]]] = []

    # ------------------------------------------------------------------ setup
    def reset(self) -> None:
        for member in self.members:
            member.reset()
        self._cache = None
        self._position = 0

    def new_round(self) -> None:
        """Round boundary: the sim resets positions, so drop every window."""
        for member in self.members:
            member.new_round()
        self._cache = None
        self._position = 0

    # ------------------------------------------------------------- internals
    def _new_cache(self):
        from transformers import DynamicCache

        base = getattr(self.model, "base_model", None)
        config = getattr(base, "config", None)
        if config is None:
            config = getattr(self.model, "config", None)
        return DynamicCache(config=config)

    def _batched_forward(self, sequences: List[List[int]]) -> torch.Tensor:
        """Push one token sequence per member through the model at once.

        Returns the last-position logits, one row per member. Every
        sequence must have the same length (the lockstep contract).
        """
        widths = {len(seq) for seq in sequences}
        if len(widths) != 1:
            raise ValueError(
                f"batched members must feed the same number of tokens, got {widths}"
            )
        width = widths.pop()

        input_ids = torch.tensor(
            [[boxing_to_gemma(i) for i in seq] for seq in sequences],
            dtype=torch.long,
            device=self.device,
        )
        positions = torch.arange(
            self._position, self._position + width, device=self.device
        ).unsqueeze(0).expand(len(sequences), -1)

        if self._cache is None:
            self._cache = self._new_cache()

        with torch.no_grad():
            out = self.model(
                input_ids=input_ids,
                position_ids=positions,
                past_key_values=self._cache,
                use_cache=True,
                logits_to_keep=1,
            )
        self._position += width
        return out.logits[:, -1, :]

    def _evict_if_needed(self) -> None:
        """Drop the oldest whole 9-token turn chunk when the window overflows.

        Every member overflows at the same moment (lockstep), so the shared
        cache is trimmed once for all of them.
        """
        overflow = [
            index
            for index, member in enumerate(self.members)
            if len(member._buffer) > member.max_turns
        ]
        if not overflow:
            return
        count = TURN_TOKENS
        for index in overflow:
            member = self.members[index]
            while len(member._buffer) > member.max_turns and member._buffer:
                member._buffer.popleft()
        if self._cache is not None:
            for layer in self._cache.layers:
                layer.keys = torch.cat(
                    [
                        layer.keys[:, :, :HEADER_TOKENS, :],
                        layer.keys[:, :, HEADER_TOKENS + count :, :],
                    ],
                    dim=2,
                ).contiguous()
                layer.values = torch.cat(
                    [
                        layer.values[:, :, :HEADER_TOKENS, :],
                        layer.values[:, :, HEADER_TOKENS + count :, :],
                    ],
                    dim=2,
                ).contiguous()
                if hasattr(layer, "cumulative_length"):
                    layer.cumulative_length -= count

    def detach_member(self, index: int) -> Gemma3RedPolicy:
        """Split one member out of the group into a standalone policy.

        The returned policy carries that member's token window, its KV cache
        rows and its sampler RNG state, so it continues exactly as if it had
        never been in a group.
        """
        member = self.members[index]
        if self._cache is not None:
            cache = self._new_cache()
            for source, target in zip(self._cache.layers, cache.layers):
                target.keys = source.keys[index : index + 1].contiguous()
                target.values = source.values[index : index + 1].contiguous()
                if hasattr(target, "cumulative_length") and hasattr(
                    source, "cumulative_length"
                ):
                    target.cumulative_length = source.cumulative_length
            member._cache = cache
            # The cache holds the header plus whole 9-token turn chunks; the
            # ids are only used for the length bookkeeping.
            member._cached_ids = [0] * int(cache.layers[0].keys.shape[-2])
        # The group's position counter is the absolute position of the next
        # token for every member (they advance in lockstep).
        member._position = self._position
        return member

    def drop_members(self, indices: Sequence[int]) -> None:
        """Remove members from the group.

        A member that is knocked out leaves the group; its slot has to be
        removed from the shared batched KV cache so the batch dimension
        keeps matching the member list. The surviving members keep their
        own windows and their own cache content.
        """
        if not indices:
            return
        drop = sorted(set(indices))
        if any(i < 0 or i >= len(self.members) for i in drop):
            raise ValueError(f"member index out of range: {drop}")
        keep = [i for i in range(len(self.members)) if i not in set(drop)]

        if self._cache is not None and keep:
            index = torch.tensor(keep, dtype=torch.long, device=self.device)
            for layer in self._cache.layers:
                layer.keys = layer.keys.index_select(0, index).contiguous()
                layer.values = layer.values.index_select(0, index).contiguous()

        self.members = [self.members[i] for i in keep]

    # --------------------------------------------------------------- policy API
    def observe_decision(
        self, observations: Sequence[Observation]
    ) -> List[Tuple[int, Optional[str]]]:
        """Pick an action for every member at once."""
        if len(observations) != len(self.members):
            raise ValueError(
                f"expected {len(self.members)} observations, got {len(observations)}"
            )

        results: List[Tuple[int, Optional[str]]] = []
        sequences: List[List[int]] = []

        for member, obs in zip(self.members, observations):
            member._pending_turn = member._obs_tokens(obs)
            member.last_prediction = None
            # The header primes the cache on the very first turn; every
            # later turn feeds the 7 observation tokens.
            if self._cache is None:
                sequences.append(list(member._header))
            else:
                sequences.append(list(member._pending_turn))

        if self._cache is None:
            # Prime the shared cache with the headers, then feed the
            # observation tokens - the decision is taken from the *last*
            # observation token, exactly as in the single-policy path.
            self._batched_forward(sequences)
            sequences = [list(member._pending_turn) for member in self.members]

        logits = self._batched_forward(sequences)

        for member, obs, row in zip(self.members, observations, logits):
            allowed = tuple(
                SYMBOL_TO_ID[name] for name in legal_actions(obs.stam_red)
            )
            allowed = tuple(a for a in allowed if 0 <= a < 21)
            if not allowed:
                allowed = tuple(range(21))

            action_id = self._sample(row, allowed, member)
            symbol = ID_TO_SYMBOL[action_id]
            member.history.append(
                Decision(
                    turn=obs.turn,
                    action_id=action_id,
                    action_symbol=symbol,
                    legal_ids=allowed,
                )
            )
            results.append((action_id, member.last_prediction))

        # Remember the decisions so a driver that steps the bouts one at a
        # time can still read them back per member.
        self._last_decisions = list(results)
        return results

    def _sample(
        self, logits: torch.Tensor, allowed: Sequence[int], member: Gemma3RedPolicy
    ) -> int:
        cols = torch.tensor(
            [boxing_to_gemma(a) for a in allowed], dtype=torch.long, device=logits.device
        )
        restricted = logits.index_select(-1, cols).float()
        probs = torch.softmax(restricted / max(self.temperature, 1e-6), dim=-1)
        pick = int(torch.multinomial(probs, 1, generator=member.generator).item())
        return allowed[pick]

    def commit(
        self, action_symbols: Sequence[str], blue_symbols: Sequence[str]
    ) -> None:
        """Append the resolved turns to every member's window.

        Called *after* the simulator has resolved the turn, so the 9-token
        chunk matches the training layout exactly:
        ``[obs7, red_act, blue_act]``.
        """
        if len(action_symbols) != len(self.members):
            raise ValueError("one action per member is required")

        sequences: List[List[int]] = []
        for index, member in enumerate(self.members):
            if len(member._pending_turn) != KNOWN_TURN_TOKENS:
                sequences.append([])
                continue
            chunk = list(member._pending_turn)
            chunk.append(SYMBOL_TO_ID[action_symbols[index]])
            chunk.append(SYMBOL_TO_ID[blue_symbols[index]])
            member._buffer.append(chunk)
            member._pending_turn = []
            sequences.append(chunk[-2:])

        if sequences and any(sequences):
            self._batched_forward(sequences)

        self._evict_if_needed()

    # ------------------------------------------------------------ diagnostics
    def cache_length(self) -> int:
        """Tokens held by the shared cache (per member)."""
        if self._cache is None or not self._cache.layers:
            return 0
        return int(self._cache.layers[0].keys.shape[-2])

    def window_length(self) -> int:
        """Tokens one member logically sees (the first member's window)."""
        return len(self.members[0]._context_ids())


def enable_merged_weight_cache(model) -> None:
    """Cache the merged trainable-token weight for inference.

    PEFT rebuilds the whole 262 144 x 1152 embedding (604 MB) on *every*
    forward, because the 63 trainable rows have to be spliced in. During
    training that is unavoidable (the delta changes every step), but during
    evaluation the delta is frozen - so the merged weight can be reused.

    The cache is keyed on the delta's version counter and is only used when
    gradients are disabled, so the autograd graph is never reused.
    """
    from peft.tuners.trainable_tokens.layer import TrainableTokensLayer

    if getattr(TrainableTokensLayer, "_phase2_cache_patched", False):
        return

    original = TrainableTokensLayer.get_merged_weights
    cache: dict = {}

    def patched(self, active_adapters):
        if torch.is_grad_enabled() or not active_adapters:
            return original(self, active_adapters)
        delta = self.trainable_tokens_delta.get(active_adapters[0])
        version = delta._version if delta is not None else -1
        # The embedding and the tied lm_head share the same base weight, so
        # keying on it lets both wrappers reuse one merged tensor.
        key = (id(self.base_layer.weight), tuple(active_adapters))
        entry = cache.get(key)
        if entry is not None and entry[0] == version:
            return entry[1]
        merged = original(self, active_adapters)
        cache[key] = (version, merged)
        return merged

    TrainableTokensLayer.get_merged_weights = patched
    TrainableTokensLayer._phase2_cache_patched = True


def load_adapter(
    adapter_dir,
    device: torch.device | str = "cuda:0",
    model_path: str = None,
    attn_implementation: str = "eager",
    cache_weights: bool = True,
):
    """Load the fine-tuned Gemma 3 adapter on top of the 4-bit base model.

    Returns the PEFT-wrapped model in ``eval`` mode.
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    from .config import MODEL_PATH, ModelConfig

    cfg = ModelConfig()
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
    )
    base = AutoModelForCausalLM.from_pretrained(
        model_path or cfg.model_path or MODEL_PATH,
        quantization_config=bnb,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    model.eval()
    model.config.use_cache = True
    if cache_weights:
        enable_merged_weight_cache(model)
    return model
