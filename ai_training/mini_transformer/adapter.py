"""Closed-loop adapter: run the Mini-Transformer as a live Red policy.

Contract
--------
``boxing_sim`` calls ``RedPolicy.observe_decision(obs)`` and receives
``(action_id, predicted_blue_action)``. The adapter keeps that contract
exactly, so a live bout cannot observe Blue's *current* action - the
``Observation`` dataclass simply does not carry it.

Window management
-----------------
The simulator emits one 9-token block per turn:

    [dist, ring, angle, stamina, status, hp, clock, RED_ACT, BLUE_ACT]

Red commits at slot 7 and Blue is revealed at slot 8, so a live policy can
only ever have seen slots 0-7 of the turn it is deciding on. The adapter
therefore keeps a **strict 9-token sliding window**: it appends the current
turn's 8 known tokens (7 observations + its own committed action) and evicts
the oldest chunk once the window exceeds ``WINDOW_TOKENS``.

Because the model was trained on full 380-token windows, the adapter keeps a
fixed-size buffer of the most recent turns and re-uses the model only on the
final position of the buffer.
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

from .masking import legal_action_ids, sample_action  # noqa: E402

HEADER_CTRL = SYMBOL_TO_ID["CTRL_ROUND_START"]

#: Tokens of a turn that are known *before* Red commits (slots 0-6).
KNOWN_TURN_TOKENS = TURN_TOKENS - 2
STYLE_TOKEN_IDS = {
    "STYLE_ADAPTIVE": SYMBOL_TO_ID["STYLE_ADAPTIVE"],
    "STYLE_COUNTER": SYMBOL_TO_ID["STYLE_COUNTER"],
    "STYLE_SWARMER": SYMBOL_TO_ID["STYLE_SWARMER"],
    "STYLE_OUTBOXER": SYMBOL_TO_ID["STYLE_OUTBOXER"],
}


@dataclass
class Decision:
    """Bookkeeping for one live decision (used by the evaluator)."""

    turn: int
    action_id: int
    action_symbol: str
    legal_ids: Tuple[int, ...]


class MiniTransformerRedPolicy:
    """Live Red policy backed by the trained Mini-Transformer.

    Parameters
    ----------
    model : the trained :class:`~ai_training.mini_transformer.model.MiniTransformer`
    style  : one of the four teacher personas; it is fed to the model through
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
        self._buffer: Deque[List[int]] = deque(maxlen=self.max_turns)
        self._pending_turn: List[int] = []
        self._header: List[int] = [HEADER_CTRL, self.style_id]
        self.last_prediction: Optional[str] = None
        self.history: List[Decision] = []

    # ------------------------------------------------------------------ setup
    def reset(self) -> None:
        """Start a fresh bout (new round header, empty window)."""
        self._buffer.clear()
        self._pending_turn = []
        self._header = [HEADER_CTRL, self.style_id]
        self.last_prediction = None
        self.history.clear()

    def new_round(self) -> None:
        """Round boundary: the sim resets positions, so drop the window."""
        self._buffer.clear()
        self._pending_turn = []
        self._header = [HEADER_CTRL, self.style_id]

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

    def _forward(self, ids: Sequence[int]) -> torch.Tensor:
        tensor = torch.tensor(list(ids), dtype=torch.long, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(tensor)
        return logits[0, -1]

    # --------------------------------------------------------------- policy API
    def observe_decision(self, obs: Observation) -> Tuple[int, Optional[str]]:
        """Pick an action for ``obs`` (never sees Blue's current action)."""
        self._pending_turn = self._obs_tokens(obs)
        self.last_prediction = None

        ids = self._context_ids()
        if len(ids) > self.window_tokens:
            # Evict the oldest chunk until the context fits.
            while len(ids) > self.window_tokens and self._buffer:
                self._buffer.popleft()
                ids = self._context_ids()

        logits = self._forward(ids)

        # Legal moves for the current stamina.
        allowed = tuple(SYMBOL_TO_ID[name] for name in legal_actions(obs.stam_red))
        allowed = tuple(a for a in allowed if 0 <= a < 21)
        if not allowed:
            allowed = legal_action_ids(None)

        action_id = sample_action(logits, allowed, self.temperature, self.generator)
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
