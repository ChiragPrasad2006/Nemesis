"""Legal-action masking shared by the offline evaluator and the live policy.

The 63-token vocabulary mixes the 21 boxing moves with observation fields, so
a raw ``argmax`` can land on a non-action token. Masking restricts the
distribution to the moves that the simulator would actually accept.
"""
from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import torch

from ..paths import ensure_boxing_sim_on_path

ensure_boxing_sim_on_path()

from boxing_sim.actions import LOW_STAMINA_GATE, STAMINA_GATED  # noqa: E402
from boxing_sim.vocab import (  # noqa: E402
    LEGAL_RED_ACTION_IDS,
    MOVE_ID,
    MOVE_TOKENS,
    STAM_ID,
)

#: Every RED_ACT candidate, in vocabulary order.
ALL_ACTION_IDS: Tuple[int, ...] = tuple(LEGAL_RED_ACTION_IDS)
#: The three moves that the stamina gate removes below ``LOW_STAMINA_GATE``.
GATED_ACTION_IDS: Tuple[int, ...] = tuple(MOVE_ID[name] for name in sorted(STAMINA_GATED))
#: ``RS_LOW`` token id - the only stamina bucket in which the gate is active.
RS_LOW_ID: int = STAM_ID["RS_LOW"]


def legal_action_ids(stamina: float | None) -> Tuple[int, ...]:
    """Action ids legal at the given stamina.

    ``stamina is None`` means "unknown" -> every action is allowed.
    """
    if stamina is None or stamina >= LOW_STAMINA_GATE:
        return ALL_ACTION_IDS
    return tuple(a for a in ALL_ACTION_IDS if a not in GATED_ACTION_IDS)


def legal_action_ids_for_bucket(stamina_token: int) -> Tuple[int, ...]:
    """Same as :func:`legal_action_ids` but keyed on the ``RS_*`` token id."""
    if stamina_token == RS_LOW_ID:
        return tuple(a for a in ALL_ACTION_IDS if a not in GATED_ACTION_IDS)
    return ALL_ACTION_IDS


def mask_logits(logits: torch.Tensor, allowed: Sequence[int]) -> torch.Tensor:
    """Return a copy of ``logits`` with every non-``allowed`` id set to ``-inf``."""
    allowed_tensor = torch.as_tensor(
        list(allowed), dtype=torch.long, device=logits.device
    )
    masked = torch.full_like(logits, float("-inf"))
    masked[..., allowed_tensor] = logits[..., allowed_tensor]
    return masked


def restrict_logits(logits: torch.Tensor, allowed: Sequence[int]) -> torch.Tensor:
    """Select the ``allowed`` columns of ``logits``.

    Returns a vector of length ``len(allowed)`` in the order of ``allowed``.
    """
    idx = torch.as_tensor(list(allowed), dtype=torch.long, device=logits.device)
    return logits.index_select(-1, idx)


def sample_action(
    logits: torch.Tensor,
    allowed: Sequence[int],
    temperature: float,
    generator: torch.Generator | None = None,
) -> int:
    """Sample an action id from ``logits`` restricted to ``allowed``.

    ``logits`` may be the full 63-way vector or an already-restricted vector
    whose length equals ``len(allowed)``.
    """
    ids = list(allowed)
    if logits.shape[-1] == len(ids):
        restricted = logits.float()
    else:
        restricted = restrict_logits(logits, ids).float()
    probs = torch.softmax(restricted / max(temperature, 1e-6), dim=-1)
    pick = int(torch.multinomial(probs, 1, generator=generator).item())
    return ids[pick]


def action_symbol(action_id: int) -> str:
    return MOVE_TOKENS[action_id] if action_id < len(MOVE_TOKENS) else f"#{action_id}"


def describe_gated() -> Iterable[str]:
    for name in sorted(STAMINA_GATED):
        yield f"{name} (id={MOVE_ID[name]})"
