"""Deterministic-physics, stochastic-policy 2D boxing simulator and dataset generator."""
from .sim import Bout, BoutResult, run_bout
from .vocab import SYMBOLS, SYMBOL_TO_ID, WINDOW_TOKENS, build_vocab_map

__all__ = ["Bout", "BoutResult", "run_bout", "SYMBOLS", "SYMBOL_TO_ID", "WINDOW_TOKENS", "build_vocab_map"]
__version__ = "1.0.0"
