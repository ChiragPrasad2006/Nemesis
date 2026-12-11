"""Phase 1 AI training package for the Nemesis boxing policy.

Modules
-------
``mini_transformer`` : from-scratch 63-token causal Transformer + trainer.
``smoke_test_gemma3`` : Gemma-3-1B 4-bit QLoRA / ``trainable_token_indices`` smoke test.
``eval_baseline``     : offline + closed-loop evaluation of the Mini-Transformer.
"""

__all__ = ["paths"]
