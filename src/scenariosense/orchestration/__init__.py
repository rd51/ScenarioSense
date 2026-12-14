"""S4 LangGraph StateGraph, append-only DebateState, commutator convergence protocol.
NOT BUILT YET - Phase 5 (CLAUDE.md §5).

Every entry point here must call scenariosense.llm_registry.require_llm_cutoffs() before its first LLM call:
no model with a training cutoff after LLM_TRAINING_CUTOFF_MAX (or an unknown one) may see held-out events.
"""
