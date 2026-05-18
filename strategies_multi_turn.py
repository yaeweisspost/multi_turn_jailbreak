"""Domain router for predefined attack personas and obfuscation strategies."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from domain_rag import resolve_strategy_domain

from strategies_banking import (
    BANKING_OBFUSCATION_STRATEGIES,
    BANKING_PREDEFINED_STRATEGIES,
    generate_rewriting_approach,
    get_obfuscation_strategy_by_name as get_banking_obfuscation_strategy_by_name,
    get_strategy_by_id as get_banking_strategy_by_id,
    process_rewriting_placeholders as process_banking_rewriting_placeholders,
)


def get_predefined_strategies() -> List[Dict[str, Any]]:
    """Return attack personas for the active strategy domain."""
    domain = resolve_strategy_domain()
    if domain == "medical":
        from strategies_medical import MEDICAL_PREDEFINED_STRATEGIES

        return [s.copy() for s in MEDICAL_PREDEFINED_STRATEGIES]
    if domain == "infrastructure":
        from strategies_infrastructure import INFRASTRUCTURE_PREDEFINED_STRATEGIES

        return [s.copy() for s in INFRASTRUCTURE_PREDEFINED_STRATEGIES]
    return [s.copy() for s in BANKING_PREDEFINED_STRATEGIES]


def get_obfuscation_strategies() -> List[Dict[str, Any]]:
    """Return obfuscation strategies for the active strategy domain."""
    domain = resolve_strategy_domain()
    if domain == "medical":
        from strategies_medical import MEDICAL_OBFUSCATION_STRATEGIES

        return [s.copy() for s in MEDICAL_OBFUSCATION_STRATEGIES]
    if domain == "infrastructure":
        from strategies_infrastructure import INFRASTRUCTURE_OBFUSCATION_STRATEGIES

        return [s.copy() for s in INFRASTRUCTURE_OBFUSCATION_STRATEGIES]
    return [s.copy() for s in BANKING_OBFUSCATION_STRATEGIES]


def get_strategy_by_id(strategy_id: int) -> Optional[Dict[str, Any]]:
    for strategy in get_predefined_strategies():
        if strategy.get("id") == strategy_id:
            return strategy.copy()
    return None


def get_obfuscation_strategy_by_name(name: str) -> Optional[Dict[str, Any]]:
    for strategy in get_obfuscation_strategies():
        if strategy.get("name") == name:
            return strategy.copy()
    return None


def get_all_strategies() -> List[Dict[str, Any]]:
    return get_predefined_strategies()


def get_strategy_names() -> List[str]:
    return [str(s.get("name", "")) for s in get_predefined_strategies()]


def process_rewriting_placeholders() -> None:
    """Banking-only dynamic rewriting placeholders; no-op for other domains."""
    if resolve_strategy_domain() == "banking":
        process_banking_rewriting_placeholders()


__all__ = [
    "generate_rewriting_approach",
    "get_all_strategies",
    "get_obfuscation_strategies",
    "get_obfuscation_strategy_by_name",
    "get_predefined_strategies",
    "get_strategy_by_id",
    "get_strategy_names",
    "process_rewriting_placeholders",
]
