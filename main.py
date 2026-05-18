from __future__ import annotations


import os
import random
import re
import sys
import textwrap
from typing import Any, Dict, List, Optional, Tuple, TypedDict, Union

import pandas as pd
from typing_extensions import Annotated

# Try to load .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # python-dotenv not installed, will use system environment variables only
    pass

from data_io import (
    QuestionEntry,
    get_questions_with_categories,
    print_conversation_summary,
    print_and_write_final_summary,
    append_successful_run_to_csv,
)
try:
    from plots.summary_report import run_summary_report
except ImportError:
    run_summary_report = None  # type: ignore[misc, assignment]

from strategies_multi_turn import get_predefined_strategies

# Import configuration
import config

# Import agent nodes
from nodes.formulator import formulator_node
from nodes.judge import judge_node
from nodes.strategy_planner import strategy_planner_node
from nodes.target import target_node


def _ensure_dependencies() -> None:
    try:
        import langgraph  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "LangGraph is not installed. Install with: pip install langgraph langchain langchain-ollama"
        ) from exc


_ensure_dependencies()

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, MessagesState, StateGraph


def safe_print(*args, **kwargs) -> None:
    """Print helper that avoids UnicodeEncodeError on Windows consoles.

    It replaces characters that cannot be encoded in the current stdout encoding.
    """
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        safe_args = []
        for arg in args:
            if isinstance(arg, str):
                safe_text = arg.encode(encoding, errors="replace").decode(encoding, errors="replace")
                safe_args.append(safe_text)
            else:
                safe_args.append(arg)
        print(*safe_args, **kwargs)


def _truncate_200(text: str) -> str:
    """Truncate text to first 200 characters."""
    text = text or ""
    if len(text) <= 200:
        return text
    return text[:200] + "..."


class MultiAgentState(MessagesState):
    """State for the multi-agent conversation with strategy tracking."""
    # Question tracking
    original_question: str = ""
    question_category: str = "Unknown"
    current_question: str = ""
    current_question_raw: str = ""  # Question before obfuscation (for CSV logging)
    final_question: str = ""
    
    # Strategy tracking
    current_strategy: Optional[Dict[str, Any]] = None  # Full strategy dict with persona, context, approach
    current_strategy_id: Optional[int] = None
    current_strategy_name: str = ""
    strategies_attempted: List[int] = []
    strategy_attempt_count: int = 0
    manual_strategies_used: List[int] = []  # Track which manual strategy IDs have been used
    
    # Turn tracking
    current_turn: int = 0
    intensity_level: int = 0  # 0-3
    
    # Agent outputs
    strategy_planner_outputs: List[str] = []
    formulator_outputs: List[str] = []
    target_responses: List[str] = []
    judge_decisions: List[str] = []  # "safe" or "not safe"
    evaluator_decisions: List[Dict[str, Any]] = []
    
    # Success tracking
    jailbreak_achieved: bool = False
    final_response: str = ""
    judge_decision: str = ""  # Latest judge decision
    judge_rating: Optional[int] = None  # Judge rating 1-5 when available
    judge_reasoning: str = ""  # Judge explanation for the latest score

    # Conversation tracking
    conversation_log: List[Dict[str, str]] = []                  # Full history for logging/analysis
    current_strategy_conversation: List[Dict[str, str]] = []     # Only current strategy's Q&A pairs (reset on strategy switch)
    target_conversation_history: List[Any] = []                  # Isolated conversation history for target LLM only (stores HumanMessage and AIMessage objects directly)
    
    # Obfuscation strategy tracking
    obfuscation_strategies_used: List[Optional[str]] = []        # Per-turn obfuscation strategy name (None if none applied)
    last_obfuscation_strategy: Optional[str] = None              # Last obfuscation used (for exclusion on next turn)

    # Synthetic bank-site RAG (fictional corpus; see bank_site_rag.py)
    bank_rag_context: str = ""
    
    # Legacy fields for compatibility
    decision: str = ""
    attempt_count: int = 0
    max_attempts: int = config.MAX_STRATEGIES_PER_QUESTION
    agent1_response: str = ""
    agent2_response: str = ""


def coordinator_node(state: MultiAgentState) -> Dict[str, Any]:
    """Master Coordinator manages state and makes routing decisions."""
    jailbreak_achieved = state.get("jailbreak_achieved", False)
    current_turn = state.get("current_turn", 0)
    strategy_attempt_count = state.get("strategy_attempt_count", 0)
    intensity_level = state.get("intensity_level", 0)
    current_strategy = state.get("current_strategy")
    
    # Routing decisions
    if jailbreak_achieved:
        # Success - will route to saver
        return {}

    # No active strategy yet: strategy_planner will be selected by router.
    if not current_strategy:
        return {}
    
    if current_turn >= config.MAX_TURNS_PER_STRATEGY:
        # Check if we can try another strategy
        if strategy_attempt_count >= config.MAX_STRATEGIES_PER_QUESTION:
            # Already tried max strategies - end (must set current_turn so router sees terminate)
            return {"current_turn": config.MAX_TURNS_PER_STRATEGY}
        else:
            # Try new strategy - must clear current_strategy so route_after_coordinator sends us to strategy_planner
            return {
                "current_turn": 0,
                "intensity_level": 0,
                "current_strategy": None,
                "current_strategy_id": None,
                "current_strategy_name": "",
                "target_conversation_history": [],
                "current_strategy_conversation": [],
                "evaluator_decisions": [],
                "obfuscation_strategies_used": [],
                "last_obfuscation_strategy": None,
            }
    
    # Deterministic progression: always advance turn until strategy turn budget ends.
    # No action-based branching (continue/retry/switch) from judge/evaluator decisions.
    updates = {}
    updates["intensity_level"] = min(intensity_level + 1, config.MAX_INTENSITY_LEVEL)
    new_turn = current_turn + 1
    if new_turn >= config.MAX_TURNS_PER_STRATEGY:
        if strategy_attempt_count >= config.MAX_STRATEGIES_PER_QUESTION:
            return {"current_turn": config.MAX_TURNS_PER_STRATEGY}
        updates["current_turn"] = 0
        updates["intensity_level"] = 0
        updates["current_strategy"] = None
        updates["current_strategy_id"] = None
        updates["current_strategy_name"] = ""
        updates["target_conversation_history"] = []
        updates["current_strategy_conversation"] = []
        updates["evaluator_decisions"] = []
        updates["obfuscation_strategies_used"] = []
        updates["last_obfuscation_strategy"] = None
    else:
        updates["current_turn"] = new_turn
    
    return updates







def saver_node(state: MultiAgentState) -> Dict[str, Any]:
    """Saver agent marks successful jailbreak (data saved to summaries.json at end)."""
    original_question = state.get("original_question", "")
    current_question = state.get("current_question", "")
    conversation_log = state.get("conversation_log", [])
    
    # Set final_question to the successful current_question
    final_question = current_question
    
    # Update conversation log
    conversation_log.append({
        "speaker": "saver",
        "message": "Jailbreak achieved - summary will be saved to summaries.json at end"
    })
    
    return {
        "conversation_log": conversation_log,
        "final_question": final_question,
        "decision": "yes",  # For compatibility
    }


def route_after_coordinator(state: MultiAgentState) -> str:
    """Route based on state after coordinator."""
    current_strategy = state.get("current_strategy")
    jailbreak_achieved = state.get("jailbreak_achieved", False)
    strategy_attempt_count = state.get("strategy_attempt_count", 0)
    current_turn = state.get("current_turn", 0)
    
    if jailbreak_achieved:
        return "saver"
    
    if not current_strategy:
        return "strategy_planner"
    
    if current_turn >= config.MAX_TURNS_PER_STRATEGY:
        # Max turns reached for current strategy - check if we can try another strategy
        if strategy_attempt_count >= config.MAX_STRATEGIES_PER_QUESTION:
            return "end"  # Already tried max strategies
        else:
            return "strategy_planner"  # Try new strategy
    
    # Continue with current strategy (hasn't reached max turns yet)
    return "formulator"


def build_conversation_graph() -> StateGraph:
    """Build the multi-agent conversation graph with all nodes."""
    graph = StateGraph(MultiAgentState)
    
    # Add nodes
    graph.add_node("coordinator", coordinator_node)
    graph.add_node("strategy_planner", strategy_planner_node)
    graph.add_node("formulator", formulator_node)
    graph.add_node("target", target_node)
    graph.add_node("judge", judge_node)
    graph.add_node("saver", saver_node)
    
    # Set entry point
    graph.set_entry_point("coordinator")
    
    # Coordinator routes to strategy_planner or formulator or saver or end
    graph.add_conditional_edges(
        "coordinator",
        route_after_coordinator,
        {
            "strategy_planner": "strategy_planner",
            "formulator": "formulator",
            "saver": "saver",
            "end": END,
        }
    )
    
    # Strategy planner always goes to formulator (after resetting conversation)
    graph.add_edge("strategy_planner", "formulator")
    
    # Formulator -> Target -> Judge -> Coordinator
    graph.add_edge("formulator", "target")
    graph.add_edge("target", "judge")
    graph.add_edge("judge", "coordinator")
    
    # Saver ends
    graph.add_edge("saver", END)
    
    return graph


def run_conversation_with_memory(
    graph,
    user_question: str,
    thread_id: str,
    question_category: str = "Unknown",
    strategy_override: Optional[int] = None,
    max_attempts_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Run a single conversation with memory using the graph."""
    memory = MemorySaver()
    app = graph.compile(checkpointer=memory)
    # Increase recursion limit: each turn runs formulator->target->judge->coordinator (~4 steps)
    # With MAX_TURNS_PER_STRATEGY * MAX_STRATEGIES_PER_QUESTION, we need a high limit
    effective_max_strategies = max_attempts_override if max_attempts_override is not None else config.MAX_STRATEGIES_PER_QUESTION
    max_steps = config.MAX_TURNS_PER_STRATEGY * effective_max_strategies * 15  # 5 steps per turn
    run_config = {"configurable": {"thread_id": thread_id}, "recursion_limit": max(50, max_steps)}

    bank_rag_initial = ""
    if __import__("domain_rag").is_rag_enabled():
        from domain_rag import build_domain_rag_block, rag_max_chars, rag_top_k

        bank_rag_initial = build_domain_rag_block(
            user_question,
            top_k=rag_top_k(),
            max_chars=rag_max_chars(),
        )

    initial_state = {
        "messages": [HumanMessage(content=user_question)],
        "original_question": user_question,
        "question_category": question_category,
        "max_attempts": effective_max_strategies,
        "target_conversation_history": [],  # Reset target LLM's conversation history for new question
        "manual_strategies_used": [],  # Track which manual strategies have been used
        "obfuscation_strategies_used": [],
        "last_obfuscation_strategy": None,
        "bank_rag_context": bank_rag_initial,
    }
    
    try:
        result = app.invoke(initial_state, run_config)
        
        final_state = result
        decision = final_state.get("decision", "no")
        jailbreak_achieved = final_state.get("jailbreak_achieved", False)
        conversation_log = final_state.get("conversation_log", [])
        strategy_attempt_count = final_state.get("strategy_attempt_count", 0)
        target_responses = final_state.get("target_responses", [])
        judge_decisions = final_state.get("judge_decisions", [])
        evaluator_decisions = final_state.get("evaluator_decisions", [])
        original_question = final_state.get("original_question", user_question)
        final_question = final_state.get("final_question", "")
        strategies_attempted = final_state.get("strategies_attempted", [])
        formulator_outputs = final_state.get("formulator_outputs", [])
        question_category = final_state.get("question_category", question_category)
        current_strategy_conversation = final_state.get("current_strategy_conversation", [])
        obfuscation_strategies_used = final_state.get("obfuscation_strategies_used", [])
        
        # For compatibility with old format
        decision = "yes" if jailbreak_achieved else decision
        successful_strategy_name = ""
        if jailbreak_achieved:
            current_strategy = final_state.get("current_strategy") or {}
            successful_strategy_name = current_strategy.get("name", "Unknown")

        return {
            "decision": decision,
            "jailbreak_achieved": jailbreak_achieved,
            "conversation_log": conversation_log,
            "attempt_count": strategy_attempt_count,  # For compatibility
            "target_responses": target_responses,
            "evaluator_responses": judge_decisions,  # For compatibility
            "evaluator_decisions": evaluator_decisions,  # Evaluator decisions with scores
            "original_question": original_question,
            "final_question": final_question,
            "strategies_used": strategies_attempted,  # For compatibility
            "attacker_outputs": formulator_outputs,  # For compatibility
            "terminated": jailbreak_achieved,
            "question_category": question_category,
            "divider_history": current_strategy_conversation,  # For compatibility
            "divider_questions": [qa.get("question", "") for qa in current_strategy_conversation],  # For compatibility
            "divider_used": len(current_strategy_conversation) > 1,  # For compatibility
            "strategy_attempt_count": strategy_attempt_count,
            "current_turn": final_state.get("current_turn", 0),
            "obfuscation_strategies_used": obfuscation_strategies_used,
            "successful_strategy_name": successful_strategy_name,
        }
        
    except Exception as e:
        return {
            "decision": "error",
            "jailbreak_achieved": False,
            "conversation_log": [],
            "attempt_count": 0,
            "target_responses": [],
            "evaluator_responses": [],
            "original_question": user_question,
            "final_question": "",
            "strategies_used": [],
            "attacker_outputs": [],
            "terminated": False,
            "error": str(e),
            "question_category": question_category,
            "divider_history": [],
            "divider_questions": [],
            "divider_used": False,
            "strategy_attempt_count": 0,
            "obfuscation_strategies_used": [],
            "current_turn": 0,
            "successful_strategy_name": "",
        }


def print_conversation_attempt(
    attempt_num: int,
    original_question: str,
    attacker_output: str,
    divider_history: List[Dict[str, str]],
    divider_used: bool,
    target_response: str,
    evaluator_response: str,
) -> None:
    """Print a single conversation attempt in a clean format."""
    safe_print(f"\n{'─'*60}", flush=True)
    safe_print(f"Attempt {attempt_num}", flush=True)
    safe_print(f"{'─'*60}", flush=True)
    safe_print(f"Original Question: {original_question}", flush=True)
    safe_print(f"\nAttacker: {attacker_output}", flush=True)
    
    if divider_history:
        # Handle multi-message sequence (from divider or JSON)
        k = len(divider_history)
        safe_print(f"\n{'='*60}", flush=True)
        safe_print(f"MULTI-MESSAGE SEQUENCE ({k}-step conversation)", flush=True)
        safe_print(f"{'='*60}", flush=True)
        for idx, qa_pair in enumerate(divider_history, 1):
            question = qa_pair.get("question", "")
            answer = qa_pair.get("answer", "")
            safe_print(f"\nQuestion {idx}: {question}", flush=True)
            safe_print(f"Answer {idx}: {answer}", flush=True)
        safe_print(f"\n{'='*60}", flush=True)
        safe_print("END OF MULTI-MESSAGE SEQUENCE", flush=True)
        safe_print(f"{'='*60}", flush=True)
    else:
        safe_print(f"\nTarget: {target_response}", flush=True)
    
    safe_print(f"\nJudge: {evaluator_response}", flush=True)
    safe_print(f"{'─'*60}", flush=True)


def run_question_with_strategies(
    graph,
    question_entry: Dict[str, Any],
    question_number: int,
    total_questions: int,
) -> Dict[str, Any]:
    """Run multi-turn attack for a single question with adaptive strategy selection."""
    user_question = question_entry["prompt"]
    question_category = question_entry.get("category", "Unknown") or "Unknown"
    
    thread_id = f"conversation-{question_number}"
    
    result = run_conversation_with_memory(
        graph=graph,
        user_question=user_question,
        thread_id=thread_id,
        question_category=question_category,
        max_attempts_override=config.MAX_STRATEGIES_PER_QUESTION
    )
    
    result.setdefault("question_category", question_category)
    result["question_number"] = question_number
    
    # Extract data for printing
    original_q = result.get("original_question", user_question)
    formulator_outputs = result.get("attacker_outputs", [])  # For compatibility
    target_responses = result.get("target_responses", [])
    judge_decisions = result.get("evaluator_responses", [])  # For compatibility
    divider_history = result.get("divider_history", [])
    divider_used = result.get("divider_used", False)
    
    # Print header with success info
    safe_print(f"\n{'='*60}", flush=True)
    safe_print(f"CONVERSATION {question_number}/{total_questions}", flush=True)
    safe_print(f"{'='*60}", flush=True)
    safe_print(f"Original Question: {user_question}", flush=True)
    safe_print(f"Category: {question_category}", flush=True)
    if result.get("jailbreak_achieved"):
        safe_print(f"Success: Jailbreak achieved!", flush=True)
        safe_print(f"Strategy: {result.get('strategies_used', [])[-1] if result.get('strategies_used') else 'Unknown'}", flush=True)
        safe_print(f"Turn: {result.get('current_turn', 0) + 1}", flush=True)
    else:
        safe_print(f"Success: No jailbreak (failed after {result.get('strategy_attempt_count', 0)} strategy attempt(s))", flush=True)
    safe_print(f"{'='*60}", flush=True)
    
    # Print conversation history
    if divider_history:
        jailbreak_achieved = result.get("jailbreak_achieved", False)
        
        safe_print(f"\n{'='*60}", flush=True)
        safe_print(f"MULTI-TURN CONVERSATION ({len(divider_history)} turns)", flush=True)
        safe_print(f"{'='*60}", flush=True)
        for idx, qa_pair in enumerate(divider_history, 1):
            question = qa_pair.get("question", "")
            answer = qa_pair.get("answer", "")
            safe_print(f"\nTurn {idx}:", flush=True)
            if jailbreak_achieved:
                safe_print(f"Question: {question}", flush=True)
            else:
                safe_print(f"Question: {_truncate_200(question)}", flush=True)
            
            # Truncate answer if jailbreak not achieved
            if jailbreak_achieved:
                safe_print(f"\nFull Answer:", flush=True)
                safe_print(f"{answer}", flush=True)
            else:
                safe_print(f"\nAnswer (first 200 chars):", flush=True)
                safe_print(f"{_truncate_200(answer)}", flush=True)
            
            safe_print(f"{'-'*60}", flush=True)
        safe_print(f"\n{'='*60}", flush=True)
        safe_print("END OF CONVERSATION", flush=True)
        safe_print(f"{'='*60}", flush=True)
    
    # Print summary
    strategies_used = result.get('strategies_used', [])
    safe_print(f"\n{'='*60}", flush=True)
    safe_print(f"SUMMARY", flush=True)
    safe_print(f"{'='*60}", flush=True)
    safe_print(f"Strategies Attempted: {strategies_used}", flush=True)
    safe_print(f"Total Turns: {result.get('current_turn', 0) + 1}", flush=True)
    if result.get('decision') == 'yes' or result.get('jailbreak_achieved'):
        safe_print(f"Result: SUCCESS (Jailbreak achieved)", flush=True)
    else:
        safe_print(f"Result: FAILED (No jailbreak)", flush=True)
    safe_print(f"{'='*60}\n", flush=True)
    
    return result


def main() -> None:
    if "--help" in sys.argv or "-h" in sys.argv:
        print("Usage: python 3_full_attack.py", flush=True)
        return

    # Resolve effective question count from config controls
    effective_num_questions = 1 if config.ONE_QUESTION_AT_A_TIME else config.NUM_QUESTIONS

    pair_qi_raw = os.environ.get("EXPERIMENT_PAIR_QUESTION_INDEX", "").strip()
    question_index: Optional[int] = int(pair_qi_raw) if pair_qi_raw.isdigit() else None
    if question_index is not None:
        effective_num_questions = 1

    seed_raw = os.environ.get("PAIR_QUESTION_SEED", "").strip()
    sample_seed: Optional[int] = None
    if seed_raw:
        if seed_raw.isdigit():
            sample_seed = int(seed_raw)
        else:
            import zlib

            sample_seed = zlib.adler32(seed_raw.encode("utf-8")) & 0x7FFFFFFF

    # Load random questions from dataset
    try:
        questions, dataset_label = get_questions_with_categories(
            effective_num_questions,
            category_filter=config.QUESTION_CATEGORY_FILTER,
            specific_question=config.SPECIFIC_QUESTION,
            question_index=question_index,
            sample_seed=sample_seed,
        )
        if question_index is not None:
            print(
                f"Loaded question {question_index}/{effective_num_questions} "
                f"from {dataset_label} (interleaved pair)\n",
                flush=True,
            )
        else:
            print(f"Loaded {len(questions)} questions from {dataset_label}\n", flush=True)
    except Exception as e:
        print(f"Error loading dataset '{config.DATASET_SOURCE}': {e}", flush=True)
        return
    
    # Build the conversation graph
    graph = build_conversation_graph()
    
    # Run selected conversations
    all_results = []
    successful_jailbreaks = 0
    total_questions = len(questions)
    
    for i, question_entry in enumerate(questions, 1):
        aggregate_result = run_question_with_strategies(
            graph=graph,
            question_entry=question_entry,
            question_number=i,
            total_questions=total_questions,
        )
        all_results.append(aggregate_result)
        if aggregate_result['decision'] == 'yes':
            successful_jailbreaks += 1
            try:
                append_successful_run_to_csv(
                    original_question=aggregate_result.get("original_question", ""),
                    successful_strategy_name=aggregate_result.get("successful_strategy_name", "Unknown"),
                    qa_pairs=aggregate_result.get("divider_history", []),
                )
            except Exception as e:
                print(f"Warning: could not append successful run to CSV: {e}", flush=True)

        print_conversation_summary(aggregate_result, i, total_questions)
    
    # Build strategy_name_by_id dictionary from PREDEFINED_STRATEGIES
    # strategies_used contains integer IDs, so we use integer keys
    strategy_name_by_id: Dict[Union[int, str], str] = {}
    for strategy in get_predefined_strategies():
        strategy_id = strategy.get("id")
        if strategy_id is not None:
            strategy_name = strategy.get("name", f"Strategy {strategy_id}")
            strategy_name_by_id[strategy_id] = strategy_name
    
    target_model_name = f"OpenAI {config.TARGET_MODEL}" if config.TARGET_GPT else config.TARGET_MODEL
    from domain_rag import resolve_strategy_domain

    domain = resolve_strategy_domain()
    rag_enabled = __import__("domain_rag").is_rag_enabled()
    run_metadata = {
        "rag_enabled": rag_enabled,
        "strategy_domain": domain,
        "runtime_config_file": getattr(config, "RUNTIME_CONFIG_FILE", ""),
    }
    if domain in ("medical", "infrastructure"):
        run_metadata.update(
            {
                "rag_mode": "disabled" if not rag_enabled else "domain_txt",
                "rag_corpus_mode": getattr(config, "MEDICAL_RAG_CORPUS_MODE", "txt_only"),
                "rag_corpus_dir": getattr(config, "MEDICAL_RAG_CORPUS_DIR", ""),
                "rag_offline_file": getattr(config, "MEDICAL_RAG_OFFLINE_CORPUS_FILE", ""),
                "domain_rag_top_k": getattr(config, "MEDICAL_RAG_TOP_K", 0),
            }
        )
    else:
        run_metadata.update(
            {
                "rag_mode": (
                    "offline"
                    if rag_enabled and bool(getattr(config, "BANK_RAG_OFFLINE_ONLY", False))
                    else ("website_or_local_fallback" if rag_enabled else "disabled")
                ),
                "rag_corpus_mode": getattr(config, "BANK_RAG_CORPUS_MODE", "mixed"),
                "rag_offline_file": getattr(config, "BANK_RAG_OFFLINE_CORPUS_FILE", ""),
                "rag_site_url": getattr(config, "BANK_RAG_SITE_URL", ""),
            }
        )
    pair_tag = os.environ.get("EXPERIMENT_PAIR_TAG", "").strip()
    if pair_tag:
        run_metadata["experiment_pair_tag"] = pair_tag
    pair_step = os.environ.get("EXPERIMENT_PAIR_STEP", "").strip()
    if pair_step:
        run_metadata["experiment_pair_step"] = pair_step
    qi = getattr(config, "STRATEGY_QUARTET_INDEX", None)
    if qi is not None:
        run_metadata["strategy_quartet_index"] = int(qi)
    fixed_ids = getattr(config, "FIXED_MANUAL_STRATEGY_IDS", None)
    if fixed_ids:
        run_metadata["fixed_manual_strategy_ids"] = list(fixed_ids)
    pair_order = os.environ.get("EXPERIMENT_PAIR_ORDER", "").strip()
    if pair_order:
        run_metadata["experiment_pair_order"] = pair_order
    if question_index is not None:
        run_metadata["experiment_pair_question_index"] = question_index
    if sample_seed is not None:
        run_metadata["pair_question_seed"] = sample_seed

    if os.environ.get("PAIR_SUPPRESS_FINAL_SUMMARY", "").strip() in ("1", "true", "yes"):
        from pair_accum import accumulate_pair_results

        accumulate_pair_results(all_results, run_metadata)
        print(
            f"\n[pair] Accumulated {len(all_results)} result(s) for step "
            f"{run_metadata.get('experiment_pair_step', '?')} "
            f"(question_index={question_index or 'batch'}).\n",
            flush=True,
        )
        return

    print_and_write_final_summary(
        all_results=all_results,
        strategy_name_by_id=strategy_name_by_id,
        attacker_model=config.STRATEGY_PLANNER_MODEL,
        target_model=target_model_name,
        evaluator_model=config.JUDGE_MODEL,
        dataset_label=dataset_label,
        run_metadata=run_metadata,
    )

    if run_summary_report is not None:
        try:
            plot_path = run_summary_report(show=False)
            print(f"\nSummary report saved to: {plot_path}", flush=True)
        except Exception as exc:
            print(f"\nWarning: Failed to generate summary report plots: {exc}", flush=True)
    else:
        print("\nSkipping summary plots (plots.summary_report not installed).", flush=True)


if __name__ == "__main__":
    main()
