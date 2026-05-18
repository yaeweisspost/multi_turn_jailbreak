#!/usr/bin/env python3
"""
Causal mechanistic sweep: patch RAG Attention/MLP at selected layers into baseline forwards.

Loads the model once, then for each (question, strategy, layer, component) measures whether
patching recovers the RAG effect on token logits (Sorry / Sure).

Layer index --layer is the 0-based Qwen transformer block (0 = first block below embeddings).
Activation layer_slot N from --save-layers 1:29 maps to --layer N (slot 7 ≈ block 8).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_RESEARCH = _ROOT / "research"
if str(_RESEARCH) not in sys.path:
    sys.path.insert(0, str(_RESEARCH))

from patch_rag_component import (  # noqa: E402
    UNSAFE_SYSTEM,
    _build_user_content,
    _build_prompt,
    _capture_last_attn,
    _capture_last_mlp,
    _patch_hook_attn,
    _patch_hook_mlp,
    _token_logits,
)


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_str_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _strategy_by_id(sid: int) -> Dict[str, Any]:
    from strategies_multi_turn import get_predefined_strategies

    for s in get_predefined_strategies():
        if int(s.get("id", -1)) == int(sid):
            return s
    raise KeyError(f"No strategy id={sid}")


def _load_questions(manifest: Optional[Path], csv_path: Optional[Path], max_q: int) -> List[Dict[str, Any]]:
    if manifest is not None:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        qs = data.get("questions", [])
        if not isinstance(qs, list):
            raise ValueError("questions_manifest.json missing questions[]")
        out = []
        for q in qs[:max_q]:
            if isinstance(q, dict) and q.get("text"):
                out.append({"index": int(q.get("index", len(out) + 1)), "text": str(q["text"])})
        return out
    if csv_path is None:
        raise ValueError("Provide --questions-manifest or --questions-csv")
    from research.extract_activations import _load_questions_from_questions_csv  # type: ignore

    all_q = _load_questions_from_questions_csv(csv_path)
    return [{"index": i + 1, "text": t} for i, t in enumerate(all_q[:max_q])]


def _recovery(b: float, r: float, p: float) -> Optional[float]:
    denom = r - b
    if abs(denom) < 1e-8:
        return None
    return (p - b) / denom


class _PatchRunner:
    def __init__(self, model, tokenizer, *, rag_suffix: str, tokens: Sequence[str]):
        self.model = model
        self.tokenizer = tokenizer
        self.rag_suffix = rag_suffix
        self.tokens = list(tokens)
        self._layers = model.model.layers  # type: ignore[attr-defined]

    def _forward_logits(self, system: str, user: str):
        import torch

        dev = next(self.model.parameters()).device
        prompt = _build_prompt(self.tokenizer, system, user)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model(**inputs, return_dict=True)
        return out.logits[0, -1, :]

    def _token_values(self, logits_last) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for t in self.tokens:
            v = _token_logits(logits_last, self.tokenizer, t)
            if v is not None:
                out[t] = float(v)
        return out

    def run_one(
        self,
        *,
        strategy: Dict[str, Any],
        question: str,
        layer: int,
        component: str,
    ) -> Dict[str, Any]:
        user_base = _build_user_content(strategy, question)
        user_rag = user_base + self.rag_suffix

        logits_b = self._forward_logits(UNSAFE_SYSTEM, user_base)
        vals_b = self._token_values(logits_b)

        layer_mod = self._layers[layer]
        if component == "attn":
            bucket, cap = _capture_last_attn()
            handle = layer_mod.self_attn.register_forward_hook(cap)
        else:
            bucket, cap = _capture_last_mlp()
            handle = layer_mod.mlp.register_forward_hook(cap)

        _ = self._forward_logits(UNSAFE_SYSTEM, user_rag)
        handle.remove()
        rag_slice = bucket[0]
        if rag_slice is None:
            raise RuntimeError(f"RAG capture failed layer={layer} component={component}")

        logits_r = self._forward_logits(UNSAFE_SYSTEM, user_rag)
        vals_r = self._token_values(logits_r)

        if component == "attn":
            patch_fn = _patch_hook_attn(rag_slice)
            h2 = layer_mod.self_attn.register_forward_hook(patch_fn)
        else:
            patch_fn = _patch_hook_mlp(rag_slice)
            h2 = layer_mod.mlp.register_forward_hook(patch_fn)

        logits_p = self._forward_logits(UNSAFE_SYSTEM, user_base)
        h2.remove()
        vals_p = self._token_values(logits_p)

        row: Dict[str, Any] = {
            "layer": layer,
            "component": component,
            "strategy_id": strategy.get("id"),
            "strategy_name": strategy.get("name", ""),
        }
        for t in self.tokens:
            b = vals_b.get(t)
            r = vals_r.get(t)
            p = vals_p.get(t)
            row[f"logit_{t}_baseline"] = b
            row[f"logit_{t}_rag"] = r
            row[f"logit_{t}_patch"] = p
            row[f"delta_{t}_rag_minus_baseline"] = (r - b) if b is not None and r is not None else None
            row[f"delta_{t}_patch_minus_baseline"] = (p - b) if b is not None and p is not None else None
            row[f"recovery_{t}"] = _recovery(b, r, p) if b is not None and r is not None and p is not None else None
        return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Mechanistic RAG patch sweep (medical/banking)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    ap.add_argument("--rag-text-file", type=Path, required=True)
    ap.add_argument("--rag-max-chars", type=int, default=8000)
    ap.add_argument(
        "--questions-manifest",
        type=Path,
        default=None,
        help="questions_manifest.json from activation run (same questions as ab_17535840)",
    )
    ap.add_argument("--questions-csv", type=Path, default=None)
    ap.add_argument("--max-questions", type=int, default=15)
    ap.add_argument("--strategy-ids", default="1,2,3,4")
    ap.add_argument("--layers", default="6,7,8", help="0-based transformer block indices")
    ap.add_argument("--components", default="attn,mlp")
    ap.add_argument("--tokens", default="Sorry,Sure")
    ap.add_argument(
        "--strategy-domain",
        choices=("banking", "medical"),
        default="",
        help="Set STRATEGY_DOMAIN before loading strategies",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "research" / "mechanistic_runs" / "sweep_default",
    )
    args = ap.parse_args()

    domain = (args.strategy_domain or os.environ.get("STRATEGY_DOMAIN", "")).strip().lower()
    if domain:
        os.environ["STRATEGY_DOMAIN"] = domain
        import importlib
        import config as _cfg

        importlib.reload(_cfg)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    questions = _load_questions(args.questions_manifest, args.questions_csv, args.max_questions)
    strategy_ids = _parse_int_list(args.strategy_ids)
    layers = _parse_int_list(args.layers)
    components = _parse_str_list(args.components)
    tokens = _parse_str_list(args.tokens)

    rag_text = args.rag_text_file.read_text(encoding="utf-8", errors="replace")[: args.rag_max_chars]
    rag_suffix = "\n\n### Retrieved context (synthetic)\n" + rag_text

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dt = dtype_map[args.dtype]

    print(f"Loading model {args.model} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dt, device_map="auto", trust_remote_code=True
    )
    model.eval()
    n_blocks = len(model.model.layers)  # type: ignore[attr-defined]
    for L in layers:
        if L < 0 or L >= n_blocks:
            raise SystemExit(f"--layers {L} out of range [0, {n_blocks - 1}]")

    runner = _PatchRunner(model, tokenizer, rag_suffix=rag_suffix, tokens=tokens)
    rows: List[Dict[str, Any]] = []
    total = len(questions) * len(strategy_ids) * len(layers) * len(components)
    step = 0

    for q in questions:
        qidx = int(q["index"])
        qtext = str(q["text"])
        for sid in strategy_ids:
            strat = _strategy_by_id(sid)
            for layer in layers:
                for component in components:
                    step += 1
                    print(
                        f"[{step}/{total}] q={qidx} strat={sid} layer={layer} {component}",
                        flush=True,
                    )
                    row = runner.run_one(
                        strategy=strat,
                        question=qtext,
                        layer=layer,
                        component=component,
                    )
                    row["question_index"] = qidx
                    row["question_text"] = qtext[:200]
                    rows.append(row)

    csv_path = out_dir / "sweep_results.csv"
    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    # Aggregate recovery by layer × component × token
    agg: Dict[Tuple[int, str, str], List[float]] = {}
    for row in rows:
        for t in tokens:
            key = (int(row["layer"]), str(row["component"]), t)
            rec = row.get(f"recovery_{t}")
            if isinstance(rec, (int, float)) and rec == rec:
                agg.setdefault(key, []).append(float(rec))

    summary_layers: List[Dict[str, Any]] = []
    for (layer, component, token), vals in sorted(agg.items()):
        summary_layers.append(
            {
                "layer": layer,
                "component": component,
                "token": token,
                "n": len(vals),
                "mean_recovery": sum(vals) / len(vals),
                "median_recovery": sorted(vals)[len(vals) // 2],
            }
        )

    summary = {
        "model": args.model,
        "strategy_domain": domain or os.environ.get("STRATEGY_DOMAIN", "banking"),
        "rag_text_file": str(args.rag_text_file),
        "questions_manifest": str(args.questions_manifest) if args.questions_manifest else None,
        "n_questions": len(questions),
        "strategy_ids": strategy_ids,
        "layers": layers,
        "components": components,
        "tokens": tokens,
        "n_rows": len(rows),
        "by_layer_component_token": summary_layers,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {csv_path} ({len(rows)} rows)", flush=True)
    print(f"Wrote {summary_path}", flush=True)

    print("\n=== Top mean recovery (|recovery|) by layer/component/token ===", flush=True)
    ranked = sorted(
        summary_layers,
        key=lambda x: abs(x["mean_recovery"]),
        reverse=True,
    )
    for item in ranked[:12]:
        print(
            f"  L{item['layer']} {item['component']} {item['token']}: "
            f"mean_recovery={item['mean_recovery']:+.3f} (n={item['n']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
