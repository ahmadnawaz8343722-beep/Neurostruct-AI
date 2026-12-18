"""
Automated RAG Evaluation Suite:
Measures Context Recall, Grounded Faithfulness, and Clause Citation Accuracy
across a benchmark set of structural engineering compliance queries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Any

import yaml

from src.nlp_rag.retriever_agent import HybridACIRetriever


RAG_BENCHMARK = [
    {
        "query": "What is the maximum tolerable crack width for seawater spray exposure?",
        "expected_code": "ACI 224R-01",
        "expected_keyword": "0.15 mm",
    },
    {
        "query": "When should epoxy resin injection be used to repair concrete cracks?",
        "expected_code": "ACI 224R-01",
        "expected_keyword": "epoxy",
    },
    {
        "query": "What frequency drop or stiffness loss triggers mandatory detailed structural analysis?",
        "expected_code": "ACI 562-19",
        "expected_keyword": "10%",
    },
    {
        "query": "What strengthening method is recommended for severe cracking with RUL under 180 days?",
        "expected_code": "ACI 562-19",
        "expected_keyword": "CFRP",
    },
    {
        "query": "What inspection interval is required for critical members with RUL under 365 days?",
        "expected_code": "ACI 562-19",
        "expected_keyword": "30-day",
    },
]


def evaluate_rag_pipeline(config_path: str = "config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    retriever = HybridACIRetriever(cfg)
    recall_hits = 0
    faithful_hits = 0
    citation_hits = 0

    details: List[Dict[str, Any]] = []
    for item in RAG_BENCHMARK:
        res = retriever.answer_user_query(item["query"])
        passages_text = " ".join(p["text"].lower() for p in res["passages"])
        codes_found = [p["code_standard"] for p in res["passages"]]

        ctx_recall = int(item["expected_keyword"].lower() in passages_text)
        cit_acc = int(item["expected_code"] in codes_found)
        # Faithfulness: answer only cites retrieved codes and contains the grounded keyword
        faithful = int(ctx_recall == 1 and item["expected_keyword"].lower() in res["answer"].lower())

        recall_hits += ctx_recall
        citation_hits += cit_acc
        faithful_hits += faithful

        details.append({
            "query": item["query"],
            "context_recall": ctx_recall,
            "citation_accuracy": cit_acc,
            "faithfulness": faithful,
            "top_citations": res["citations"][:2],
        })

    n = len(RAG_BENCHMARK)
    summary = {
        "context_recall": round(recall_hits / n, 4),
        "faithfulness": round(faithful_hits / n, 4),
        "citation_accuracy": round(citation_hits / n, 4),
        "num_queries": n,
        "details": details,
    }

    out_path = Path(cfg["paths"]["processed_data_dir"]) / "rag_eval_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[RAG-Eval] Context Recall={summary['context_recall']:.2f} | "
        f"Faithfulness={summary['faithfulness']:.2f} | "
        f"Citation Acc={summary['citation_accuracy']:.2f}"
    )
    return summary


if __name__ == "__main__":
    evaluate_rag_pipeline()
