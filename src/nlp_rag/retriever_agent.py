"""
Neuro-Symbolic RAG Retriever & ACI Building-Code Compliance Agent.

Converts structured CV + ML/DL JSON diagnostics into grounded hybrid queries
(FAISS dense + BM25 sparse) and enforces strict ACI clause citations.
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Dict, Any, List, Optional

import faiss
import numpy as np

from src.nlp_rag.ingest_codes import LocalEmbedder, ingest_aci_codes


EXPOSURE_LIMITS_MM = {
    "dry_air": ("Dry Air / Protective Membrane", 0.41),
    "humidity_moist_soil": ("Humidity / Moist Air / Soil", 0.30),
    "deicing_chemicals": ("Deicing Chemicals", 0.18),
    "seawater_spray": ("Seawater & Seawater Spray", 0.15),
    "water_retaining": ("Water-Retaining Structure", 0.10),
}


class HybridACIRetriever:
    """Hybrid FAISS + BM25 retriever with neuro-symbolic compliance synthesis."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.index_dir = Path(cfg["paths"]["faiss_index_dir"])
        if not (self.index_dir / "aci_codes.faiss").exists():
            ingest_aci_codes()

        self.index = faiss.read_index(str(self.index_dir / "aci_codes.faiss"))
        with open(self.index_dir / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        with open(self.index_dir / "chunks.json", "r", encoding="utf-8") as f:
            self.chunks: List[Dict[str, Any]] = json.load(f)

        self.embedder = LocalEmbedder(cfg["nlp_rag"]["embedding_model"])
        self.alpha = float(cfg["nlp_rag"]["hybrid_alpha"])

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        q_vec = self.embedder.encode([query])
        dense_scores, dense_ids = self.index.search(q_vec, min(len(self.chunks), top_k * 2))

        q_tokens = re.findall(r"[a-z0-9\.\-]+", query.lower())
        bm25_raw = self.bm25.get_scores(q_tokens)
        bm25_max = float(np.max(bm25_raw)) if np.max(bm25_raw) > 1e-8 else 1.0
        bm25_norm = bm25_raw / bm25_max

        combined: Dict[int, float] = {}
        for idx, score in zip(dense_ids[0], dense_scores[0]):
            if idx >= 0:
                combined[int(idx)] = self.alpha * float(max(0.0, score))

        for idx, b_score in enumerate(bm25_norm):
            combined[idx] = combined.get(idx, 0.0) + (1.0 - self.alpha) * float(b_score)

        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results: List[Dict[str, Any]] = []
        for idx, score in ranked:
            c = dict(self.chunks[idx])
            c["score"] = round(float(score), 4)
            results.append(c)
        return results

    def evaluate_compliance(
        self,
        metrology: Dict[str, Any],
        prognostics: Dict[str, Any],
        dl_anomaly: Dict[str, Any],
        exposure_condition: str = "humidity_moist_soil",
    ) -> Dict[str, Any]:
        """
        Neuro-symbolic compliance check:
        1. Symbolic threshold check against ACI 224R-01 Table 4.1.
        2. Grounded hybrid RAG query built from CV + ML/DL state.
        3. Strict clause-cited engineering remediation synthesis.
        """
        exp_label, limit_mm = EXPOSURE_LIMITS_MM.get(
            exposure_condition, EXPOSURE_LIMITS_MM["humidity_moist_soil"]
        )
        max_w = float(metrology.get("max_crack_width_mm", 0.0))
        rul = float(prognostics.get("predicted_rul_days", 1000.0))
        sev = prognostics.get("severity_label", "Healthy")
        stiff_loss = float(dl_anomaly.get("estimated_stiffness_loss_pct", 0.0))

        exceeds_aci = max_w > limit_mm
        status = "NON-COMPLIANT (ACTION REQUIRED)" if exceeds_aci else "COMPLIANT (WITHIN TOLERANCE)"

        # Neuro-symbolic query construction
        query_terms = [
            f"tolerable crack width {exp_label} {max_w:.2f} mm ACI 224R-01 Table 4.1",
            "structural assessment stiffness degradation frequency drop ACI 562" if stiff_loss > 10.0 else "",
            "epoxy injection repair or CFRP FRP strengthening" if exceeds_aci or rul < 365 else "monitoring inspection interval",
        ]
        rag_query = " ".join(t for t in query_terms if t)
        passages = self.retrieve(rag_query, top_k=int(self.cfg["nlp_rag"]["final_top_k"]))

        citations = [f"[{p['code_standard']} - {p['section']}]" for p in passages]

        recommendations: List[str] = []
        if exceeds_aci:
            recommendations.append(
                f"Measured max crack width ({max_w:.2f} mm) exceeds the ACI 224R-01 Table 4.1 limit of {limit_mm:.2f} mm "
                f"for '{exp_label}' exposure [ACI 224R-01 - Section 4.1]."
            )
            if max_w >= 0.41 or rul < 250:
                recommendations.append(
                    "Perform low-viscosity two-component epoxy resin injection for dormant structural cracks "
                    "[ACI 224R-01 - Section 5.3], followed by externally bonded CFRP laminate strengthening "
                    "designed per ACI 440.2R [ACI 562-19 - Section 6.4]."
                )
            else:
                recommendations.append(
                    "Seal active or fatigue-driven cracks using V-groove routing and elastomeric polyurethane sealant "
                    "[ACI 224R-01 - Section 5.4] and conduct chloride/corrosion mapping [ACI 562-19 - Section 6.1]."
                )
        else:
            recommendations.append(
                f"Measured max crack width ({max_w:.2f} mm) is within the ACI 224R-01 Table 4.1 limit ({limit_mm:.2f} mm) "
                f"for '{exp_label}' [ACI 224R-01 - Section 4.1]. Maintain routine visual & SHM logging."
            )

        if stiff_loss > 15.0 or rul < 365:
            recommendations.append(
                f"Detected {stiff_loss:.1f}% modal stiffness degradation with RUL={rul:.0f} days ({sev}). "
                "Mandate detailed strength evaluation [ACI 562-19 - Section 5.2] and 30-day accelerometer "
                "monitoring intervals [ACI 562-19 - Section 7.2]."
            )

        return {
            "compliance_status": status,
            "exceeds_aci_limit": exceeds_aci,
            "exposure_condition": exp_label,
            "aci_tolerable_limit_mm": limit_mm,
            "measured_max_width_mm": max_w,
            "rag_query_used": rag_query,
            "citations": citations,
            "remediation_plan": recommendations,
            "retrieved_passages": passages,
        }

    def answer_user_query(self, question: str, context_summary: Optional[str] = None) -> Dict[str, Any]:
        full_q = f"{question} {context_summary}" if context_summary else question
        passages = self.retrieve(full_q, top_k=4)
        citations = [f"[{p['code_standard']} - {p['section']}]" for p in passages]

        synthesized = (
            f"Based on retrieved ACI provisions ({', '.join(dict.fromkeys(citations))}):\n\n"
            + "\n\n".join(f"- **{p['code_standard']} ({p['section']})**: {p['text']}" for p in passages[:3])
        )
        return {
            "question": question,
            "answer": synthesized,
            "citations": citations,
            "passages": passages,
        }
