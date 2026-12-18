"""
Semantic Chunking & Hybrid Indexing (FAISS Dense + BM25 Sparse)
for ACI 224R-01 & ACI 562 Structural Building Codes.
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import List, Dict, Any

import yaml
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from pypdf import PdfReader


def _load_text_from_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8")


def semantic_chunk_aci_document(text: str, source_name: str, max_chars: int = 480) -> List[Dict[str, Any]]:
    """
    Split ACI code documents along Section headers first, preserving explicit
    clause/section metadata for strict citation enforcement.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    doc_title = lines[0] if lines else source_name
    code_family = "ACI 224R-01" if "224R" in doc_title or "224R" in source_name else (
        "ACI 562-19" if "562" in doc_title or "562" in source_name else source_name
    )

    chunks: List[Dict[str, Any]] = []
    current_section = "General"
    buffer: List[str] = []

    section_pattern = re.compile(r"^(Section\s+\d+(?:\.\d+)*\s*[-–:]\s*.+)$", re.IGNORECASE)

    def flush_buffer() -> None:
        if not buffer:
            return
        body = " ".join(buffer).strip()
        if not body:
            return
        # Sub-split if body exceeds max_chars
        if len(body) <= max_chars:
            chunks.append({
                "chunk_id": f"{code_family}::{current_section}::{len(chunks)}",
                "code_standard": code_family,
                "section": current_section,
                "source": source_name,
                "text": f"[{code_family} | {current_section}] {body}",
            })
        else:
            words = body.split()
            part: List[str] = []
            for w in words:
                part.append(w)
                if len(" ".join(part)) >= max_chars:
                    chunks.append({
                        "chunk_id": f"{code_family}::{current_section}::{len(chunks)}",
                        "code_standard": code_family,
                        "section": current_section,
                        "source": source_name,
                        "text": f"[{code_family} | {current_section}] {' '.join(part)}",
                    })
                    part = part[-12:]  # small overlap
            if part:
                chunks.append({
                    "chunk_id": f"{code_family}::{current_section}::{len(chunks)}",
                    "code_standard": code_family,
                    "section": current_section,
                    "source": source_name,
                    "text": f"[{code_family} | {current_section}] {' '.join(part)}",
                })

    for ln in lines[1:]:
        m = section_pattern.match(ln)
        if m:
            flush_buffer()
            buffer = []
            current_section = m.group(1)
        else:
            buffer.append(ln)
    flush_buffer()
    return chunks


class LocalEmbedder:
    """Wrapper around SentenceTransformers with deterministic fallback if offline."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.st_model = None
        import os
        if os.environ.get("HF_HUB_OFFLINE") == "1":
            return
        try:
            from sentence_transformers import SentenceTransformer
            self.st_model = SentenceTransformer(model_name, local_files_only=True)
        except Exception as exc:
            print(f"[RAG-Embed] SentenceTransformer not cached locally ({exc}); using deterministic TF-hash embedder.")

    def encode(self, texts: List[str]) -> np.ndarray:
        if self.st_model is not None:
            vecs = self.st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vecs, dtype=np.float32)

        # Deterministic 384-d signed feature hashing fallback
        dim = 384
        mat = np.zeros((len(texts), dim), dtype=np.float32)
        for row_i, txt in enumerate(texts):
            tokens = re.findall(r"[a-z0-9\.]+", txt.lower())
            for tok in tokens:
                h = abs(hash(tok)) % dim
                sign = 1.0 if (hash(tok + "_s") % 2 == 0) else -1.0
                mat[row_i, h] += sign
            norm = np.linalg.norm(mat[row_i])
            if norm > 1e-8:
                mat[row_i] /= norm
        return mat


def ingest_aci_codes(config_path: str = "config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    aci_dir = Path(cfg["paths"]["aci_docs_dir"])
    index_dir = Path(cfg["paths"]["faiss_index_dir"])
    index_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(list(aci_dir.glob("*.txt")) + list(aci_dir.glob("*.pdf")))
    if not files:
        raise FileNotFoundError(f"No ACI .txt or .pdf files found in {aci_dir}")

    all_chunks: List[Dict[str, Any]] = []
    max_chars = int(cfg["nlp_rag"]["chunk_size"])
    for fp in files:
        raw_text = _load_text_from_file(fp)
        all_chunks.extend(semantic_chunk_aci_document(raw_text, fp.name, max_chars=max_chars))

    embedder = LocalEmbedder(cfg["nlp_rag"]["embedding_model"])
    corpus_texts = [c["text"] for c in all_chunks]
    embeddings = embedder.encode(corpus_texts)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(index_dir / "aci_codes.faiss"))

    tokenized_corpus = [re.findall(r"[a-z0-9\.\-]+", txt.lower()) for txt in corpus_texts]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(index_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)

    with open(index_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2)

    summary = {
        "num_documents": len(files),
        "num_chunks": len(all_chunks),
        "embedding_dim": int(dim),
        "index_dir": str(index_dir),
    }
    print(f"[RAG-Ingest] Indexed {len(all_chunks)} semantic ACI chunks -> {index_dir}")
    return summary


if __name__ == "__main__":
    ingest_aci_codes()
