#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
script_es_rag_docaware_pchr.py

Doc-aware ES-RAG + Provenance-Constrained Hybrid Rerank (PCHR)

Why this script exists:
- For DocVQA/Sujet-style data, the question is tied to a specific image/document.
- A pure ES-RAG query uses only the question text and may retrieve evidence from other documents.
- This script injects current-document local evidence into the ES-RAG source pool before reranking.

Pipeline:
1) Load existing ES-RAG index from --workdir.
2) Query ES-RAG with only_need_context=True to get global structured context.
3) Parse ES-RAG Sources from raw_context.
4) Load current-image/current-document evidence from --corpus and inject it into the candidate pool.
5) Rerank merged candidates with:
      original rank prior + cross-encoder relevance + query-anchor match + answer-type score
6) Apply conservative constraints:
      keep original top-m candidates and ensure date/number/entity/identifier coverage when needed.
7) Generate a short source-grounded answer using only selected sources.

Recommended first test:
python script_es_rag_docaware_pchr.py ^
  --workdir expr/sujet_500 ^
  --data mini_dataset/Sujet-Finance-QA_500/data.json ^
  --corpus mini_dataset/Sujet-Finance-QA_500/corpus.json ^
  --use_doc_local ^
  --max_samples 3 ^
  --retrieval_top_k 30 ^
  --recall_top_k 40 ^
  --final_top_k 12 ^
  --reranker_model models/bge-reranker-v2-m3 ^
  --reranker_max_length 1024 ^
  --no_fp16 ^
  --insufficient_mode off ^
  --alpha_ce 0.25 ^
  --beta_rank 0.50 ^
  --alpha_anchor 0.15 ^
  --gamma_type 0.10 ^
  --keep_original_top_m 3 ^
  --enable_coverage_constraint ^
  --out_json expr/es_rag_docaware_pchr_3.json ^
  --out_csv expr/es_rag_docaware_pchr_3.csv ^
  --base_url https://api.openai.com/v1
"""

import argparse
import asyncio
import csv
import io
import json
import os
import re
import traceback
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm


# ============================================================
# Basic utilities
# ============================================================
def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def normalize_minmax(values: List[float]) -> List[float]:
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if abs(mx - mn) < 1e-8:
        return [1.0 for _ in values]
    return [float((v - mn) / (mx - mn)) for v in arr]


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def get_question_answer(item: Dict[str, Any]) -> Tuple[str, Any]:
    """Compatible with both direct QA format and qa_pairs format."""
    qa_pairs = item.get("qa_pairs") or []
    if qa_pairs:
        pair = qa_pairs[0]
        q = pair.get("question") or pair.get("query") or ""
        a = pair.get("answer") if "answer" in pair else pair.get("label", "")
        return str(q), a

    q = item.get("question") or item.get("query") or ""
    a = item.get("answer") if "answer" in item else item.get("label", "")
    return str(q), a


# ============================================================
# Loose diagnostic matching
# ============================================================
def normalize_for_match(s: str) -> str:
    s = str(s or "").lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def loose_gold_hit(text: str, gold: Any) -> bool:
    """
    Diagnose whether the gold answer appears in a candidate/selected source pool.
    This is only a loose diagnostic, not the final evaluation metric.
    """
    if isinstance(gold, list):
        golds = gold
    else:
        golds = [gold]

    t = normalize_for_match(text)
    if not t:
        return False

    for g in golds:
        raw = str(g or "").strip()
        if not raw:
            continue

        candidates = [raw]

        # Example: RJR (R.J. Reynolds Tobacco Company)
        if "(" in raw and ")" in raw:
            left = raw.split("(")[0].strip()
            inside = raw.split("(")[-1].replace(")", "").strip()
            if left:
                candidates.append(left)
            if inside:
                candidates.append(inside)

        # Split multi-answer strings if needed.
        for sep in [";", "|", "/"]:
            if sep in raw:
                candidates.extend([x.strip() for x in raw.split(sep) if x.strip()])

        for c in candidates:
            c_norm = normalize_for_match(c)
            if len(c_norm) >= 3 and c_norm in t:
                return True

    return False


# ============================================================
# ES-RAG context parsing
# ============================================================
def extract_section_block(context: str, section_name: str) -> str:
    """
    Extract a csv fenced block from ES-RAG context.
    Example section_name: Sources / Entities / Relationships
    """
    if not context:
        return ""
    pattern = rf"-----{re.escape(section_name)}-----\s*```csv\s*(.*?)```"
    m = re.search(pattern, context, flags=re.S)
    if m:
        return m.group(1).strip()

    # Fallback: extract until the next section marker.
    pattern2 = rf"-----{re.escape(section_name)}-----\s*(.*?)(?:\n-----|\Z)"
    m2 = re.search(pattern2, context, flags=re.S)
    return m2.group(1).strip() if m2 else ""


def parse_sources_from_context(context: str) -> List[Dict[str, Any]]:
    """
    Robustly parse the Sources section returned by ES-RAG.

    Important fix:
    - If the first column is a numeric id, treat it as id and join the rest as content.
    - If the first column is not numeric, treat the whole row as content.
    This prevents source text containing commas from being split incorrectly.
    """
    csv_block = extract_section_block(context, "Sources")
    if not csv_block:
        return []

    sources: List[Dict[str, Any]] = []
    seen_content = set()

    reader = csv.reader(io.StringIO(csv_block))
    rows = list(reader)
    if not rows:
        return []

    for row in rows:
        if not row:
            continue

        row = [normalize_ws(x) for x in row if normalize_ws(x)]
        if not row:
            continue

        lower_row = [x.lower() for x in row]
        if "content" in lower_row and ("id" in lower_row or lower_row[0] == "id"):
            continue

        if len(row) >= 2 and re.fullmatch(r"\d+", row[0]):
            sid = row[0]
            content = normalize_ws(",".join(row[1:]))
        else:
            sid = str(len(sources) + 1)
            content = normalize_ws(",".join(row))

        if not content:
            continue
        if content in seen_content:
            continue

        seen_content.add(content)
        sources.append({
            "source_id_in_context": sid,
            "rank": len(sources) + 1,
            "content": content,
            "source_origin": "es_rag",
        })

    return sources


# ============================================================
# Low-information source filtering
# ============================================================
def is_low_info_source(content: str) -> bool:
    text = normalize_ws(content or "")
    low = text.lower()

    if not text:
        return True
    if len(text) < 18:
        return True
    if low.startswith("###"):
        return True

    bad_titles = {
        "**document type:**",
        "**document type**",
        "**key details:**",
        "**key details**",
        "### document type",
        "### key details",
        "### financial document analysis:",
        "### financial document analysis",
    }
    if low in bad_titles:
        return True
    if text.endswith(":") and len(text.split()) <= 5:
        return True

    return False


def keep_top_candidates(sources: List[Dict[str, Any]], recall_top_k: int) -> List[Dict[str, Any]]:
    filtered = []
    for s in sources:
        if is_low_info_source(s.get("content", "")):
            continue
        filtered.append(s)

    if recall_top_k and recall_top_k > 0:
        return filtered[:recall_top_k]
    return filtered


# ============================================================
# Doc-aware local evidence injection
# ============================================================
def norm_key(x: str) -> str:
    """Normalize an image/document key. Keep basename and lowercase."""
    x = str(x or "").replace("\\", "/").strip()
    if not x:
        return ""
    return os.path.basename(x).lower().strip()


def stem_key(x: str) -> str:
    k = norm_key(x)
    return os.path.splitext(k)[0].lower().strip() if k else ""


def key_variants(x: str) -> List[str]:
    """Return key variants so 203.jpeg can match 203 or a full path."""
    out = []
    k = norm_key(x)
    s = stem_key(x)
    for v in [k, s]:
        if v and v not in out:
            out.append(v)
    return out


def split_local_text(text: str, chunk_chars: int = 1200, overlap: int = 150) -> List[str]:
    text = normalize_ws(text)
    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)
    overlap = max(0, min(overlap, chunk_chars // 2)) if chunk_chars > 0 else 0

    while start < n:
        end = min(n, start + chunk_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(0, end - overlap)

    return chunks


def build_corpus_image_index(corpus_items: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Build image/doc id -> corpus items index.
    Compatible with fields:
    id, doc_id, image_path, image_paths, source_pdf, file_name, filename, content.
    """
    index: Dict[str, List[Dict[str, Any]]] = {}

    def add_key(key: Any, item: Dict[str, Any]) -> None:
        for v in key_variants(str(key or "")):
            index.setdefault(v, []).append(item)

    for item in corpus_items:
        for field in ["id", "doc_id", "image_id", "image_path", "source_pdf", "file_name", "filename"]:
            if item.get(field):
                add_key(item.get(field), item)

        for p in item.get("image_paths", []) or []:
            add_key(p, item)

        # Some corpus files may store metadata as a nested dict.
        meta = item.get("metadata") or {}
        if isinstance(meta, dict):
            for field in ["id", "doc_id", "image_id", "image_path", "source_pdf", "file_name", "filename"]:
                if meta.get(field):
                    add_key(meta.get(field), item)

    return index


def get_item_image_keys(item: Dict[str, Any], sample_id: str) -> List[str]:
    keys = []

    def add(x: Any) -> None:
        for v in key_variants(str(x or "")):
            if v and v not in keys:
                keys.append(v)

    add(sample_id)
    for field in ["id", "doc_id", "image_id", "image_path", "source_pdf", "file_name", "filename"]:
        if item.get(field):
            add(item.get(field))

    for p in item.get("image_paths", []) or []:
        add(p)

    meta = item.get("metadata") or {}
    if isinstance(meta, dict):
        for field in ["id", "doc_id", "image_id", "image_path", "source_pdf", "file_name", "filename"]:
            if meta.get(field):
                add(meta.get(field))

    return keys


def extract_text_from_item(item: Dict[str, Any]) -> str:
    """Try common fields for local document text/OCR."""
    for field in ["content", "ocr", "ocr_text", "text", "page_content", "document", "markdown"]:
        v = item.get(field)
        if isinstance(v, str) and v.strip():
            return v

    # Some OCR outputs are list[str] or list[dict].
    for field in ["ocr_results", "tokens", "words", "lines"]:
        v = item.get(field)
        if isinstance(v, list):
            parts = []
            for x in v:
                if isinstance(x, str):
                    parts.append(x)
                elif isinstance(x, dict):
                    parts.append(str(x.get("text") or x.get("content") or x.get("word") or ""))
            text = " ".join([p for p in parts if p])
            if text.strip():
                return text

    return ""


def get_doc_local_sources(
    item: Dict[str, Any],
    sample_id: str,
    corpus_index: Dict[str, List[Dict[str, Any]]],
    max_chunks: int = 20,
    chunk_chars: int = 1200,
    overlap: int = 150,
) -> List[Dict[str, Any]]:
    """
    Get evidence from the current image/document itself.
    This fixes the problem that global ES-RAG retrieves evidence from other images.
    """
    keys = get_item_image_keys(item, sample_id)
    matched_items: List[Dict[str, Any]] = []

    for k in keys:
        matched_items.extend(corpus_index.get(k, []))

    # Fallback: if the dataset item itself already contains content/OCR.
    if extract_text_from_item(item):
        matched_items.append(item)

    sources = []
    seen = set()

    for citem in matched_items:
        text = extract_text_from_item(citem)
        if not text:
            continue

        chunks = split_local_text(text, chunk_chars=chunk_chars, overlap=overlap)
        for chunk in chunks:
            key = normalize_ws(chunk)[:500].lower()
            if not key or key in seen:
                continue
            seen.add(key)

            sources.append({
                "source_id_in_context": f"LOCAL_{len(sources) + 1}",
                "rank": len(sources) + 1,
                "content": chunk,
                "source_origin": "doc_local",
                "matched_keys": keys,
            })

            if max_chunks and len(sources) >= max_chunks:
                return sources

    return sources


def merge_doc_local_and_es_sources(
    local_sources: List[Dict[str, Any]],
    es_sources: List[Dict[str, Any]],
    doc_local_first: bool = True,
) -> List[Dict[str, Any]]:
    """Put current-document evidence first, then ES-RAG global evidence. Deduplicate by content."""
    ordered = (local_sources + es_sources) if doc_local_first else (es_sources + local_sources)
    merged: List[Dict[str, Any]] = []
    seen = set()

    for s in ordered:
        content = normalize_ws(s.get("content", ""))
        if not content:
            continue
        key = content[:500].lower()
        if key in seen:
            continue
        seen.add(key)
        merged.append(dict(s))

    # Reassign rank after merging so local sources get strong rank prior if doc_local_first=True.
    for i, s in enumerate(merged):
        s["rank"] = i + 1

    return merged


# ============================================================
# Answer-type, anchor, coverage scores
# ============================================================
MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"


def infer_query_answer_type(question: str) -> str:
    q = question.lower()
    if any(x in q for x in ["how much", "amount", "total", "net income", "revenue", "cost", "price", "balance", "cash", "money", "payment"]):
        return "money_or_number"
    if any(x in q for x in ["date", "dated", "when", "year", "month", "quarter"]):
        return "date"
    if any(x in q for x in ["percentage", "percent", "%", "rate", "margin"]):
        return "percentage"
    if any(x in q for x in ["invoice", "number", "id", "identifier", "account", "customer", "order"]):
        return "identifier"
    if any(x in q for x in ["who", "company", "name", "vendor", "client", "supplier", "issuer", "sender"]):
        return "entity_name"
    return "general"


def answer_type_score(question: str, source_text: str) -> float:
    typ = infer_query_answer_type(question)
    s = source_text or ""

    has_number = bool(re.search(r"\d", s))
    has_money = bool(re.search(r"[$€£¥]\s*\d|\d[\d,]*(?:\.\d+)?\s*(?:usd|eur|rmb|dollars?)", s, flags=re.I))
    has_percent = bool(re.search(r"\d+(?:\.\d+)?\s*%|percent|percentage", s, flags=re.I))
    has_date = bool(re.search(rf"\b(?:19|20)\d{{2}}\b|\b\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}\b|\b{MONTHS}\b", s, flags=re.I))
    has_identifier = bool(re.search(r"\b[A-Z]{1,6}[-_]?\d{2,}\b|\b\d{4,}\b", s))

    if typ == "money_or_number":
        return 1.0 if (has_money or has_number) else 0.0
    if typ == "date":
        return 1.0 if has_date else 0.0
    if typ == "percentage":
        return 1.0 if has_percent else 0.0
    if typ == "identifier":
        return 1.0 if has_identifier else 0.0
    if typ == "entity_name":
        return 0.5 if len(re.findall(r"\b[A-Z][A-Za-z&.,'-]{2,}\b", s)) >= 2 else 0.0
    return 0.0


def extract_query_anchors(question: str) -> List[str]:
    q = str(question or "")
    anchors: List[str] = []

    anchors += re.findall(rf"\b{MONTHS}\s+\d{{1,2}},?\s+\d{{4}}\b", q, flags=re.I)
    anchors += re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", q)
    anchors += re.findall(r"\b(?:19|20)\d{2}\b", q)
    anchors += re.findall(r"[$€£¥]\s*\d[\d,]*(?:\.\d+)?", q)
    anchors += re.findall(r"\b[A-Z]{1,6}[-_]?\d{2,}\b", q)
    anchors += re.findall(r"\b\d[\d,]{2,}(?:\.\d+)?%?\b", q)

    field_words = [
        "invoice", "issuer", "company", "sender", "vendor", "client",
        "customer", "account", "total", "amount", "date", "dated", "letter",
        "payment", "revenue", "income", "balance", "cost", "number"
    ]
    q_low = q.lower()
    anchors += [w for w in field_words if w in q_low]

    out = []
    seen = set()
    for a in anchors:
        a = normalize_ws(a)
        key = a.lower()
        if a and key not in seen:
            seen.add(key)
            out.append(a)
    return out


def anchor_match_score(question: str, source_text: str) -> float:
    anchors = extract_query_anchors(question)
    if not anchors:
        return 0.0
    s = str(source_text or "").lower()
    hit = sum(1 for a in anchors if a.lower() in s)
    return min(1.0, hit / max(1, len(anchors)))


def required_coverages(question: str) -> List[str]:
    q = str(question or "").lower()
    req = []
    if any(x in q for x in ["date", "dated", "when", "year", "month"]):
        req.append("date")
    if any(x in q for x in ["amount", "total", "cost", "price", "revenue", "income", "balance", "payment", "how much"]):
        req.append("number")
    if any(x in q for x in ["invoice", "account", "id", "identifier", "number"]):
        req.append("identifier")
    if any(x in q for x in ["who", "company", "issuer", "sender", "vendor", "client", "supplier", "customer"]):
        req.append("entity")
    return req


def source_has_coverage(source_text: str, cov: str) -> bool:
    s = str(source_text or "")
    if cov == "date":
        return bool(re.search(rf"\b{MONTHS}\b|\b(?:19|20)\d{{2}}\b|\b\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}\b", s, flags=re.I))
    if cov == "number":
        return bool(re.search(r"[$€£¥]?\s*\d[\d,]*(?:\.\d+)?%?", s))
    if cov == "identifier":
        return bool(re.search(r"\b[A-Z]{1,6}[-_]?\d{2,}\b|\b\d{4,}\b|invoice|account|number|id", s, flags=re.I))
    if cov == "entity":
        return bool(
            re.search(r"\b(?:corp|corporation|company|inc|ltd|llc|division|bank|group|industries|limited|institute|laboratories)\b", s, flags=re.I)
            or len(re.findall(r"\b[A-Z][A-Za-z&.,'-]{2,}\b", s)) >= 2
        )
    return False


# ============================================================
# Cross-encoder reranker
# ============================================================
class TransformersReranker:
    def __init__(self, model_path: str, max_length: int = 1024):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.max_length = max_length

        # If model_path is a local directory, normalize it. If not, keep as provided.
        model_name_or_path = os.path.abspath(model_path) if os.path.isdir(model_path) else model_path

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            local_files_only=True,
            use_fast=True,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path,
            local_files_only=True,
        ).to(self.device)
        self.model.eval()

    def compute_score(self, pairs: List[List[str]], batch_size: int = 8):
        scores = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            queries = [p[0] for p in batch]
            passages = [p[1] for p in batch]
            inputs = self.tokenizer(
                queries,
                passages,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self.torch.no_grad():
                logits = self.model(**inputs).logits
            scores.extend([float(x) for x in logits.view(-1).detach().cpu().tolist()])
        return scores[0] if len(scores) == 1 else scores


def load_cross_encoder(model_name: str, use_fp16: bool = True, max_length: int = 1024):
    # use_fp16 is kept for CLI compatibility. Transformers local loader runs safely on CPU/GPU.
    print(f"Loading local transformers reranker: {model_name}, max_length={max_length}")
    return TransformersReranker(model_name, max_length=max_length)


def compute_ce_scores(reranker, question: str, sources: List[Dict[str, Any]], batch_size: int) -> List[float]:
    if not sources:
        return []
    pairs = [[question, s.get("content", "")] for s in sources]
    scores = reranker.compute_score(pairs, batch_size=batch_size)
    if isinstance(scores, (float, int)):
        scores = [float(scores)]
    return [float(x) for x in scores]


def select_with_constraints(
    ranked_sources: List[Dict[str, Any]],
    original_sources: List[Dict[str, Any]],
    question: str,
    final_top_k: int,
    keep_original_top_m: int,
    enable_coverage_constraint: bool,
) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    used = set()

    def key_of(x: Dict[str, Any]) -> str:
        return normalize_ws(x.get("content", ""))[:500].lower()

    def add_source(x: Dict[str, Any]) -> None:
        k = key_of(x)
        if k and k not in used:
            selected.append(x)
            used.add(k)

    # 1) Protect the top original candidates. With doc-aware merge, these are usually local evidence.
    for s in original_sources[:max(0, keep_original_top_m)]:
        sk = key_of(s)
        matched = None
        for r in ranked_sources:
            if key_of(r) == sk:
                matched = r
                break
        add_source(matched or s)

    # 2) Ensure answer-type coverage.
    if enable_coverage_constraint:
        for cov in required_coverages(question):
            if any(source_has_coverage(s.get("content", ""), cov) for s in selected):
                continue
            for r in ranked_sources:
                if source_has_coverage(r.get("content", ""), cov):
                    add_source(r)
                    break

    # 3) Fill by hybrid score.
    for r in ranked_sources:
        if final_top_k and len(selected) >= final_top_k:
            break
        add_source(r)

    return selected[:final_top_k] if final_top_k and final_top_k > 0 else selected


def rerank_sources(
    question: str,
    sources: List[Dict[str, Any]],
    reranker,
    batch_size: int,
    final_top_k: int,
    alpha_ce: float,
    beta_rank: float,
    gamma_type: float,
    alpha_anchor: float = 0.15,
    keep_original_top_m: int = 3,
    enable_coverage_constraint: bool = True,
    disable_rerank: bool = False,
) -> List[Dict[str, Any]]:
    """
    Provenance-Constrained Hybrid Rerank.

    final_score = beta_rank    * original source-rank prior
                + alpha_ce     * cross-encoder relevance
                + alpha_anchor * query-anchor matching
                + gamma_type   * answer-type consistency
    """
    if not sources:
        return []

    if disable_rerank:
        ce_scores = [0.0 for _ in sources]
        ce_norm = [0.0 for _ in sources]
    else:
        ce_scores = compute_ce_scores(reranker, question, sources, batch_size=batch_size)
        ce_norm = normalize_minmax(ce_scores)

    rank_priors = [1.0 / np.log2(max(2, int(s.get("rank", i + 1)) + 1)) for i, s in enumerate(sources)]
    rank_norm = normalize_minmax(rank_priors)

    type_scores = [answer_type_score(question, s.get("content", "")) for s in sources]
    anchor_scores = [anchor_match_score(question, s.get("content", "")) for s in sources]

    ranked = []
    for s, raw_ce, n_ce, n_rank, t_score, a_score in zip(sources, ce_scores, ce_norm, rank_norm, type_scores, anchor_scores):
        final_score = beta_rank * n_rank + alpha_ce * n_ce + alpha_anchor * a_score + gamma_type * t_score
        item = dict(s)
        item["ce_score"] = float(raw_ce)
        item["ce_score_norm"] = float(n_ce)
        item["rank_prior_norm"] = float(n_rank)
        item["answer_type_score"] = float(t_score)
        item["anchor_match_score"] = float(a_score)
        item["final_score"] = float(final_score)
        ranked.append(item)

    ranked.sort(key=lambda x: (-safe_float(x.get("final_score")), int(x.get("rank", 999999))))

    return select_with_constraints(
        ranked_sources=ranked,
        original_sources=sources,
        question=question,
        final_top_k=final_top_k,
        keep_original_top_m=keep_original_top_m,
        enable_coverage_constraint=enable_coverage_constraint,
    )


# ============================================================
# Generation
# ============================================================
def build_selected_source_context(selected_sources: List[Dict[str, Any]], max_chars_per_source: int) -> str:
    parts = []
    for i, s in enumerate(selected_sources, start=1):
        content = s.get("content", "")
        if max_chars_per_source and max_chars_per_source > 0:
            content = content[:max_chars_per_source]
        origin = s.get("source_origin", "unknown")
        sid = s.get("source_id_in_context", "")
        parts.append(f"[S{i}] origin={origin}; id={sid}\n{content}")
    return "\n\n".join(parts)


def build_generation_messages(
    question: str,
    selected_sources: List[Dict[str, Any]],
    max_chars_per_source: int,
    cite: bool,
    insufficient_mode: str,
) -> List[Dict[str, str]]:
    source_context = build_selected_source_context(selected_sources, max_chars_per_source)
    cite_rule = "Cite the source id such as [S1] after the answer." if cite else "Do not include citations in the final answer."

    if insufficient_mode == "strict":
        insuff_rule = 'If the selected sources do not contain enough information to answer the question, answer exactly: Insufficient evidence.'
    elif insufficient_mode == "off":
        insuff_rule = 'Never answer "Insufficient evidence". Extract the most likely short answer from the selected sources. If multiple candidates exist, choose the one most directly associated with the question.'
    else:
        insuff_rule = 'Answer Insufficient evidence only when none of the selected sources mention the requested entity, value, date, company, or field. If the sources are partially relevant, give the best short answer strictly supported by them.'

    system_prompt = f"""
You are a source-grounded document question answering assistant.
Use ONLY the selected source evidence provided by the user.
{insuff_rule}
Give a short answer. Do not explain unless necessary.
{cite_rule}
""".strip()

    user_prompt = f"""
Question:
{question}

Selected source evidence:
{source_context}

Final answer:
""".strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


async def generate_answer(
    client: AsyncOpenAI,
    model: str,
    question: str,
    selected_sources: List[Dict[str, Any]],
    max_chars_per_source: int,
    cite: bool,
    insufficient_mode: str,
    temperature: float,
    max_tokens: int,
) -> str:
    if not selected_sources:
        return "Insufficient evidence."

    messages = build_generation_messages(
        question,
        selected_sources,
        max_chars_per_source,
        cite=cite,
        insufficient_mode=insufficient_mode,
    )
    resp = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


# ============================================================
# ES-RAG retrieval wrapper
# ============================================================
def build_query_param(QueryParam, mode: str, retrieval_top_k: int):
    """Some QueryParam versions accept top_k, some may not. Keep it compatible."""
    try:
        return QueryParam(mode=mode, only_need_context=True, top_k=retrieval_top_k)
    except TypeError:
        param = QueryParam(mode=mode, only_need_context=True)
        try:
            setattr(param, "top_k", retrieval_top_k)
        except Exception:
            pass
        return param


# ============================================================
# Main
# ============================================================
async def run(args):
    if args.api_key_file and os.path.exists(args.api_key_file):
        os.environ["OPENAI_API_KEY"] = open(args.api_key_file, "r", encoding="utf-8").read().strip()
    elif not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not found. Provide --api_key_file or set OPENAI_API_KEY.")

    os.environ["OPENAI_BASE_URL"] = args.base_url.rstrip("/")
    print(f"BASE_URL used: {os.environ['OPENAI_BASE_URL']}")
    print(f"Generation model: {args.model}")

    from hypergraphrag import HyperGraphRAG, QueryParam

    dataset = load_json(args.data)
    if args.max_samples and args.max_samples > 0:
        dataset = dataset[: args.max_samples]

    corpus_index: Dict[str, List[Dict[str, Any]]] = {}
    if args.use_doc_local or args.doc_local_only:
        print(f"Loading corpus for doc-aware evidence: {args.corpus}")
        corpus_items = load_json(args.corpus)
        if not isinstance(corpus_items, list):
            raise ValueError("--corpus must be a JSON list of dict items.")
        corpus_index = build_corpus_image_index(corpus_items)
        print(f"Doc-aware corpus index keys: {len(corpus_index)}")

    print(f"Loading ES-RAG from: {args.workdir}")
    rag = HyperGraphRAG(working_dir=args.workdir, enable_llm_cache=args.enable_cache)

    reranker = None
    if not args.disable_rerank:
        print(f"Loading cross-encoder reranker: {args.reranker_model}")
        reranker = load_cross_encoder(
            args.reranker_model,
            use_fp16=(not args.no_fp16),
            max_length=args.reranker_max_length,
        )
    else:
        print("Cross-encoder reranker disabled: using rank/anchor/type scores only.")

    client = AsyncOpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["OPENAI_BASE_URL"],
    )

    rows = []
    json_results = []

    print(f"Samples: {len(dataset)}")
    print(f"ES-RAG retrieval_top_k={args.retrieval_top_k}, recall_top_k'={args.recall_top_k}, final_top_k={args.final_top_k}")
    print(f"Doc-aware: use_doc_local={args.use_doc_local}, doc_local_only={args.doc_local_only}, local_max_chunks={args.local_max_chunks}")
    print(f"Score weights: alpha_ce={args.alpha_ce}, beta_rank={args.beta_rank}, alpha_anchor={args.alpha_anchor}, gamma_type={args.gamma_type}")

    for idx, item in enumerate(tqdm(dataset, desc="DocAware-PCHR", unit="sample")):
        sample_id = str(item.get("id") or item.get("doc_id") or item.get("image_id") or idx)
        question, gt = get_question_answer(item)
        if not question:
            continue

        error = ""
        raw_context = ""
        all_sources: List[Dict[str, Any]] = []
        local_sources: List[Dict[str, Any]] = []
        merged_sources: List[Dict[str, Any]] = []
        candidate_sources: List[Dict[str, Any]] = []
        selected_sources: List[Dict[str, Any]] = []
        answer = ""

        try:
            # 1) ES-RAG global candidates.
            if not args.doc_local_only:
                param = build_query_param(QueryParam, args.mode, args.retrieval_top_k)
                raw_context = await rag.aquery(question, param=param)
                all_sources = parse_sources_from_context(raw_context)

            # 2) Current document/image local candidates.
            if args.use_doc_local or args.doc_local_only:
                local_sources = get_doc_local_sources(
                    item=item,
                    sample_id=sample_id,
                    corpus_index=corpus_index,
                    max_chunks=args.local_max_chunks,
                    chunk_chars=args.local_chunk_chars,
                    overlap=args.local_chunk_overlap,
                )

            # 3) Merge candidates. Local evidence first by default.
            if args.doc_local_only:
                merged_sources = local_sources
            else:
                merged_sources = merge_doc_local_and_es_sources(
                    local_sources=local_sources,
                    es_sources=all_sources,
                    doc_local_first=args.doc_local_first,
                )

            candidate_sources = keep_top_candidates(merged_sources, args.recall_top_k)

            # 4) Hybrid rerank.
            selected_sources = rerank_sources(
                question=question,
                sources=candidate_sources,
                reranker=reranker,
                batch_size=args.rerank_batch_size,
                final_top_k=args.final_top_k,
                alpha_ce=args.alpha_ce,
                beta_rank=args.beta_rank,
                gamma_type=args.gamma_type,
                alpha_anchor=args.alpha_anchor,
                keep_original_top_m=args.keep_original_top_m,
                enable_coverage_constraint=args.enable_coverage_constraint,
                disable_rerank=args.disable_rerank,
            )

            # 5) Generate answer.
            answer = await generate_answer(
                client=client,
                model=args.model,
                question=question,
                selected_sources=selected_sources,
                max_chars_per_source=args.max_chars_per_source,
                cite=args.cite,
                insufficient_mode=args.insufficient_mode,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )

        except Exception as e:
            error = str(e)
            traceback.print_exc()
            answer = f"[ERROR] {error}"

        all_source_text = "\n".join([s.get("content", "") for s in all_sources])
        local_text = "\n".join([s.get("content", "") for s in local_sources])
        candidate_text = "\n".join([s.get("content", "") for s in candidate_sources])
        selected_text = "\n".join([s.get("content", "") for s in selected_sources])

        gold_in_all_sources = loose_gold_hit(all_source_text, gt)
        gold_in_local_sources = loose_gold_hit(local_text, gt)
        gold_in_candidates = loose_gold_hit(candidate_text, gt)
        gold_in_selected = loose_gold_hit(selected_text, gt)

        selected_compact = [
            {
                "selected_rank": i + 1,
                "original_rank": s.get("rank"),
                "source_id_in_context": s.get("source_id_in_context"),
                "source_origin": s.get("source_origin"),
                "content": s.get("content"),
                "ce_score": s.get("ce_score"),
                "ce_score_norm": s.get("ce_score_norm"),
                "rank_prior_norm": s.get("rank_prior_norm"),
                "anchor_match_score": s.get("anchor_match_score"),
                "final_score": s.get("final_score"),
                "answer_type_score": s.get("answer_type_score"),
            }
            for i, s in enumerate(selected_sources)
        ]

        result_item = {
            "id": sample_id,
            "question": question,
            "ground_truth": gt,
            "answer": answer,
            "prediction": answer,
            "generation": answer,
            "method": "ES-RAG-DocAware-PCHR",
            "es_source_count": len(all_sources),
            "local_source_count": len(local_sources),
            "merged_source_count": len(merged_sources),
            "candidate_source_count": len(candidate_sources),
            "selected_source_count": len(selected_sources),
            "gold_in_all_sources": gold_in_all_sources,
            "gold_in_local_sources": gold_in_local_sources,
            "gold_in_candidates": gold_in_candidates,
            "gold_in_selected": gold_in_selected,
            "selected_sources": selected_compact,
            "error": error,
        }
        if args.save_raw_context:
            result_item["raw_context"] = raw_context
        json_results.append(result_item)

        rows.append({
            "id": sample_id,
            "question": question,
            "ground_truth": gt,
            "prediction": answer,
            "generation": answer,
            "es_source_count": len(all_sources),
            "local_source_count": len(local_sources),
            "merged_source_count": len(merged_sources),
            "candidate_source_count": len(candidate_sources),
            "selected_source_count": len(selected_sources),
            "gold_in_all_sources": gold_in_all_sources,
            "gold_in_local_sources": gold_in_local_sources,
            "gold_in_candidates": gold_in_candidates,
            "gold_in_selected": gold_in_selected,
            "selected_origins": " || ".join(str(s.get("source_origin")) for s in selected_sources),
            "selected_original_ranks": " || ".join(str(s.get("rank")) for s in selected_sources),
            "selected_ce_scores": " || ".join(str(round(safe_float(s.get("ce_score")), 6)) for s in selected_sources),
            "selected_final_scores": " || ".join(str(round(safe_float(s.get("final_score")), 6)) for s in selected_sources),
            "selected_anchor_scores": " || ".join(str(round(safe_float(s.get("anchor_match_score")), 6)) for s in selected_sources),
            "selected_answer_type_scores": " || ".join(str(round(safe_float(s.get("answer_type_score")), 6)) for s in selected_sources),
            "selected_source_preview": " || ".join(normalize_ws(s.get("content", ""))[:200] for s in selected_sources),
            "error": error,
        })

        if args.print_every and (idx + 1) % args.print_every == 0:
            print(f"Processed {idx + 1}/{len(dataset)}")

    ensure_parent_dir(args.out_json)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(json_results, f, ensure_ascii=False, indent=2)

    if args.out_csv:
        ensure_parent_dir(args.out_csv)
        pd.DataFrame(rows).to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("Doc-aware ES-RAG + PCHR finished")
    print(f"Saved JSON: {args.out_json}")
    if args.out_csv:
        print(f"Saved CSV:  {args.out_csv}")
    print(f"Total results: {len(json_results)}")
    print("=" * 80)


# ============================================================
# Args
# ============================================================
def parse_args():
    ap = argparse.ArgumentParser()

    # Existing index / data
    ap.add_argument("--workdir", type=str, default="expr/sujet_500", help="Existing ES-RAG working_dir. Do not rebuild index.")
    ap.add_argument("--data", type=str, default=r"mini_dataset/Sujet-Finance-QA_500/data.json", help="Evaluation data.json path.")
    ap.add_argument("--corpus", type=str, default=r"mini_dataset/Sujet-Finance-QA_500/corpus.json", help="Corpus JSON used for current-document local evidence.")
    ap.add_argument("--max_samples", type=int, default=10, help="0 means all samples.")
    ap.add_argument("--mode", type=str, default="hybrid", choices=["hybrid", "local", "global"])

    # Doc-aware local evidence
    ap.add_argument("--use_doc_local", action="store_true", help="Inject current image/document local evidence from --corpus.")
    ap.add_argument("--doc_local_only", action="store_true", help="Use only current-document local evidence; skip ES-RAG global candidates. Useful for ablation.")
    ap.add_argument("--doc_local_first", action="store_true", default=True, help="Put local evidence before ES-RAG evidence before reranking.")
    ap.add_argument("--local_max_chunks", type=int, default=20)
    ap.add_argument("--local_chunk_chars", type=int, default=1200)
    ap.add_argument("--local_chunk_overlap", type=int, default=150)

    # Retrieval and selection
    ap.add_argument("--retrieval_top_k", type=int, default=30, help="ES-RAG top_k before context construction.")
    ap.add_argument("--recall_top_k", type=int, default=40, help="top-k' merged source candidates. 0 means all.")
    ap.add_argument("--final_top_k", type=int, default=12, help="final top-k selected source evidence for generation.")
    ap.add_argument("--reranker_model", type=str, default="models/bge-reranker-v2-m3")
    ap.add_argument("--reranker_max_length", type=int, default=1024)
    ap.add_argument("--rerank_batch_size", type=int, default=8)
    ap.add_argument("--no_fp16", action="store_true", help="Kept for compatibility. Local transformers loader does not require fp16.")
    ap.add_argument("--disable_rerank", action="store_true", help="Ablation: do not use cross-encoder, only rank/anchor/type scores.")

    # Utility score weights
    ap.add_argument("--alpha_ce", type=float, default=0.25, help="Weight of normalized cross-encoder score.")
    ap.add_argument("--beta_rank", type=float, default=0.50, help="Weight of source-rank prior.")
    ap.add_argument("--alpha_anchor", type=float, default=0.15, help="Weight of query-anchor matching score.")
    ap.add_argument("--gamma_type", type=float, default=0.10, help="Weight of answer-type consistency score.")
    ap.add_argument("--keep_original_top_m", type=int, default=3)
    ap.add_argument("--enable_coverage_constraint", action="store_true")

    # Generation
    ap.add_argument("--model", type=str, default="gpt-4o-mini", help="Generation model name.")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=64)
    ap.add_argument("--max_chars_per_source", type=int, default=2500)
    ap.add_argument("--cite", action="store_true", help="If set, ask model to cite [S1]. Default off to protect EM/F1.")
    ap.add_argument("--insufficient_mode", type=str, default="off", choices=["strict", "soft", "off"])

    # Output
    ap.add_argument("--out_json", type=str, default="expr/es_rag_docaware_pchr.json")
    ap.add_argument("--out_csv", type=str, default="expr/es_rag_docaware_pchr.csv")
    ap.add_argument("--save_raw_context", action="store_true", help="Save raw ES-RAG context into JSON. Large output; use only for debugging.")

    # API / cache
    ap.add_argument("--api_key_file", type=str, default="openai_api_key.txt")
    ap.add_argument("--base_url", type=str, default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--enable_cache", action="store_true", help="Enable ES-RAG LLM cache. Usually keep off for doc-aware experiments.")
    ap.add_argument("--print_every", type=int, default=10)

    return ap.parse_args()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))

# 100条docaware ocr+ pchr 














# 消融实验
# ES-RAG + PCHR，不加当前图片 OCR


# DocAware no-rerank，ES-RAG + 当前图片 OCR 证据注入本身是否有效


# DocAware-PCHR，最终方法
