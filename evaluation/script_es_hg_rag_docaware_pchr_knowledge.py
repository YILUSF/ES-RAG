#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluation/script_es_hg_rag_docaware_pchr_knowledge.py

Knowledge-only version for Doc-aware ES-RAG ablations.
It outputs results/<method>/<data_source>/test_knowledge.json, compatible with the original evaluation flow:
1) script -> test_knowledge.json
2) generation script -> predictions
3) scoring script -> metrics

This script reuses functions from script_es_rag_docaware_pchr.py in the project root.
"""

import os
import sys
import csv
import io
import json
import argparse
import asyncio
import traceback
from typing import Any, Dict, List
from tqdm.asyncio import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # HyperGraphRAG-new/ if placed in evaluation/
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# If the script is placed in project root instead of evaluation/, also keep current dir available.
CUR = os.path.dirname(os.path.abspath(__file__))
if CUR not in sys.path:
    sys.path.insert(0, CUR)

from hypergraphrag import HyperGraphRAG, QueryParam

from script_es_rag_docaware_pchr import (
    load_json,
    get_question_answer,
    build_corpus_image_index,
    build_query_param,
    parse_sources_from_context,
    get_doc_local_sources,
    merge_doc_local_and_es_sources,
    keep_top_candidates,
    rerank_sources,
    load_cross_encoder,
    loose_gold_hit,
    normalize_ws,
)


def sources_to_knowledge(selected_sources: List[Dict[str, Any]], title: str = "Doc-aware selected source evidence") -> str:
    """Build a HyperGraphRAG-like knowledge block containing only selected Sources."""
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["id", "content"])
    for i, s in enumerate(selected_sources, start=1):
        sid = s.get("source_id_in_context") or f"S{i}"
        origin = s.get("source_origin") or "esrag"
        content = normalize_ws(s.get("content", ""))
        # Keep origin inside content so generation can still see whether it is local OCR or ES-RAG.
        writer.writerow([str(sid), f"[{origin}] {content}"])

    csv_text = out.getvalue().strip()
    return (
        f"-----Entities-----\n"
        f"```csv\nid,entity,description\n```\n\n"
        f"-----Relationships-----\n"
        f"```csv\nid,source,target,description\n```\n\n"
        f"-----Sources-----\n"
        f"{title}. Use these selected sources as the primary evidence for answering the question.\n"
        f"```csv\n{csv_text}\n```"
    )


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", type=str, default="expr/sujet_500")
    ap.add_argument("--data", type=str, default=r"mini_dataset/Sujet-Finance-QA_500/data_ocr_300.json")
    ap.add_argument("--corpus", type=str, default=r"mini_dataset/Sujet-Finance-QA_500/corpus_ocr_300.json")
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default="results")
    ap.add_argument("--data_source", type=str, default="sujet_docaware_pchr_300")
    ap.add_argument("--method_name", type=str, default="ES-HG-RAG-DocAware-PCHR")
    ap.add_argument("--mode", type=str, default="hybrid", choices=["hybrid", "local", "global"])

    # Doc-aware ablation flags
    ap.add_argument("--use_doc_local", action="store_true")
    ap.add_argument("--doc_local_only", action="store_true")
    ap.add_argument("--doc_local_first", action="store_true", default=True)
    ap.add_argument("--local_max_chunks", type=int, default=20)
    ap.add_argument("--local_chunk_chars", type=int, default=1200)
    ap.add_argument("--local_chunk_overlap", type=int, default=150)

    # Retrieval / selection
    ap.add_argument("--retrieval_top_k", type=int, default=30)
    ap.add_argument("--recall_top_k", type=int, default=40)
    ap.add_argument("--final_top_k", type=int, default=12)
    ap.add_argument("--disable_rerank", action="store_true")
    ap.add_argument("--reranker_model", type=str, default="models/bge-reranker-v2-m3")
    ap.add_argument("--reranker_max_length", type=int, default=1024)
    ap.add_argument("--rerank_batch_size", type=int, default=8)
    ap.add_argument("--no_fp16", action="store_true")

    # Hybrid scoring weights
    ap.add_argument("--alpha_ce", type=float, default=0.25)
    ap.add_argument("--beta_rank", type=float, default=0.50)
    ap.add_argument("--alpha_anchor", type=float, default=0.15)
    ap.add_argument("--gamma_type", type=float, default=0.10)
    ap.add_argument("--keep_original_top_m", type=int, default=3)
    ap.add_argument("--enable_coverage_constraint", action="store_true")

    ap.add_argument("--api_key_file", type=str, default="openai_api_key.txt")
    ap.add_argument("--base_url", type=str, default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--enable_cache", action="store_true")
    ap.add_argument("--save_raw_context", action="store_true")

    args = ap.parse_args()

    if args.api_key_file and os.path.exists(args.api_key_file):
        os.environ["OPENAI_API_KEY"] = open(args.api_key_file, "r", encoding="utf-8-sig").read().strip()
    elif not os.environ.get("OPENAI_API_KEY"):
        raise FileNotFoundError("OPENAI_API_KEY not found. Provide --api_key_file or set OPENAI_API_KEY.")
    os.environ["OPENAI_BASE_URL"] = args.base_url.rstrip("/")

    dataset = load_json(args.data)
    if args.max_samples and args.max_samples > 0:
        dataset = dataset[:args.max_samples]

    corpus_index = {}
    if args.use_doc_local or args.doc_local_only:
        corpus_items = load_json(args.corpus)
        if not isinstance(corpus_items, list):
            raise ValueError("--corpus must be a JSON list of dict items.")
        corpus_index = build_corpus_image_index(corpus_items)
        print(f"[DOC-AWARE] corpus index keys: {len(corpus_index)}")

    rag = None
    if not args.doc_local_only:
        rag = HyperGraphRAG(working_dir=args.workdir, enable_llm_cache=args.enable_cache)

    reranker = None
    if not args.disable_rerank:
        reranker = load_cross_encoder(args.reranker_model, use_fp16=(not args.no_fp16), max_length=args.reranker_max_length)
    else:
        print("[ABLATION] cross-encoder disabled; using rank/anchor/type only.")

    outputs = []
    for idx, item in enumerate(tqdm(dataset, desc=args.method_name)):
        sample_id = str(item.get("id") or item.get("doc_id") or item.get("image_id") or idx)
        q, gt = get_question_answer(item)
        if not q:
            continue

        raw_context = ""
        all_sources = []
        local_sources = []
        merged_sources = []
        candidate_sources = []
        selected_sources = []
        error = ""

        try:
            if not args.doc_local_only:
                param = build_query_param(QueryParam, args.mode, args.retrieval_top_k)
                raw_context = await rag.aquery(q, param=param)
                all_sources = parse_sources_from_context(raw_context)

            if args.use_doc_local or args.doc_local_only:
                local_sources = get_doc_local_sources(
                    item=item,
                    sample_id=sample_id,
                    corpus_index=corpus_index,
                    max_chunks=args.local_max_chunks,
                    chunk_chars=args.local_chunk_chars,
                    overlap=args.local_chunk_overlap,
                )

            if args.doc_local_only:
                merged_sources = local_sources
            else:
                merged_sources = merge_doc_local_and_es_sources(
                    local_sources=local_sources,
                    es_sources=all_sources,
                    doc_local_first=args.doc_local_first,
                )

            candidate_sources = keep_top_candidates(merged_sources, args.recall_top_k)
            selected_sources = rerank_sources(
                question=q,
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

            knowledge = sources_to_knowledge(selected_sources)

        except Exception as e:
            error = str(e)
            traceback.print_exc()
            knowledge = f"Error: {error}"

        all_source_text = "\n".join([s.get("content", "") for s in all_sources])
        local_text = "\n".join([s.get("content", "") for s in local_sources])
        candidate_text = "\n".join([s.get("content", "") for s in candidate_sources])
        selected_text = "\n".join([s.get("content", "") for s in selected_sources])

        out = {
            "id": sample_id,
            "question": q,
            "golden_answers": gt if isinstance(gt, list) else [gt],
            "knowledge": knowledge,
            "context": [],
            "method": args.method_name,
            "es_source_count": len(all_sources),
            "local_source_count": len(local_sources),
            "merged_source_count": len(merged_sources),
            "candidate_source_count": len(candidate_sources),
            "selected_source_count": len(selected_sources),
            "gold_in_all_sources": loose_gold_hit(all_source_text, gt),
            "gold_in_local_sources": loose_gold_hit(local_text, gt),
            "gold_in_candidates": loose_gold_hit(candidate_text, gt),
            "gold_in_selected": loose_gold_hit(selected_text, gt),
            "selected_sources": [
                {
                    "selected_rank": i + 1,
                    "original_rank": s.get("rank"),
                    "source_id_in_context": s.get("source_id_in_context"),
                    "source_origin": s.get("source_origin"),
                    "content": s.get("content"),
                    "ce_score": s.get("ce_score"),
                    "final_score": s.get("final_score"),
                    "anchor_match_score": s.get("anchor_match_score"),
                    "answer_type_score": s.get("answer_type_score"),
                }
                for i, s in enumerate(selected_sources)
            ],
            "error": error,
        }
        if args.save_raw_context:
            out["raw_context"] = raw_context
        outputs.append(out)

    save_dir = os.path.join(args.out_dir, args.method_name, args.data_source)
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, "test_knowledge.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)

    print(f"[SAVED] {out_path}  (n={len(outputs)})")


if __name__ == "__main__":
    asyncio.run(main())



# 消融实验
# Original ES-RAG


# ES-RAG + PCHR，不加当前图片 OCR


# DocAware no-rerank，ES-RAG + 当前图片 OCR 证据注入本身是否有效


# DocAware-PCHR，最终方法



# TAT-DQA
