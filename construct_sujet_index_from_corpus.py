#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
construct_sujet_index_from_corpus.py

Build a HyperGraphRAG index from a corpus JSON:
[
  {"doc_id": "...", "image_path": "...", "content": "..."},
  ...
]

Examples:
python construct_sujet_index_from_corpus.py --corpus mini_dataset/Sujet-Finance-QA_500/corpus_text_300.json --workdir expr/sujet_text_300 --base_url https://api.openai.com/v1
python construct_sujet_index_from_corpus.py --corpus mini_dataset/Sujet-Finance-QA_500/corpus_ocr_append_300.json --workdir expr/sujet_ocr_append_300 --base_url https://api.openai.com/v1
"""

import argparse
import asyncio
import json
import os
import shutil
from pathlib import Path


def clean_text(text: str) -> str:
    text = str(text or "").replace("\r", "\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines).strip()


def make_doc_text(item: dict, include_header: bool = True) -> str:
    content = clean_text(item.get("content", ""))
    if not include_header:
        return content
    doc_id = item.get("doc_id") or item.get("id") or ""
    image_path = item.get("image_path") or ""
    header = f"[DOC_ID] {doc_id}\n[IMAGE_PATH] {image_path}".strip()
    return (header + "\n\n" + content).strip()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--base_url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--api_key_file", default="openai_api_key.txt")
    ap.add_argument("--batch_size", type=int, default=20)
    ap.add_argument("--max_docs", type=int, default=0)
    ap.add_argument("--force_clear", action="store_true")
    ap.add_argument("--no_header", action="store_true", help="Do not prepend DOC_ID/IMAGE_PATH into document content.")
    args = ap.parse_args()

    if os.path.exists(args.api_key_file):
        os.environ["OPENAI_API_KEY"] = open(args.api_key_file, "r", encoding="utf-8-sig").read().strip()
    elif not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not found. Provide --api_key_file or set environment variable.")

    os.environ["OPENAI_BASE_URL"] = args.base_url.rstrip("/")
    print("BASE_URL used:", os.environ["OPENAI_BASE_URL"])

    if args.force_clear and os.path.exists(args.workdir):
        print("Removing existing workdir:", args.workdir)
        shutil.rmtree(args.workdir)

    from hypergraphrag import HyperGraphRAG

    corpus = json.load(open(args.corpus, "r", encoding="utf-8"))
    if args.max_docs and args.max_docs > 0:
        corpus = corpus[:args.max_docs]

    docs = [make_doc_text(x, include_header=not args.no_header) for x in corpus]
    docs = [x for x in docs if x.strip()]

    print(f"Corpus: {args.corpus}")
    print(f"Docs: {len(docs)}")
    print(f"Workdir: {args.workdir}")
    print(f"Batch size: {args.batch_size}")

    rag = HyperGraphRAG(working_dir=args.workdir, enable_llm_cache=True)

    for start in range(0, len(docs), args.batch_size):
        batch = docs[start:start + args.batch_size]
        print(f"Indexing {start + 1}-{start + len(batch)} / {len(docs)}")
        await rag.ainsert(batch)

    print("Done. Index saved to:", args.workdir)


if __name__ == "__main__":
    asyncio.run(main())



# 构建 OCR-augmented 索引





# 构建 text-only 索引




# 构建 OCR-only 索引
