# ES-RAG

Evidence selection for financial document question answering, built on
[HyperGraphRAG](https://github.com/HKUDS/HyperGraphRAG).

ES-RAG assumes the user identifies the target document or image. **DocAware**
adds local source passages to graph retrieval results. **PCHR** ranks candidates
using rank prior, cross-encoder relevance, anchor matching and answer-type
compatibility. Adding local passages is not a hard document filter.

## Setup

Use Python 3.10 in a fresh virtual environment. Run all commands from this directory.
Install a PyTorch build compatible with your hardware, then run:

```sh
python -m pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in your environment. The default endpoint is
`https://api.openai.com/v1`; set `OPENAI_BASE_URL` to override it.
Use the same endpoint for construction and retrieval. Check that your provider
supports GPT-4o-mini and text-embedding-3-small. **Construction, retrieval,
generation and optional judging can send document text to the provider and incur
charges.** Use only authorized documents. Do not commit credentials.

Download [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)
with its tokenizer into `models/bge-reranker-v2-m3/`. The optional image encoder
uses `openai/clip-vit-base-patch32`. Models, datasets, indexes, images and
experimental outputs are not distributed here.

## 1. Prepare data and build an index

Choose **one** path. Use a fresh index directory for each corpus. The following
commands use the same local names for convenience; do not mix two datasets.

### TAT-DQA

Obtain the original documents and development annotations from the dataset
authors. Use `--docs_dir` and `--qa_json` if the raw layout differs.
The sample size and seed are configurable, not a claim about published scores.

```sh
python scripts/convert_tatdqa_300.py --root dataset/TAT-DQA --split dev --sample_size 300 --seed 42 --output data/demo
python script_construct_tatdqa_cost.py --dataset_root data --data_source demo --corpus_file corpus.json --workdir expr/demo
```

Optional OCR: install PaddleOCR 2.x and a compatible PaddlePaddle runtime
separately. Run the following **before** indexing. For this variant use
`--corpus_file corpus_ocr.json` and use both OCR filenames in step 2.

```sh
python build_ocr_tatdqa.py --data data/demo/data.json --image_dir data/demo/images --out data/demo/ocr_results.json --merged_data_out data/demo/data_ocr.json --corpus_out data/demo/corpus_ocr.json
```

### Sujet-Finance-QA or a prepared image corpus

Prepare UTF-8 JSON arrays in `data/demo/`. Use consistent identifiers and
image paths shared by the question and its source. The following is a synthetic
schema example, not benchmark data. Keep reference answers out of the corpus.

`corpus.json`:
```json
[{"id":"page1","doc_id":"page1","image_path":"page1.jpg","content":"Invoice number: AB123."}]
```
`data.json`:
```json
[{"id":"page1","doc_id":"page1","image_path":"page1.jpg","question":"What is the invoice number?","answer":"AB123","golden_answers":["AB123"]}]
```

```sh
python construct_sujet_index_from_corpus.py --corpus data/demo/corpus.json --workdir expr/demo
```

## 2. Retrieve and rerank

```sh
python evaluation/script_es_hg_rag_docaware_pchr_knowledge.py --workdir expr/demo --data data/demo/data.json --corpus data/demo/corpus.json --use_doc_local --method_name ES-HG-RAG-DocAware-PCHR --data_source demo --retrieval_top_k 30 --recall_top_k 40 --final_top_k 12 --reranker_model models/bge-reranker-v2-m3 --reranker_max_length 1024 --no_fp16 --alpha_ce 0.25 --beta_rank 0.50 --alpha_anchor 0.15 --gamma_type 0.10 --keep_original_top_m 3 --enable_coverage_constraint
```

Start with `--max_samples 1` to check source alignment and inspect
`results/ES-HG-RAG-DocAware-PCHR/demo/test_knowledge.json` before scaling up.
The root module `script_es_rag_docaware_pchr.py` supplies the ranking helpers.
Omit `--use_doc_local` to disable local completion or pass `--disable_rerank`
to skip reranking. Use distinct method names for ablations.

## 3. Generate answers

Keep the **ES-HG-RAG** prefix: the generation script uses it to choose the
ES-specific branch. Reuse exactly the method and data source from step 2.
Repeated runs can replace the default prediction file.

```sh
python evaluation/get_generation.py --methods ES-HG-RAG-DocAware-PCHR --data_sources demo --provider openai --model gpt-4o-mini
```

## 4. Evaluate

Offline: the wrapper uses the original answer extraction, normalized EM, token
F1, ANLS and refusal detector. Scores are percentages; refusals are counts.
String normalization removes ASCII punctuation, including numeric signs and
decimal points. It does not establish financial correctness.

```sh
python evaluation/score_answers.py results/ES-HG-RAG-DocAware-PCHR/demo/test_generation.json
```

Optional online judge for evidence sufficiency and faithfulness:

```sh
python evaluation/evaluate_anls_faithfulness_esuff.py --method ES-HG-RAG-DocAware-PCHR --data_source demo --judge_model gpt-4o-mini --input_file results/ES-HG-RAG-DocAware-PCHR/demo/test_generation.json
```

The original judge reads `knowledge`, which can differ from the final visible
generation context. A justified refusal may be faithful. Report coverage alongside
faithfulness and audit source identity separately. This is the original project
workflow, not the separate cached revision audit.

## License and attribution

See [LICENSE](LICENSE) for the inherited MIT notice. Please credit the upstream
HyperGraphRAG project. Dataset and model licenses are separate. Only the local
graph storage workflow is supported by this distribution.
