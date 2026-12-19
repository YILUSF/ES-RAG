import os
import json
import time
import argparse
import random
from pathlib import Path
from openai import AsyncOpenAI

from hypergraphrag import HyperGraphRAG


CONSTRUCT_USAGE = {
    "llm_calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
}

CONSTRUCT_CLIENT = None
CONSTRUCT_MODEL = None


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clean_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text).replace("\r", "\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines).strip()


def count_tokens(text: str, model_name: str = "gpt-4o-mini") -> int:
    """
    用 tiktoken 粗略统计 token。
    如果环境里没有 tiktoken，就用字符数 / 4 近似。
    """
    if not text:
        return 0

    try:
        import tiktoken
        try:
            enc = tiktoken.encoding_for_model(model_name)
        except Exception:
            enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


def count_messages_tokens(messages, model_name: str = "gpt-4o-mini") -> int:
    text_parts = []
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, str):
            text_parts.append(content)
        else:
            text_parts.append(str(content))
    return count_tokens("\n".join(text_parts), model_name)


async def counted_llm_complete(
    prompt,
    system_prompt=None,
    history_messages=None,
    **kwargs
):
    """
    用来替换 HyperGraphRAG 默认的 llm_model_func。
    作用：
    1. 正常调用模型完成 construction 阶段的实体/关系抽取；
    2. 记录 construction 阶段消耗的 token。
    """
    global CONSTRUCT_CLIENT, CONSTRUCT_MODEL, CONSTRUCT_USAGE

    messages = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if history_messages:
        messages.extend(history_messages)

    messages.append({"role": "user", "content": prompt})

    request = {
        "model": CONSTRUCT_MODEL,
        "messages": messages,
        "temperature": 0.0,
    }

    max_tokens = kwargs.get("max_tokens", None)
    if max_tokens is not None:
        request["max_tokens"] = max_tokens

    response = await CONSTRUCT_CLIENT.chat.completions.create(**request)

    content = response.choices[0].message.content or ""

    usage = getattr(response, "usage", None)
    if usage is not None:
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        total_tokens = getattr(usage, "total_tokens", 0) or 0
    else:
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

    # 如果中转平台没有返回 usage，就用本地 token 估算
    if total_tokens == 0:
        prompt_tokens = count_messages_tokens(messages, CONSTRUCT_MODEL)
        completion_tokens = count_tokens(content, CONSTRUCT_MODEL)
        total_tokens = prompt_tokens + completion_tokens

    CONSTRUCT_USAGE["llm_calls"] += 1
    CONSTRUCT_USAGE["prompt_tokens"] += prompt_tokens
    CONSTRUCT_USAGE["completion_tokens"] += completion_tokens
    CONSTRUCT_USAGE["total_tokens"] += total_tokens

    return content


def build_documents_from_corpus(corpus):
    docs = []

    if not isinstance(corpus, list):
        raise ValueError("corpus.json 应该是 list[dict] 格式。")

    for i, item in enumerate(corpus):
        if not isinstance(item, dict):
            continue

        doc_id = item.get("doc_id", f"doc_{i}")
        source_pdf = item.get("source_pdf", "")
        image_path = item.get("image_path", "")
        content = clean_text(item.get("content", ""))

        if not content:
            continue

        doc_text = (
            f"Document ID: {doc_id}\n"
            f"Source PDF: {source_pdf}\n"
            f"Image Path: {image_path}\n\n"
            f"{content}"
        )

        docs.append(doc_text)

    docs = list(dict.fromkeys(docs))
    return docs


def main():
    global CONSTRUCT_CLIENT, CONSTRUCT_MODEL

    parser = argparse.ArgumentParser()
    parser.add_argument("--max_docs", type=int, default=0)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--dataset_root", type=str, default="mini_dataset")
    parser.add_argument("--data_source", type=str, default="TAT-DQA_300")
    parser.add_argument("--corpus_file", type=str, default="corpus.json")
    parser.add_argument("--workdir", type=str, default="")

    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--base_url", type=str, default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))

    # 按你之前论文里用的价格传
    parser.add_argument("--input_price_per_1m", type=float, default=0.15)
    parser.add_argument("--output_price_per_1m", type=float, default=0.60)

    # 如果暂时不想算 embedding 成本，就保持 0
    parser.add_argument("--embedding_price_per_1m", type=float, default=0.0)

    args = parser.parse_args()

    if os.getenv("OPENAI_API_KEY"):
        pass
    elif os.path.exists("openai_api_key.txt"):
        os.environ["OPENAI_API_KEY"] = open(
            "openai_api_key.txt", "r", encoding="utf-8"
        ).read().strip()
    else:
        raise FileNotFoundError("找不到 openai_api_key.txt")

    os.environ["OPENAI_BASE_URL"] = args.base_url

    CONSTRUCT_MODEL = args.model
    CONSTRUCT_CLIENT = AsyncOpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=args.base_url,
    )

    dataset_dir = Path(args.dataset_root) / args.data_source
    corpus_path = dataset_dir / args.corpus_file

    if not corpus_path.exists():
        raise FileNotFoundError(f"找不到 corpus 文件: {corpus_path}")

    workdir = args.workdir.strip() or f"expr/{args.data_source}_construct_cost"
    Path(workdir).mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"[INFO] dataset_dir = {dataset_dir}")
    print(f"[INFO] corpus_path = {corpus_path}")
    print(f"[INFO] workdir     = {workdir}")
    print(f"[INFO] base_url    = {args.base_url}")
    print(f"[INFO] model       = {args.model}")
    print("=" * 80)

    corpus = load_json(corpus_path)
    documents = build_documents_from_corpus(corpus)

    if not documents:
        raise ValueError("没有从 corpus.json 中抽取到有效 content。")
    full_num_documents = len(documents)

    # 先统计完整语料 token，用于后续估算全量成本
    full_corpus_tokens = sum(count_tokens(doc, args.model) for doc in documents)

    # 只抽样跑测试
    if args.max_docs and args.max_docs > 0 and args.max_docs < len(documents):
        random.seed(args.sample_seed)
        documents = random.sample(documents, args.max_docs)
        print(f"[INFO] 使用抽样测试: {len(documents)} / {full_num_documents} documents")
    corpus_tokens = sum(count_tokens(doc, args.model) for doc in documents)

    print(f"[INFO] 待插入文档数: {len(documents)}")
    print(f"[INFO] corpus_tokens ≈ {corpus_tokens}")
    print("[INFO] 第一条文档预览:")
    print("-" * 80)
    print(documents[0][:1200])
    print("-" * 80)

    # 注意：enable_llm_cache=False 是为了真实统计 construction 阶段调用。
    # 如果打开 cache，重复跑时 token 可能变成 0 或明显偏低。
    rag = HyperGraphRAG(
        working_dir=workdir,
        llm_model_func=counted_llm_complete,
        llm_model_name=args.model,
        tiktoken_model_name=args.model,
        enable_llm_cache=False,
    )

    start_time = time.time()
    rag.insert(documents)
    construction_time_sec = time.time() - start_time

    prompt_tokens = CONSTRUCT_USAGE["prompt_tokens"]
    completion_tokens = CONSTRUCT_USAGE["completion_tokens"]
    total_llm_tokens = CONSTRUCT_USAGE["total_tokens"]

    llm_cost_usd = (
        prompt_tokens * args.input_price_per_1m / 1_000_000
        + completion_tokens * args.output_price_per_1m / 1_000_000
    )

    # embedding 成本这里只做粗略估算：
    # 先用 corpus_tokens 作为 embedding token 的近似值。
    # 如果你不想算 embedding，就把 embedding_price_per_1m 设为 0。
    embedding_tokens_est = corpus_tokens
    embedding_cost_est_usd = embedding_tokens_est * args.embedding_price_per_1m / 1_000_000

    total_cost_est_usd = llm_cost_usd + embedding_cost_est_usd

    token_10k_units = corpus_tokens / 10_000 if corpus_tokens > 0 else 1

    tp10kt_sec = construction_time_sec / token_10k_units
    cp10kt_est_usd = total_cost_est_usd / token_10k_units
    scale_factor = full_corpus_tokens / corpus_tokens if corpus_tokens > 0 else 1

    estimated_full_time_sec = construction_time_sec * scale_factor
    estimated_full_cost_usd = total_cost_est_usd * scale_factor

    stats = {
        "full_num_documents": full_num_documents,
        "sample_num_documents": len(documents),
        "full_corpus_tokens_est": full_corpus_tokens,
        "sample_corpus_tokens_est": corpus_tokens,
        "scale_factor": scale_factor,
        "estimated_full_time_sec": estimated_full_time_sec,
        "estimated_full_cost_usd": estimated_full_cost_usd,
        "model": args.model,
        "base_url": args.base_url,
        "data_source": args.data_source,
        "workdir": workdir,

        "num_documents": len(documents),
        "corpus_tokens_est": corpus_tokens,

        "construction_time_sec": construction_time_sec,
        "tp10kt_sec": tp10kt_sec,

        "llm_calls": CONSTRUCT_USAGE["llm_calls"],
        "llm_prompt_tokens": prompt_tokens,
        "llm_completion_tokens": completion_tokens,
        "llm_total_tokens": total_llm_tokens,

        "input_price_per_1m": args.input_price_per_1m,
        "output_price_per_1m": args.output_price_per_1m,
        "embedding_price_per_1m": args.embedding_price_per_1m,

        "llm_cost_usd": llm_cost_usd,
        "embedding_tokens_est": embedding_tokens_est,
        "embedding_cost_est_usd": embedding_cost_est_usd,
        "total_cost_est_usd": total_cost_est_usd,
        "cp10kt_est_usd": cp10kt_est_usd,
    }

    stats_path = Path(workdir) / "construction_cost_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=4, ensure_ascii=False)

    print("=" * 80)
    print(f"[DONE] 索引构建完成，保存位置: {workdir}")
    print(f"[DONE] construction stats saved to: {stats_path}")
    print("-" * 80)
    print(f"Construction time: {construction_time_sec:.4f} s")
    print(f"Corpus tokens    : {corpus_tokens}")
    print(f"TP10kT           : {tp10kt_sec:.4f} s")
    print(f"LLM prompt tokens: {prompt_tokens}")
    print(f"LLM output tokens: {completion_tokens}")
    print(f"Total cost est.  : ${total_cost_est_usd:.6f}")
    print(f"CP10kT est.      : ${cp10kt_est_usd:.6f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
