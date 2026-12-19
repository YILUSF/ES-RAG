import json
import os
from tqdm import tqdm
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import re
import csv
import io
import time

parser = argparse.ArgumentParser()
parser.add_argument('--data_sources', default='hypertension')
parser.add_argument('--methods', default='StandardRAG')

# 新增：模型提供商与模型名
parser.add_argument('--provider', default='openai', choices=['openai', 'qwen', 'deepseek'])
parser.add_argument('--model', default='gpt-4o-mini')

# 新增：可选手动覆盖 base_url / api_key
parser.add_argument('--base_url', default=None)
parser.add_argument('--api_key', default=None)
parser.add_argument('--limit', type=int, default=0)
parser.add_argument('--input_price_per_1m', type=float, default=0.15)
parser.add_argument('--output_price_per_1m', type=float, default=0.60)

args = parser.parse_args()

methods = args.methods.split(',')
data_sources = args.data_sources.split(',')

def is_es_method(method: str) -> bool:
    return method.startswith("ES-HG-RAG")

# =========================
# Provider Config
# =========================
def resolve_provider_config(provider: str, model: str, api_key_arg=None, base_url_arg=None):
    """
    返回 (api_key, base_url, model_name)
    """
    if provider == "openai":
        api_key = api_key_arg or os.environ.get("OPENAI_API_KEY")
        if not api_key and os.path.exists("openai_api_key.txt"):
            api_key = open("openai_api_key.txt").read().strip()
        base_url = base_url_arg or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        model_name = model

    elif provider == "qwen":
        # 你可以把 Qwen 的 key 放在环境变量 QWEN_API_KEY
        # 或者直接沿用 apiyi 中转 key（如果你自己就是用 apiyi 统一中转）
        api_key = api_key_arg or os.environ.get("QWEN_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key and os.path.exists("openai_api_key.txt"):
            api_key = open("openai_api_key.txt").read().strip()

        # 如果你用阿里云百炼官方兼容接口，请把 base_url 改成你自己的 DashScope 兼容地址
        # 如果你仍用 apiyi 统一转发，也可以继续走 apiyi
        base_url = base_url_arg or os.environ.get("QWEN_BASE_URL") or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        model_name = model

    elif provider == "deepseek":
        api_key = api_key_arg or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key and os.path.exists("openai_api_key.txt"):
            api_key = open("openai_api_key.txt").read().strip()

        # 改这里：优先允许走统一代理 / apiyi
        base_url = (
            base_url_arg
            or os.environ.get("DEEPSEEK_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.deepseek.com/v1"
        )
        model_name = model

    else:
        raise ValueError(f"Unsupported provider: {provider}")

    if not api_key:
        raise ValueError(f"Missing API key for provider={provider}")

    return api_key, base_url, model_name


API_KEY, BASE_URL, MODEL_NAME = resolve_provider_config(
    args.provider,
    args.model,
    api_key_arg=args.api_key,
    base_url_arg=args.base_url,
)

print(f"[DEBUG] provider={args.provider}")
print(f"[DEBUG] model={MODEL_NAME}")
print(f"[DEBUG] base_url={BASE_URL}")

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
)


def get_usage(resp):
    usage = getattr(resp, "usage", None)
    if usage is None:
        return 0, 0, 0

    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
    total_tokens = getattr(usage, "total_tokens", 0) or 0

    return prompt_tokens, completion_tokens, total_tokens


def extract_sources_only(knowledge: str) -> str:
    if not knowledge:
        return ""
    marker = "-----Sources-----"
    if marker not in knowledge:
        return knowledge
    return marker + knowledge.split(marker, 1)[1]


def extract_sources_csv(knowledge: str) -> str:
    sources_text = extract_sources_only(knowledge)
    m = re.search(r"```csv\s*(.*?)\s*```", sources_text, flags=re.S)
    if m:
        return m.group(1).strip()
    return sources_text.strip()

def extract_sources_csv(knowledge: str) -> str:
    sources_text = extract_sources_only(knowledge)
    m = re.search(r"```csv\s*(.*?)\s*```", sources_text, flags=re.S)
    if m:
        return m.group(1).strip()
    return sources_text.strip()


def parse_multiline_sources(knowledge: str):
    """
    Parse Sources section with multi-line Markdown content.

    Your Sources are not standard one-line CSV rows.
    Each source starts with:
        id,    content

    The content may contain multiple Markdown lines.
    Therefore, using csv.reader will truncate or break the source content.
    """
    sources_csv = extract_sources_csv(knowledge)

    if not sources_csv:
        return [], "id,\tcontent"

    lines = sources_csv.splitlines()
    if not lines:
        return [], "id,\tcontent"

    header = lines[0].strip()
    body = "\n".join(lines[1:]).strip()

    # A new source starts when a line begins with: number + comma
    # Example:
    # 15,    **Document Type:**
    pattern = re.compile(
        r"(?m)^(\d+),\s*\t?(.*?)(?=^\d+,\s*\t?|\Z)",
        flags=re.S
    )

    sources = []
    for m in pattern.finditer(body):
        sid = m.group(1).strip()
        content = m.group(2).strip()
        sources.append((sid, content))

    return sources, header


def expand_selected_source_ids(knowledge: str, selected_ids: list[str], window: int = 2) -> list[str]:
    """
    Expand selected source ids with neighboring source chunks.
    Example: selected id 15 -> keep 13,14,15,16,17 when window=2.
    """
    sources, _ = parse_multiline_sources(knowledge)

    if not sources:
        return selected_ids

    source_ids = [sid for sid, _ in sources]
    selected_set = {str(x).strip() for x in selected_ids if str(x).strip()}

    expanded = set()

    for sid in selected_set:
        if sid not in source_ids:
            continue

        idx = source_ids.index(sid)
        left = max(0, idx - window)
        right = min(len(source_ids), idx + window + 1)

        for x in source_ids[left:right]:
            expanded.add(x)

    if not expanded:
        return selected_ids

    # Keep original source order
    return [sid for sid in source_ids if sid in expanded]


def keep_selected_source_ids(knowledge: str, selected_ids: list[str]) -> str:
    """
    Keep selected source chunks without breaking multi-line Markdown content.
    """
    sources, header = parse_multiline_sources(knowledge)

    if not sources:
        return extract_sources_only(knowledge)

    selected_set = {str(x).strip() for x in selected_ids if str(x).strip()}

    kept = []
    for sid, content in sources:
        if sid in selected_set:
            kept.append((sid, content))

    if not kept:
        return extract_sources_only(knowledge)

    rows = [header]
    for sid, content in kept:
        rows.append(f"{sid},\t{content}")

    return "-----Sources-----\n```csv\n" + "\n".join(rows).strip() + "\n```"


def build_source_selector_prompt(question: str, knowledge: str) -> str:
    sources_only = extract_sources_only(knowledge)
    return f"""You are a source selector for document question answering.

Your task is to select the Source ids that are most likely to directly contain the answer.

Rules:
1. Use only the Sources section below.
2. Select at most 5 source ids.
3. Prefer sources that directly contain the requested answer value, such as a date, date range, company name, amount, identifier, percentage, or account item.
4. Do NOT select generic sources that only describe document type, title, section name, or metadata unless they also contain the requested value.
5. If several nearby sources may jointly support the answer, select all relevant ids.
6. If no source contains answer-bearing information, return an empty list.
7. Return JSON only.

Output format:
{{"ids": ["1", "3"]}}

---Sources---
{sources_only}

---Question---
{question}
"""


# =========================
# Prompt Builder
# =========================
def build_prompt(method: str, question: str, knowledge: str) -> str:
    base = f"""---Role---

You are a careful information extraction assistant.

---Knowledge---

{knowledge}

---Task---

Answer the question using ONLY the evidence in the Knowledge.


Important rules:
1. Focus on extracting the exact final answer, not explaining.
2. Prefer the exact value from the Sources section.
3. If the selected Sources contain a directly relevant value, date, amount, name, identifier, percentage, or account item, provide the best supported answer.
4. Do NOT output <answer>Not enough evidence</answer> only because multiple values appear.
5. Do NOT mention multiple candidates.
6. Do NOT say "Based on the provided sources" or similar filler phrases.
7. Do NOT add background explanation.
8. Only output <answer>Not enough evidence</answer> when the selected Sources are empty or completely unrelated to the question.
9. Your final answer must be SHORT and match the wording style of the target answer as much as possible.


Output format:
<think>
Brief reasoning.
</think>
<answer>
One short final answer sentence only.
</answer>

---Examples---

Q: What is the customer number mentioned in the invoice?
A:
<answer>The customer number is 153634959.</answer>

Q: What is the document number and date of the Order for Supplies or Services?
A:
<answer>The document number is N00189-97-D-0086, dated November 24, 1997.</answer>

---Question---

{question}
"""

    if not is_es_method(method):
        return base

    es_rules = """
---Evidence Constraint (S)---

You MUST answer using ONLY information from the Sources section in the Knowledge.

Additional rules for ES-HG-RAG:
1. Use Sources as the primary evidence for field values such as customer number, invoice number, document number, date, and amount.
2. Do not rely on Entities or Relationships when their wording conflicts with Sources.
3. After </answer>, output ONE extra line in this exact format:
CITATIONS: [id1,id2,...]
- The ids MUST be copied from the Sources CSV "id" column.
- If the answer is "Not enough evidence", output: CITATIONS: []
- Do NOT invent ids.
"""
    return base + "\n" + es_rules.strip() + "\n"



# =========================
# Generation
# =========================
def generate_response(method: str, d: dict):
    global client
    if "client" not in globals() or client is None:
        client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    try:
        selected_ids = []
        knowledge_for_generation = d["knowledge"]

        selector_time_sec = 0.0
        selector_prompt_tokens = 0
        selector_completion_tokens = 0
        selector_total_tokens = 0

        answer_time_sec = 0.0
        answer_prompt_tokens = 0
        answer_completion_tokens = 0
        answer_total_tokens = 0

        query_start = time.time()

        # =========================
        # Step 1: ES-HG-RAG 先选 source
        # =========================
        if is_es_method(method):
            selector_prompt = build_source_selector_prompt(d["question"], d["knowledge"])

            selector_start = time.time()
            selector_resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": selector_prompt}],
                temperature=0.0,
            )
            selector_time_sec = time.time() - selector_start

            (
                selector_prompt_tokens,
                selector_completion_tokens,
                selector_total_tokens,
            ) = get_usage(selector_resp)

            selector_text = selector_resp.choices[0].message.content.strip()
            d["selector_text"] = selector_text

            try:
                parsed = json.loads(selector_text)
                selected_ids = parsed.get("ids", [])
                if not isinstance(selected_ids, list):
                    selected_ids = []
                selected_ids = [str(x).strip() for x in selected_ids]
            except Exception:
                selected_ids = []

            # 有选中就只保留这些 source；没选中就退回所有 Sources
            if selected_ids:
                expanded_ids = expand_selected_source_ids(d["knowledge"], selected_ids, window=2)
                knowledge_for_generation = keep_selected_source_ids(d["knowledge"], expanded_ids)

                d["selected_source_ids_raw"] = selected_ids
                d["selected_source_ids"] = expanded_ids
            else:
                knowledge_for_generation = extract_sources_only(d["knowledge"])
                d["selected_source_ids_raw"] = []
                d["selected_source_ids"] = []
        else:
            knowledge_for_generation = d["knowledge"]

        # =========================
        # Step 2: 基于缩小后的 evidence 正式回答
        # =========================
        prompt = build_prompt(method, d["question"], knowledge_for_generation)

        d["prompt"] = prompt
        d["knowledge_for_generation"] = knowledge_for_generation

        answer_start = time.time()
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        answer_time_sec = time.time() - answer_start

        (
            answer_prompt_tokens,
            answer_completion_tokens,
            answer_total_tokens,
        ) = get_usage(response)

        query_time_sec = time.time() - query_start

        d["generation"] = response.choices[0].message.content

        # =========================
        # Time / token statistics
        # =========================
        d["query_time_sec"] = query_time_sec
        d["selector_time_sec"] = selector_time_sec
        d["answer_time_sec"] = answer_time_sec

        d["selector_prompt_tokens"] = selector_prompt_tokens
        d["selector_completion_tokens"] = selector_completion_tokens
        d["selector_total_tokens"] = selector_total_tokens

        d["answer_prompt_tokens"] = answer_prompt_tokens
        d["answer_completion_tokens"] = answer_completion_tokens
        d["answer_total_tokens"] = answer_total_tokens

        d["total_prompt_tokens"] = selector_prompt_tokens + answer_prompt_tokens
        d["total_completion_tokens"] = selector_completion_tokens + answer_completion_tokens
        d["total_tokens"] = selector_total_tokens + answer_total_tokens

    except Exception as e:
        d["generation"] = f"[ERROR] {type(e).__name__}: {str(e)}"

    return d


# =========================
# Pipeline
# =========================
def process_method(method):
    for data_source in data_sources:
        print(f"[DEBUG] {method} {data_source}")
        data_dir = f"results/{method}/{data_source}/test_knowledge.json"
        with open(data_dir, encoding="utf-8") as f:
            data = json.load(f)

        if args.limit and args.limit > 0:
            data = data[:args.limit]

        results = []

        # reasoning 模型成本高、速度慢，建议小并发
        if args.provider == "deepseek" and "reasoner" in MODEL_NAME:
            max_workers = 4
        elif is_es_method(method):
            max_workers = 8
        else:
            max_workers = 32

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(generate_response, method, d) for d in data]
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"{method}"):
                results.append(future.result())
        
        save_dir = f"results/{method}/{data_source}/test_generation.json"
        os.makedirs(os.path.dirname(save_dir), exist_ok=True)

        # 1. 保存默认 test_generation.json
        # 注意：这个文件会被最后一次运行覆盖，用于后续评估脚本读取。
        with open(save_dir, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, ensure_ascii=False)

        # 2. 保存带模型名的 generation 文件，避免 GPT 和 Qwen 互相覆盖
        safe_model = MODEL_NAME.replace("/", "_").replace(":", "_")
        run_tag = f"{args.provider}_{safe_model}"

        model_generation_path = f"results/{method}/{data_source}/test_generation_{run_tag}.json"
        with open(model_generation_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, ensure_ascii=False)

        # 3. 汇总时间和 token 统计
        num_samples = len(results)

        if num_samples == 0:
            raise RuntimeError(f"No generation results for {method} on {data_source}")

        avg_query_time_sec = sum(d.get("query_time_sec", 0.0) for d in results) / num_samples
        avg_selector_time_sec = sum(d.get("selector_time_sec", 0.0) for d in results) / num_samples
        avg_answer_time_sec = sum(d.get("answer_time_sec", 0.0) for d in results) / num_samples

        avg_prompt_tokens = sum(d.get("total_prompt_tokens", 0) for d in results) / num_samples
        avg_completion_tokens = sum(d.get("total_completion_tokens", 0) for d in results) / num_samples
        avg_total_tokens = sum(d.get("total_tokens", 0) for d in results) / num_samples

        sum_prompt_tokens = sum(d.get("total_prompt_tokens", 0) for d in results)
        sum_completion_tokens = sum(d.get("total_completion_tokens", 0) for d in results)
        sum_total_tokens = sum(d.get("total_tokens", 0) for d in results)

        cpq_usd = (
            avg_prompt_tokens * args.input_price_per_1m / 1_000_000
            + avg_completion_tokens * args.output_price_per_1m / 1_000_000
        )

        total_cost_usd = (
            sum_prompt_tokens * args.input_price_per_1m / 1_000_000
            + sum_completion_tokens * args.output_price_per_1m / 1_000_000
        )

        stats = {
            "provider": args.provider,
            "model": MODEL_NAME,
            "base_url": BASE_URL,
            "method": method,
            "data_source": data_source,
            "num_samples": num_samples,

            "avg_query_time_sec": avg_query_time_sec,
            "avg_selector_time_sec": avg_selector_time_sec,
            "avg_answer_time_sec": avg_answer_time_sec,

            "avg_prompt_tokens": avg_prompt_tokens,
            "avg_completion_tokens": avg_completion_tokens,
            "avg_total_tokens": avg_total_tokens,

            "sum_prompt_tokens": sum_prompt_tokens,
            "sum_completion_tokens": sum_completion_tokens,
            "sum_total_tokens": sum_total_tokens,

            "input_price_per_1m": args.input_price_per_1m,
            "output_price_per_1m": args.output_price_per_1m,

            "cpq_usd": cpq_usd,
            "total_cost_usd": total_cost_usd,
        }

        # 4. 保存带模型名的 stats 文件
        stats_path = f"results/{method}/{data_source}/generation_time_token_stats_{run_tag}.json"
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=4, ensure_ascii=False)

        print(f"[{method}] Results saved to {save_dir}")
        print(f"[{method}] Model-specific results saved to {model_generation_path}")
        print(f"[{method}] Time/token stats saved to {stats_path}")
        print(f"[{method}] Avg query time: {avg_query_time_sec:.4f}s")
        print(f"[{method}] Avg total tokens: {avg_total_tokens:.2f}")
        print(f"[{method}] CPQ: ${cpq_usd:.6f}")

def main():
    for method in methods:
        print(f"[DEBUG] Processing method: {method}")
        process_method(method)

if __name__ == "__main__":
    main()

# TAT-DQA_300














































# 消融实验








# 测试


# GPT4o-mini

# Qwen3.5-Flash




# 消融实验

# Original ES-RAG


# ES-RAG + PCHR，不加当前图片 OCR


# DocAware no-rerank，ES-RAG + 当前图片 OCR 证据注入本身是否有效


# DocAware-PCHR，最终方法


# Adaptive OCR
