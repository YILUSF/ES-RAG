import os
import json
import argparse
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

import Levenshtein
from tqdm import tqdm
from openai import OpenAI


# =========================
# 自动定位项目根目录
# 当前脚本位置假定为：
# HyperGraphRAG-new/evaluation/evaluate_anls_faithfulness_esuff.py
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# =========================
# 基础读写
# =========================
def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, obj: Any):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# =========================
# 从 generation 中抽取最终答案
# =========================
def extract_answer(generation: str) -> str:
    if not generation:
        return ""
    generation = str(generation)

    # 优先抽 <answer>...</answer>
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", generation, flags=re.S | re.I)
    if m:
        return m.group(1).strip()

    # 兜底：如果没有标签，就直接用整个 generation
    return generation.strip()


# =========================
# 文本归一化
# =========================
def normalize_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def is_not_enough_answer(text: str) -> bool:
    t = normalize_text(text)
    candidates = {
        "not enough evidence",
        "insufficient evidence",
        "the answer is unclear from the provided sources",
        "unclear from the provided sources",
    }
    return t in candidates


# =========================
# ANLS
# =========================
def calc_anls_one(gt: str, pred: str, threshold: float = 0.5) -> float:
    gt = normalize_text(gt)
    pred = normalize_text(pred)

    if not gt or not pred:
        return 0.0

    dist = Levenshtein.distance(pred, gt)
    length = max(len(pred), len(gt))
    if length == 0:
        return 0.0

    score = 1.0 - (dist / length)
    return score if score >= threshold else 0.0


def calc_anls(gold_answers: List[str], pred: str, threshold: float = 0.5) -> float:
    if not isinstance(gold_answers, list):
        gold_answers = [gold_answers] if gold_answers else []
    if not gold_answers:
        return 0.0
    return max(calc_anls_one(gt, pred, threshold=threshold) for gt in gold_answers)


# =========================
# JSON 解析工具
# =========================
def parse_json_field(text: str, key: str):
    if not text:
        return None

    # 先尝试严格 json
    try:
        data = json.loads(text)
        return data.get(key, None)
    except Exception:
        pass

    # 再做正则兜底
    pattern = rf'"{re.escape(key)}"\s*:\s*(true|false|"[^"]*"|-?\d+(?:\.\d+)?)'
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return None

    raw = m.group(1)
    if raw.lower() == "true":
        return True
    if raw.lower() == "false":
        return False
    if raw.startswith('"') and raw.endswith('"'):
        return raw[1:-1]

    try:
        return float(raw) if "." in raw else int(raw)
    except Exception:
        return raw


# =========================
# Prompt
# =========================
def build_esuff_prompt(question: str, gold: str, knowledge: str) -> str:
    return f"""
You are a strict evaluator for retrieval quality.

Task:
Decide whether the provided Retrieved Knowledge contains sufficient evidence to answer the Question with the given Ground-Truth Answer.

Rules:
- Use ONLY the Retrieved Knowledge. Do NOT use outside knowledge or assumptions.
- "Sufficient" means the evidence explicitly states or unambiguously implies the Ground-Truth Answer.
- If the knowledge is empty, irrelevant, or ambiguous, mark as insufficient.

Return JSON only:
{{"sufficient": true/false, "reason": "<short reason>"}}

Question:
{question}

Ground-Truth Answer:
{gold}

Retrieved Knowledge:
{knowledge}
""".strip()


def build_faithfulness_prompt(question: str, answer: str, knowledge: str) -> str:
    return f"""
You are a strict evaluator for answer faithfulness in retrieval-augmented generation.

Task:
Determine whether the Model Answer is faithful to the Retrieved Knowledge for the given Question.

Rules:
- Use ONLY the Retrieved Knowledge. Do NOT use outside knowledge.
- Mark faithful = true if every key claim in the Model Answer is supported by the Retrieved Knowledge.
- If the answer contains unsupported details, overclaims, hallucinations, or conclusions not grounded in the evidence, mark faithful = false.
- IMPORTANT:
  If the Model Answer is a refusal such as "Not enough evidence", then:
  * mark faithful = true if the Retrieved Knowledge is genuinely insufficient, ambiguous, or contains multiple conflicting candidates without a clear way to uniquely determine the answer;
  * mark faithful = false if the Retrieved Knowledge actually contains a clear and direct answer.

Return JSON only:
{{"faithful": true/false, "reason": "<short reason>"}}

Question:
{question}

Model Answer:
{answer}

Retrieved Knowledge:
{knowledge}
""".strip()


# =========================
# 调用 judge
# =========================
def judge_json(client: OpenAI, model: str, prompt: str, max_tokens: int = 120) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


# =========================
# 单条样本评测
# =========================
def judge_sample(client: OpenAI, model: str, d: Dict[str, Any], anls_threshold: float) -> Dict[str, Any]:
    question = d.get("question", "")
    gold_answers = d.get("golden_answers", []) or []
    knowledge = d.get("knowledge", "") or ""
    generation = d.get("generation", "") or ""

    pred_answer = extract_answer(generation)
    gold0 = gold_answers[0] if gold_answers else ""

    # -------------------------
    # 1) ANLS
    # -------------------------
    anls = calc_anls(gold_answers, pred_answer, threshold=anls_threshold)

    # -------------------------
    # 2) E-Suff
    # -------------------------
    if knowledge.strip():
        esuff_raw = judge_json(
            client,
            model,
            build_esuff_prompt(question, gold0, knowledge),
            max_tokens=100,
        )
        e_suff = parse_json_field(esuff_raw, "sufficient")
        e_reason = parse_json_field(esuff_raw, "reason")

        if e_suff is None:
            e_suff = False
            e_reason = f"Unparseable output: {esuff_raw[:150]}"
    else:
        e_suff = False
        e_reason = "Empty knowledge"

    # -------------------------
    # 3) Faithfulness
    # -------------------------
    if knowledge.strip() and pred_answer.strip():
        faithful_raw = judge_json(
            client,
            model,
            build_faithfulness_prompt(question, pred_answer, knowledge),
            max_tokens=120,
        )
        faithful = parse_json_field(faithful_raw, "faithful")
        faithful_reason = parse_json_field(faithful_raw, "reason")

        if faithful is None:
            faithful = False
            faithful_reason = f"Unparseable output: {faithful_raw[:150]}"
    elif not pred_answer.strip():
        faithful = False
        faithful_reason = "Empty prediction"
    else:
        faithful = False
        faithful_reason = "Empty knowledge"

    out = dict(d)
    out["pred_answer"] = pred_answer
    out["anls"] = anls
    out["faithfulness"] = bool(faithful)
    out["faithfulness_reason"] = faithful_reason
    out["e_suff"] = bool(e_suff)
    out["e_reason"] = e_reason
    return out


# =========================
# 主函数
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", type=str, required=True)
    ap.add_argument("--data_source", type=str, required=True)
    ap.add_argument("--judge_model", type=str, default="gpt-4o-mini")
    ap.add_argument("--model_folder", type=str, default="GPT4o-mini")
    ap.add_argument("--max_workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="0 means no limit")
    ap.add_argument("--anls_threshold", type=float, default=0.5)
    ap.add_argument("--input_file", type=str, default="", help="Optional explicit input path")
    args = ap.parse_args()

    # -------------------------
    # API
    # -------------------------
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key:
        key_file = PROJECT_ROOT / "openai_api_key.txt"
        if key_file.exists():
            api_key = key_file.read_text(encoding="utf-8").strip()

    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY and openai_api_key.txt")

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=120.0,
        max_retries=8,
    )

    # -------------------------
    # 输入路径
    # -------------------------
    if args.input_file:
        in_path = Path(args.input_file)
        if not in_path.is_absolute():
            in_path = PROJECT_ROOT / in_path
    else:
        in_path = (
            PROJECT_ROOT
            / "results"
            / args.model_folder
            / args.method
            / args.data_source
            / "test_generation.json"
        )

    if not in_path.exists():
        raise FileNotFoundError(f"Missing input file: {in_path}")

    # -------------------------
    # 读取数据
    # -------------------------
    data = load_json(str(in_path))
    if args.limit and args.limit > 0:
        data = data[:args.limit]

    # -------------------------
    # 并发评测
    # -------------------------
    results = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futures = [
            ex.submit(judge_sample, client, args.judge_model, d, args.anls_threshold)
            for d in data
        ]
        for fu in tqdm(as_completed(futures), total=len(futures), desc=f"Eval {args.method}"):
            results.append(fu.result())

    # 可选排序
    try:
        results.sort(key=lambda x: str(x.get("id", "")))
    except Exception:
        pass

    # -------------------------
    # 汇总
    # -------------------------
    total = len(results)
    avg_anls = sum(d.get("anls", 0.0) for d in results) / total if total else 0.0
    faithfulness_rate = sum(1 for d in results if d.get("faithfulness") is True) / total if total else 0.0
    e_suff_rate = sum(1 for d in results if d.get("e_suff") is True) / total if total else 0.0

    # -------------------------
    # 输出路径
    # -------------------------
    out_dir = (
        PROJECT_ROOT
        / "results"
        / args.model_folder
        / args.method
        / args.data_source
    )

    result_path = out_dir / "test_anls_faithfulness_esuff_result.json"
    score_path = out_dir / "test_anls_faithfulness_esuff_score.json"

    save_json(str(result_path), results)
    save_json(
        str(score_path),
        {
            "model_folder": args.model_folder,
            "method": args.method,
            "data_source": args.data_source,
            "input_file": str(in_path),
            "judge_model": args.judge_model,
            "anls_threshold": args.anls_threshold,
            "avg_anls": avg_anls,
            "faithfulness_rate": faithfulness_rate,
            "evidence_sufficiency_rate": e_suff_rate,
            "total": total,
        },
    )

    print("\n==================== DONE ====================")
    print(f"Input file   : {in_path}")
    print(f"Result file  : {result_path}")
    print(f"Score file   : {score_path}")
    print(f"AVG ANLS     : {avg_anls:.4f}")
    print(f"Faithfulness : {faithfulness_rate:.4f}")
    print(f"E-Suff       : {e_suff_rate:.4f}")
    print("==============================================\n")


if __name__ == "__main__":
    main()

# TAT
