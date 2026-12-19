import json
import re
import random
import shutil
import argparse
from pathlib import Path
from typing import Any, Dict, List


# =========================
# 基础工具
# =========================

def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def clean_text(x: Any) -> str:
    if x is None:
        return ""
    x = str(x)
    x = x.replace("\u00a0", " ")
    x = re.sub(r"[ \t]+", " ", x)
    x = re.sub(r"\n{3,}", "\n\n", x)
    return x.strip()


def answer_to_text(ans: Any, scale: str = "") -> str:
    if ans is None:
        return ""

    if isinstance(ans, list):
        ans_text = " | ".join(clean_text(x) for x in ans if clean_text(x))
    elif isinstance(ans, dict):
        for k in ["answer", "text", "value", "span", "spans"]:
            if k in ans:
                return answer_to_text(ans[k], scale=scale)
        ans_text = json.dumps(ans, ensure_ascii=False)
    else:
        ans_text = clean_text(ans)

    scale = clean_text(scale)
    if scale and scale.lower() not in {"none", "null", "nan"}:
        if scale.lower() not in ans_text.lower():
            ans_text = f"{ans_text} {scale}".strip()

    return ans_text


# =========================
# 抽取 dev/*.json 正文
# =========================

def extract_content_from_dev_json(doc_json: Dict[str, Any]) -> str:
    """
    TAT-DQA dev/*.json 结构一般是：
    {
      "pages": [
        {
          "bbox": [...],
          "blocks": [
            {
              "bbox": [...],
              "uuid": "...",
              "text": "...",
              "words": {...},
              "order": 1
            }
          ]
        }
      ]
    }

    这里只抽 pages -> blocks -> text。
    """

    pages = doc_json.get("pages", [])
    if not isinstance(pages, list):
        return ""

    all_page_texts = []

    for page in pages:
        blocks = page.get("blocks", [])
        if not isinstance(blocks, list):
            continue

        def sort_key(block):
            bbox = block.get("bbox", [0, 0, 0, 0])
            if not isinstance(bbox, list) or len(bbox) < 2:
                bbox = [0, 0, 0, 0]
            return (
                block.get("order", 10**9),
                bbox[1],
                bbox[0],
            )

        blocks = sorted(blocks, key=sort_key)

        page_texts = []

        for block in blocks:
            text = clean_text(block.get("text", ""))
            if not text:
                continue

            # 可选：过滤过短页脚。不要过滤正文。
            if re.fullmatch(r".{0,120}Annual Report\s*-\s*\d+", text, flags=re.I):
                continue

            page_texts.append(text)

        if page_texts:
            all_page_texts.append("\n".join(page_texts))

    return "\n\n".join(all_page_texts).strip()


def find_images_for_doc(dev_dir: Path, uid: str) -> List[Path]:
    """
    支持：
    xxx_1.png
    xxx_2.png
    xxx.png
    xxx_1.jpg
    xxx_1.jpeg
    """

    image_paths = []

    for ext in ["png", "jpg", "jpeg", "webp"]:
        image_paths.extend(sorted(dev_dir.glob(f"{uid}_*.{ext}")))

        single = dev_dir / f"{uid}.{ext}"
        if single.exists():
            image_paths.append(single)

    # 去重
    unique = []
    seen = set()
    for p in image_paths:
        if str(p) not in seen:
            seen.add(str(p))
            unique.append(p)

    return unique


def build_doc_index(dev_dir: Path) -> Dict[str, Dict[str, Any]]:
    """
    建立：
    uid -> {
        "uid": uid,
        "content": content,
        "json_path": ...,
        "pdf_path": ...,
        "image_paths": [...]
    }
    """

    doc_index = {}

    json_files = sorted(dev_dir.glob("*.json"))
    print(f"📄 dev JSON 文件数: {len(json_files)}")

    for json_path in json_files:
        uid = json_path.stem

        try:
            doc_json = load_json(json_path)
        except Exception as e:
            print(f"⚠️ 读取失败: {json_path.name} | {e}")
            continue

        content = extract_content_from_dev_json(doc_json)

        if not content:
            print(f"⚠️ 正文为空: {json_path.name}")
            continue

        pdf_path = dev_dir / f"{uid}.pdf"
        image_paths = find_images_for_doc(dev_dir, uid)

        doc_index[uid] = {
            "uid": uid,
            "content": content,
            "json_path": str(json_path),
            "pdf_path": str(pdf_path) if pdf_path.exists() else "",
            "image_paths": [str(p) for p in image_paths],
        }

    print(f"✅ 有效文档数: {len(doc_index)}")
    print(f"✅ 含图片文档数: {sum(1 for x in doc_index.values() if x['image_paths'])}")

    return doc_index


# =========================
# 解析 tatdqa_dataset_dev.json
# =========================

def get_records(raw: Any) -> List[Dict[str, Any]]:
    """
    兼容：
    1. list[record]
    2. {"data": list[record]}
    3. {"documents": list[record]}
    """

    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]

    if isinstance(raw, dict):
        for key in ["data", "documents", "docs", "examples", "items"]:
            if isinstance(raw.get(key), list):
                return [x for x in raw[key] if isinstance(x, dict)]

        # 如果顶层本身就是一个 record
        if "doc" in raw and "questions" in raw:
            return [raw]

        # 如果顶层是 id -> record
        values = [v for v in raw.values() if isinstance(v, dict)]
        if values:
            return values

    return []


def parse_qa_json(qa_json_path: Path) -> List[Dict[str, Any]]:
    """
    TAT-DQA QA 文件核心结构通常是：

    {
      "doc": {
        "uid": "0ba33bc0610e557810de948f4248719e",
        "page": 1,
        "source": "xxx_2019.pdf"
      },
      "questions": [
        {
          "uid": "...",
          "question": "...",
          "answer": ...,
          "scale": "...",
          "answer_type": "...",
          "derivation": "..."
        }
      ]
    }
    """

    raw = load_json(qa_json_path)
    records = get_records(raw)

    print(f"📚 QA record 数: {len(records)}")

    qa_items = []

    for record_idx, record in enumerate(records):
        doc_info = record.get("doc", {})
        if not isinstance(doc_info, dict):
            doc_info = {}

        doc_uid = (
            doc_info.get("uid")
            or record.get("doc_uid")
            or record.get("document_uid")
            or record.get("uid")
            or ""
        )

        doc_uid = clean_text(doc_uid)

        source_pdf = (
            doc_info.get("source")
            or record.get("source")
            or record.get("pdf_name")
            or record.get("filename")
            or ""
        )

        page = doc_info.get("page", record.get("page", ""))

        questions = record.get("questions", [])
        if not isinstance(questions, list):
            questions = []

        for q_idx, q in enumerate(questions):
            if not isinstance(q, dict):
                continue

            question = clean_text(q.get("question", ""))
            answer = answer_to_text(q.get("answer", None), scale=q.get("scale", ""))

            if not question or not answer:
                continue

            qid = clean_text(
                q.get("uid")
                or q.get("id")
                or q.get("question_id")
                or f"{doc_uid}_{q_idx}"
            )

            qa_items.append({
                "id": qid,
                "doc_id": doc_uid,
                "source_pdf": clean_text(source_pdf),
                "page": page,
                "question": question,
                "answer": answer,
                "answer_type": clean_text(q.get("answer_type", "")),
                "scale": clean_text(q.get("scale", "")),
                "derivation": clean_text(q.get("derivation", "")),
                "facts": q.get("facts", []),
            })

    print(f"✅ QA 数: {len(qa_items)}")
    return qa_items


# =========================
# 转换输出
# =========================

def copy_images(image_paths: List[str], image_out_dir: Path) -> List[str]:
    image_out_dir.mkdir(parents=True, exist_ok=True)

    copied_names = []

    for src in image_paths:
        src_path = Path(src)

        if not src_path.exists():
            continue

        dst_path = image_out_dir / src_path.name

        if not dst_path.exists():
            shutil.copy2(src_path, dst_path)

        copied_names.append(src_path.name)

    return copied_names


def convert(args):
    root = Path(args.root)
    split = args.split

    dev_dir = Path(args.docs_dir) if args.docs_dir else root / split
    qa_json_path = Path(args.qa_json) if args.qa_json else root / f"tatdqa_dataset_{split}.json"

    output_dir = Path(args.output)
    image_out_dir = output_dir / "images"

    print("=" * 80)
    print("TAT-DQA 转换开始")
    print("=" * 80)
    print(f"root:      {root}")
    print(f"docs_dir:  {dev_dir}")
    print(f"qa_json:   {qa_json_path}")
    print(f"output:    {output_dir}")

    if not dev_dir.exists():
        raise FileNotFoundError(f"找不到 dev 文档目录: {dev_dir}")

    if not qa_json_path.exists():
        raise FileNotFoundError(f"找不到 QA 文件: {qa_json_path}")

    # 1. 读取 dev 文档内容
    print("\n[1/4] 读取 dev/*.json 正文和图片...")
    doc_index = build_doc_index(dev_dir)

    # 2. 读取 QA
    print("\n[2/4] 读取 tatdqa_dataset_dev.json...")
    qa_items = parse_qa_json(qa_json_path)

    # 3. 通过 doc.uid 匹配
    print("\n[3/4] 通过 doc.uid 匹配 QA 和文档...")
    matched = []
    unmatched = []

    for qa in qa_items:
        doc_id = qa["doc_id"]

        if doc_id in doc_index:
            doc = doc_index[doc_id]

            matched.append({
                "id": qa["id"],
                "doc_id": doc_id,
                "source_pdf": qa["source_pdf"],
                "page": qa["page"],
                "question": qa["question"],
                "answer": qa["answer"],
                "answer_type": qa["answer_type"],
                "scale": qa["scale"],
                "derivation": qa["derivation"],
                "facts": qa["facts"],
                "content": doc["content"],
                "source_image_paths": doc["image_paths"],
                "source_json_path": doc["json_path"],
                "source_pdf_path": doc["pdf_path"],
            })
        else:
            unmatched.append(qa)

    print(f"✅ 匹配成功 QA 数: {len(matched)}")
    print(f"⚠️ 未匹配 QA 数: {len(unmatched)}")

    if unmatched[:5]:
        print("未匹配示例 doc_id:")
        for x in unmatched[:5]:
            print("  -", x["doc_id"], "|", x["source_pdf"])

    if not matched:
        raise RuntimeError(
            "匹配结果为 0。请检查 tatdqa_dataset_dev.json 中 doc.uid 是否等于 dev 文件夹下的 json 文件名。"
        )

    # 4. 采样并保存
    print("\n[4/4] 采样并保存...")

    random.seed(args.seed)
    random.shuffle(matched)

    if args.sample_size > 0:
        selected = matched[:args.sample_size]
    else:
        selected = matched

    print(f"✅ 最终样本数: {len(selected)}")

    data = []
    grouped_by_doc = {}

    for item in selected:
        image_names = copy_images(item["source_image_paths"], image_out_dir)
        image_path = image_names[0] if image_names else ""

        sample = {
            "id": item["id"],
            "doc_id": item["doc_id"],
            "source_pdf": item["source_pdf"],
            "page": item["page"],
            "image_path": image_path,
            "image_paths": image_names,
            "content": item["content"],
            "qa_pairs": [
                {
                    "question": item["question"],
                    "answer": item["answer"]
                }
            ],
            "meta": {
                "answer_type": item["answer_type"],
                "scale": item["scale"],
                "derivation": item["derivation"],
                "facts": item["facts"],
                "source_json_path": item["source_json_path"],
                "source_pdf_path": item["source_pdf_path"],
            }
        }

        data.append(sample)

        doc_id = item["doc_id"]
        if doc_id not in grouped_by_doc:
            grouped_by_doc[doc_id] = {
                "id": doc_id,
                "doc_id": doc_id,
                "source_pdf": item["source_pdf"],
                "page": item["page"],
                "image_path": image_path,
                "image_paths": image_names,
                "content": item["content"],
                "qa_pairs": []
            }

        grouped_by_doc[doc_id]["qa_pairs"].append({
            "question": item["question"],
            "answer": item["answer"]
        })

    data_grouped = list(grouped_by_doc.values())

    # contexts.json：用于构建索引
    contexts = []
    seen_content = set()

    for row in data_grouped:
        content = row["content"]
        if content not in seen_content:
            seen_content.add(content)
            contexts.append(content)

    # corpus.json：文档级别
    corpus = []
    for row in data_grouped:
        corpus.append({
            "doc_id": row["doc_id"],
            "source_pdf": row["source_pdf"],
            "image_path": row["image_path"],
            "image_paths": row["image_paths"],
            "content": row["content"]
        })

    # questions.json：问题级别
    questions = []
    for row in data:
        qa = row["qa_pairs"][0]
        questions.append({
            "id": row["id"],
            "doc_id": row["doc_id"],
            "source_pdf": row["source_pdf"],
            "image_path": row["image_path"],
            "image_paths": row["image_paths"],
            "question": qa["question"],
            "answer": qa["answer"]
        })

    output_dir.mkdir(parents=True, exist_ok=True)

    save_json(output_dir / "data.json", data)
    save_json(output_dir / "data_grouped.json", data_grouped)
    save_json(output_dir / "contexts.json", contexts)
    save_json(output_dir / "corpus.json", corpus)
    save_json(output_dir / "questions.json", questions)

    meta = {
        "source": "TAT-DQA",
        "split": split,
        "seed": args.seed,
        "sample_size": len(data),
        "unique_docs": len(data_grouped),
        "contexts": len(contexts),
        "docs_dir": str(dev_dir),
        "qa_json": str(qa_json_path),
        "image_dir": str(image_out_dir),
        "total_dev_docs": len(doc_index),
        "total_qa": len(qa_items),
        "matched_qa": len(matched),
        "unmatched_qa": len(unmatched),
        "samples_with_image": sum(1 for x in data if x["image_path"]),
        "outputs": {
            "data_json": str(output_dir / "data.json"),
            "data_grouped_json": str(output_dir / "data_grouped.json"),
            "contexts_json": str(output_dir / "contexts.json"),
            "corpus_json": str(output_dir / "corpus.json"),
            "questions_json": str(output_dir / "questions.json"),
            "images_dir": str(image_out_dir),
        }
    }

    save_json(output_dir / "meta.json", meta)

    print("\n" + "=" * 80)
    print("✅ 转换完成")
    print("=" * 80)
    print(f"data.json:         {output_dir / 'data.json'}")
    print(f"data_grouped.json: {output_dir / 'data_grouped.json'}")
    print(f"contexts.json:     {output_dir / 'contexts.json'}")
    print(f"corpus.json:       {output_dir / 'corpus.json'}")
    print(f"questions.json:    {output_dir / 'questions.json'}")
    print(f"images:            {image_out_dir}")
    print(f"样本数:            {len(data)}")
    print(f"文档数:            {len(data_grouped)}")
    print(f"有图片样本数:      {sum(1 for x in data if x['image_path'])}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=str,
        default=r"dataset\TAT-DQA",
        help="TAT-DQA 根目录"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="dev",
        help="dev / train / test"
    )
    parser.add_argument(
        "--docs_dir",
        type=str,
        default="",
        help="文档目录，默认是 root/split"
    )
    parser.add_argument(
        "--qa_json",
        type=str,
        default="",
        help="QA 标注文件，默认是 root/tatdqa_dataset_split.json"
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=300,
        help="抽取 QA 数量；设为 0 表示全部"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )
    parser.add_argument(
        "--output",
        type=str,
        default=r"mini_dataset\TAT-DQA_300"
    )

    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
