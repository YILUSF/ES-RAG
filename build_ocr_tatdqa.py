import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm

from paddleocr import PaddleOCR


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def normalize_data(data):
    """
    兼容 list[dict] 或 {"data": [...]} 这种格式。
    """
    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ["data", "train", "test", "validation", "dev"]:
            if key in data and isinstance(data[key], list):
                return data[key]

    raise ValueError("data.json 格式不支持，应为 list[dict] 或包含 data/train/test/validation/dev 字段。")


def get_image_id(image_path):
    """
    ab083xxx_1.png -> ab083xxx_1
    """
    if image_path is None:
        return ""
    return Path(str(image_path)).stem


def clean_text(text):
    if text is None:
        return ""
    text = str(text).replace("\r", "\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines).strip()


def build_image_lookup(image_dir):
    """
    建立图片文件名索引，增强路径匹配能力。
    """
    image_dir = Path(image_dir)
    lookup = {}

    if not image_dir.exists():
        raise FileNotFoundError(f"图片目录不存在: {image_dir}")

    for p in image_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            lookup[p.name] = p
            lookup[p.stem] = p

    return lookup


def resolve_image_path(image_dir, image_name, image_lookup):
    """
    尝试从 image_path / image_paths 中解析真实图片路径。
    """
    if not image_name:
        return None

    image_dir = Path(image_dir)
    image_name = str(image_name)

    p = Path(image_name)

    candidates = []

    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append(image_dir / image_name)
        candidates.append(image_dir / p.name)

    for c in candidates:
        if c.exists():
            return c

    if image_name in image_lookup:
        return image_lookup[image_name]

    if p.name in image_lookup:
        return image_lookup[p.name]

    if p.stem in image_lookup:
        return image_lookup[p.stem]

    return None


def collect_unique_images(data):
    """
    从 TAT-DQA data.json 中收集所有图片。
    优先 image_paths，其次 image_path。
    """
    images = []

    for item in data:
        image_paths = item.get("image_paths")

        if isinstance(image_paths, list) and len(image_paths) > 0:
            for p in image_paths:
                if p:
                    images.append(str(p))
        else:
            p = item.get("image_path")
            if p:
                images.append(str(p))

    seen = set()
    unique_images = []

    for p in images:
        image_id = get_image_id(p)
        if image_id and image_id not in seen:
            seen.add(image_id)
            unique_images.append(p)

    return unique_images


def box_to_bbox(box):
    """
    PaddleOCR 2.x box:
    [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    转成:
    [x_min, y_min, x_max, y_max]
    """
    xs = []
    ys = []

    for point in box:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            xs.append(float(point[0]))
            ys.append(float(point[1]))

    if not xs or not ys:
        return [0, 0, 0, 0]

    return [
        int(round(min(xs))),
        int(round(min(ys))),
        int(round(max(xs))),
        int(round(max(ys))),
    ]


def normalize_ocr_raw(raw):
    """
    兼容 PaddleOCR 2.x 返回格式:
    [
      [
        [box, (text, score)],
        ...
      ]
    ]
    """
    if raw is None:
        return []

    if isinstance(raw, list) and len(raw) == 0:
        return []

    if isinstance(raw, list) and len(raw) == 1:
        first = raw[0]
        if first is None:
            return []
        if isinstance(first, list):
            return first

    return raw


def run_ocr_on_image(ocr, image_path):
    """
    只使用 PaddleOCR 2.x 的 ocr.ocr()，不使用 PaddleOCR 3.x 的 predict()。
    """
    try:
        raw = ocr.ocr(str(image_path), cls=False)
    except Exception as e:
        print(f"[OCR ERROR] {image_path}: {e}")
        return []

    lines = normalize_ocr_raw(raw)
    results = []

    for line in lines:
        if not line or not isinstance(line, (list, tuple)) or len(line) < 2:
            continue

        box = line[0]
        rec = line[1]

        if not box or not rec:
            continue

        if isinstance(rec, (list, tuple)):
            text = rec[0] if len(rec) > 0 else ""
            score = rec[1] if len(rec) > 1 else None
        else:
            text = str(rec)
            score = None

        text = str(text).strip()

        if not text:
            continue

        item = {
            "text": text,
            "bbox": box_to_bbox(box),
        }

        if score is not None:
            try:
                item["score"] = float(score)
            except Exception:
                pass

        results.append(item)

    return results


def get_item_image_paths(item):
    """
    返回当前样本关联的图片列表。
    """
    image_paths = item.get("image_paths")

    if isinstance(image_paths, list) and len(image_paths) > 0:
        return [str(p) for p in image_paths if p]

    image_path = item.get("image_path")

    if image_path:
        return [str(image_path)]

    return []


def build_ocr_for_item(item, ocr_results):
    """
    把图片级 OCR 结果合并回样本级 item。
    """
    image_paths = get_item_image_paths(item)

    ocr_pages = []
    flat_ocr = []
    page_text_blocks = []

    for idx, img_path in enumerate(image_paths):
        image_id = get_image_id(img_path)
        ocr_list = ocr_results.get(image_id, [])

        page_obj = {
            "page_index": idx + 1,
            "image_path": img_path,
            "image_id": image_id,
            "ocr": ocr_list,
        }

        ocr_pages.append(page_obj)

        page_text_lines = []

        for ocr_item in ocr_list:
            text = str(ocr_item.get("text", "")).strip()
            if not text:
                continue

            page_text_lines.append(text)

            flat_item = dict(ocr_item)
            flat_item["image_path"] = img_path
            flat_item["image_id"] = image_id
            flat_item["page_index"] = idx + 1
            flat_ocr.append(flat_item)

        page_text = "\n".join(page_text_lines).strip()

        if page_text:
            page_text_blocks.append(f"[OCR Page {idx + 1}: {img_path}]\n{page_text}")

    ocr_text = "\n\n".join(page_text_blocks).strip()

    return ocr_pages, flat_ocr, ocr_text


def build_content(old_content, ocr_text, content_mode):
    """
    content 是后续构建索引最重要的字段。
    为了保证实验能跑，任何模式下都尽量避免 content 为空。
    """
    old_content = clean_text(old_content)
    ocr_text = clean_text(ocr_text)

    if content_mode == "append":
        if old_content and ocr_text:
            return old_content + "\n\n[OCR Text]\n" + ocr_text
        if old_content:
            return old_content
        return ocr_text

    if content_mode == "ocr":
        # OCR 为空时回退到原始 content，避免索引构建失败
        if ocr_text:
            return ocr_text
        return old_content

    if content_mode == "none":
        return old_content

    return old_content


def build_doc_id(item, index):
    """
    构建唯一 doc_id。
    优先用 item["id"]，其次 doc_id，最后用序号。
    """
    doc_id = item.get("id") or item.get("doc_id") or f"tatdqa_{index}"
    return str(doc_id)


def convert_dataset(data, ocr_results, content_mode):
    merged_data = []
    corpus = []

    for idx, item in enumerate(data):
        item_new = dict(item)

        doc_id = build_doc_id(item, idx)
        old_content = item.get("content", "")

        ocr_pages, flat_ocr, ocr_text = build_ocr_for_item(item, ocr_results)
        new_content = build_content(old_content, ocr_text, content_mode)

        item_new["ocr"] = flat_ocr
        item_new["ocr_pages"] = ocr_pages
        item_new["ocr_text"] = ocr_text
        item_new["content"] = new_content

        merged_data.append(item_new)

        corpus_item = {
            "doc_id": doc_id,
            "source_doc_id": item.get("doc_id", ""),
            "source_pdf": item.get("source_pdf", ""),
            "page": item.get("page", ""),
            "image_path": item.get("image_path", ""),
            "image_paths": item.get("image_paths", []),
            "content": new_content,
            "ocr": flat_ocr,
            "ocr_text": ocr_text,
            "ocr_pages": ocr_pages,
            "qa_pairs": item.get("qa_pairs", []),
            "meta": item.get("meta", {}),
        }

        corpus.append(corpus_item)

    return merged_data, corpus


def print_stats(data, corpus, ocr_results):
    total = len(corpus)
    empty_content = sum(1 for x in corpus if not str(x.get("content", "")).strip())
    has_qa_pairs = sum(1 for x in corpus if x.get("qa_pairs"))
    has_ocr_text = sum(1 for x in corpus if str(x.get("ocr_text", "")).strip())
    total_ocr_lines = sum(len(v) for v in ocr_results.values())

    print("\n========== 转换统计 ==========")
    print(f"样本数量: {total}")
    print(f"空 content 数量: {empty_content}")
    print(f"包含 qa_pairs 的样本数: {has_qa_pairs}")
    print(f"包含 OCR 文本的样本数: {has_ocr_text}")
    print(f"OCR 图片数: {len(ocr_results)}")
    print(f"OCR 文本行总数: {total_ocr_lines}")
    print("================================\n")

    if empty_content > 0:
        print("[WARN] 存在空 content，可能影响索引构建。建议检查原始 data.json 或 OCR 结果。")

    if has_qa_pairs == 0:
        print("[WARN] 没有检测到 qa_pairs，后续评估脚本可能无法正常跑。")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)

    parser.add_argument("--out", type=str, required=True, help="输出图片级 OCR 结果 ocr_results.json")
    parser.add_argument("--merged_data_out", type=str, required=True, help="输出 data_ocr.json")
    parser.add_argument("--corpus_out", type=str, required=True, help="输出 corpus_ocr.json")

    parser.add_argument("--lang", type=str, default="en")
    parser.add_argument("--max_images", type=int, default=0)

    parser.add_argument(
        "--content_mode",
        type=str,
        default="append",
        choices=["append", "ocr", "none"],
        help="append=原始content追加OCR；ocr=优先只用OCR，OCR为空则回退原始content；none=只保留原始content但增加OCR字段",
    )

    parser.add_argument(
        "--reuse_ocr",
        action="store_true",
        help="如果 ocr_results.json 已存在，则直接复用，不重新跑 OCR",
    )

    args = parser.parse_args()

    data_raw = load_json(args.data)
    data = normalize_data(data_raw)

    image_lookup = build_image_lookup(args.image_dir)

    ocr_results = {}

    out_path = Path(args.out)

    if args.reuse_ocr and out_path.exists():
        print(f"复用已有 OCR 文件: {out_path}")
        ocr_results = load_json(out_path)
    else:
        print("初始化 PaddleOCR 2.x...")
        ocr = PaddleOCR(
            use_angle_cls=False,
            lang=args.lang,
        )

        unique_images = collect_unique_images(data)

        if args.max_images and args.max_images > 0:
            unique_images = unique_images[:args.max_images]

        print(f"待 OCR 图片数: {len(unique_images)}")

        missing = 0

        for img_name in tqdm(unique_images, desc="Running OCR"):
            image_id = get_image_id(img_name)
            img_path = resolve_image_path(args.image_dir, img_name, image_lookup)

            if img_path is None:
                missing += 1
                print(f"[WARN] 找不到图片: {img_name}")
                ocr_results[image_id] = []
                continue

            ocr_results[image_id] = run_ocr_on_image(ocr, img_path)

        save_json(ocr_results, args.out)

        print(f"OCR 结果已保存: {args.out}")
        print(f"缺失图片数: {missing}")

    merged_data, corpus = convert_dataset(
        data=data,
        ocr_results=ocr_results,
        content_mode=args.content_mode,
    )

    save_json(merged_data, args.merged_data_out)
    save_json(corpus, args.corpus_out)

    print(f"data_ocr 已保存: {args.merged_data_out}")
    print(f"corpus_ocr 已保存: {args.corpus_out}")

    print_stats(data, corpus, ocr_results)


if __name__ == "__main__":
    main()
