"""Score the generated answers without contacting a model."""
import argparse
import json
from pathlib import Path

from eval import cal_em, cal_f1
from evaluate_anls_faithfulness_esuff import extract_answer, calc_anls, is_not_enough_answer


def score(rows):
    if not rows:
        raise ValueError("Empty prediction file")
    answers, references = [], []
    for i, row in enumerate(rows):
        gold = row["golden_answers"]
        gold = gold if isinstance(gold, list) else [gold]
        if not gold or any(not isinstance(g, str) or not g.strip() for g in gold):
            raise ValueError(f"Missing or invalid reference at row {i}")
        references.append(gold)
        answers.append(extract_answer(row["generation"]))
    n = len(rows)
    return dict(n=n, normalized_em=100 * cal_em(references, answers),
                f1=100 * cal_f1(references, answers),
                anls=100 * sum(calc_anls(g, a) for g, a in zip(references, answers)) / n,
                refusals=sum(is_not_enough_answer(a) for a in answers))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    rows = json.loads(parser.parse_args().predictions.read_text(encoding="utf-8-sig"))
    print(json.dumps(score(rows), indent=2))
