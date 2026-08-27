import argparse
import json
import os
import re
import string
from collections import OrderedDict


BUCKETS = OrderedDict(
    [
        ("#Ans=1", lambda n: n == 1),
        ("2<=#Ans<=4", lambda n: 2 <= n <= 4),
        ("5<=#Ans<=9", lambda n: 5 <= n <= 9),
        ("#Ans>=10", lambda n: n >= 10),
    ]
)


def normalize(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(char for char in s if char not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"\b(<pad>)\b", " ", s)
    s = " ".join(s.split())
    return s


def match(s1: str, s2: str) -> bool:
    return normalize(s2) in normalize(s1)


def extract_topk_prediction(prediction, k=-1):
    results = {}
    for p in prediction:
        results[p] = results.get(p, 0) + 1
    if k > len(results) or k < 0:
        k = len(results)
    results = sorted(results.items(), key=lambda x: x[1], reverse=True)
    return [r[0] for r in results[:k]]


def normalize_prediction(prediction, topk=-1):
    if isinstance(prediction, list):
        return extract_topk_prediction(prediction, topk)
    if prediction is None:
        return []
    return str(prediction).strip().split("\n")


def normalize_answer(answer):
    if isinstance(answer, list):
        return answer
    if answer is None:
        return []
    return [str(answer)]


def eval_f1(prediction, answer):
    if len(prediction) == 0 or len(answer) == 0:
        return 0.0, 0.0, 0.0

    matched = 0
    prediction_str = " ".join(prediction)
    for a in answer:
        if match(prediction_str, a):
            matched += 1

    precision = matched / len(prediction)
    recall = matched / len(answer)
    if precision + recall == 0:
        return 0.0, precision, recall
    return 2 * precision * recall / (precision + recall), precision, recall


def get_bucket_name(n_answer):
    for bucket_name, predicate in BUCKETS.items():
        if predicate(n_answer):
            return bucket_name
    return None


def resolve_prediction_file(path):
    if os.path.isfile(path):
        return path

    candidates = [
        os.path.join(path, "predictions.jsonl"),
        os.path.join(path, "False", "predictions.jsonl"),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError(
        "Could not find predictions.jsonl. Pass the file itself, a directory "
        "containing predictions.jsonl, or a directory containing False/predictions.jsonl."
    )


def evaluate_by_answer_count(predict_file, topk=-1, detail_file=None):
    bucket_scores = {name: [] for name in BUCKETS}
    bucket_counts = {name: 0 for name in BUCKETS}
    total = 0
    skipped = 0

    detail_writer = open(detail_file, "w", encoding="utf-8") if detail_file else None
    try:
        with open(predict_file, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    print(f"Warning: skipped invalid JSON at line {line_no}")
                    continue

                answer = normalize_answer(data.get("ground_truth"))
                bucket_name = get_bucket_name(len(answer))
                if bucket_name is None:
                    skipped += 1
                    continue

                prediction = normalize_prediction(data.get("prediction"), topk)
                f1_score, precision, recall = eval_f1(prediction, answer)

                bucket_scores[bucket_name].append(f1_score)
                bucket_counts[bucket_name] += 1
                total += 1

                if detail_writer:
                    detail_writer.write(
                        json.dumps(
                            {
                                "id": data.get("id"),
                                "num_answers": len(answer),
                                "bucket": bucket_name,
                                "f1": f1_score,
                                "precision": precision,
                                "recall": recall,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
    finally:
        if detail_writer:
            detail_writer.close()

    summary = OrderedDict()
    for bucket_name, scores in bucket_scores.items():
        summary[bucket_name] = {
            "count": bucket_counts[bucket_name],
            "f1": sum(scores) / len(scores) if scores else 0.0,
        }

    return summary, total, skipped


def format_summary(summary):
    headers = ["Metric"] + list(summary.keys())
    f1_values = ["F1"] + [f"{summary[name]['f1'] * 100:.2f}" for name in summary]
    counts = ["N"] + [str(summary[name]["count"]) for name in summary]

    widths = [
        max(len(str(row[i])) for row in [headers, f1_values, counts])
        for i in range(len(headers))
    ]

    rows = [headers, f1_values, counts]
    return "\n".join(
        "  ".join(str(value).rjust(widths[i]) for i, value in enumerate(row))
        for row in rows
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate average F1 grouped by the number of ground-truth answers."
    )
    parser.add_argument(
        "-d",
        "--predict_file",
        required=True,
        help=(
            "Path to predictions.jsonl, a directory containing predictions.jsonl, "
            "or a directory containing False/predictions.jsonl."
        ),
    )
    parser.add_argument("--top_k", type=int, default=-1)
    parser.add_argument(
        "--detail_file",
        default=None,
        help="Optional JSONL file for per-sample bucket/F1 details.",
    )
    args = parser.parse_args()

    predict_file = resolve_prediction_file(args.predict_file)
    summary, total, skipped = evaluate_by_answer_count(
        predict_file,
        topk=args.top_k,
        detail_file=args.detail_file,
    )

    print(predict_file)
    print(format_summary(summary))
    print(f"Total evaluated: {total}")
    if skipped:
        print(f"Skipped: {skipped}")


if __name__ == "__main__":
    main()
