import argparse
import json
import os
import re
import string
import sys

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/..")
import utils

from datasets import load_dataset




def normalize(s: str) -> str:
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(char for char in s if char not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"\b(<pad>)\b", " ", s)
    s = " ".join(s.split())
    return s


def match(s1: str, s2: str) -> bool:
    return normalize(s2) in normalize(s1)


def eval_hit1(prediction, answer):
    for a in answer:
        if match(prediction[0], a):
            return 1
    return 0


def eval_hit(prediction_str, answer):
    for a in answer:
        if match(prediction_str, a):
            return 1
    return 0


def eval_f1(prediction, answer):
    if len(prediction) == 0:
        return 0, 0, 0
    matched = 0
    prediction_str = " ".join(prediction)
    for a in answer:
        if match(prediction_str, a):
            matched += 1
    precision = matched / len(prediction)
    recall = matched / len(answer)
    if precision + recall == 0:
        return 0, precision, recall
    return 2 * precision * recall / (precision + recall), precision, recall




def get_hop_count(q_entity, answer_entities, graph):

    paths = utils.get_truth_paths(q_entity, answer_entities, graph)
    if not paths:
        return 1
    # Each path is a list of (h, r, t) triples; len = number of hops
    return max(len(p) for p in paths)


def hop_to_bucket(hop: int) -> str:
    if hop <= 1:
        return "1-hop"
    elif hop == 2:
        return "2-hop"
    else:
        return ">=3-hop"




BUCKET_ORDER = ["1-hop", "2-hop", ">=3-hop"]


def print_metrics(label, items):
    if not items:
        print(f"  {label}: No samples")
        return
    n = len(items)
    hit1 = sum(m["hit1"] for m in items) * 100 / n
    hit  = sum(m["hit"]  for m in items) * 100 / n
    f1   = sum(m["f1"]   for m in items) * 100 / n
    print(f"  {label:12s}  n={n:5d}   Hit@1={hit1:5.1f}   Hit={hit:5.1f}   F1={f1:5.1f}")


def print_distribution(buckets, total):
    print(f"\n=== Hop Distribution  (total={total}) ===")
    for b in BUCKET_ORDER:
        n = len(buckets[b])
        pct = n * 100 / total if total else 0
        print(f"  {b:12s}  n={n:5d}  ({pct:.1f}%)")


# ---------- main evaluation ----------

def eval_result_by_hop(predict_file: str, dataset_name: str):
    print(f"Loading dataset: {dataset_name}")
    dataset = load_dataset(dataset_name, split="test")

    # Build id -> example mapping for O(1) lookup
    id_to_example = {str(ex["id"]): ex for ex in dataset}
    print(f"  {len(id_to_example)} test examples loaded.")

    buckets = {b: [] for b in BUCKET_ORDER}
    skipped = 0
    no_path_count = 0

    with open(predict_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue

            qid = str(data["id"])
            if qid not in id_to_example:
                skipped += 1
                continue

            example = id_to_example[qid]
            graph   = utils.build_graph(example["graph"], [], False)


            a_entity = example["a_entity"]
            paths = utils.get_truth_paths(example["q_entity"], a_entity, graph)
            if not paths:
                no_path_count += 1
                continue  # exclude: answer entity unreachable in subgraph
            hop = max(len(p) for p in paths)
            b = hop_to_bucket(hop)

            answer  = data["ground_truth"]

            prediction = data["prediction"]
            if not isinstance(prediction, list):
                prediction = prediction.strip().split("\n")
            prediction_str = " ".join(prediction)

            f1_score, _, _ = eval_f1(prediction, answer)
            h1  = eval_hit1(prediction, answer)
            hit = eval_hit(prediction_str, answer)

            buckets[b].append({"hit1": h1, "hit": hit, "f1": f1_score, "hop": hop})

    if skipped:
        print(f"Warning: {skipped} lines skipped (parse error or id not found in dataset).")
    if no_path_count:
        total_processed = sum(len(v) for v in buckets.values())
        print(f"Note: {no_path_count} questions excluded "
              f"(a_entity not reachable from q_entity in subgraph). "
              f"{total_processed} questions remain for evaluation.")

    all_items = [m for b in BUCKET_ORDER for m in buckets[b]]
    total = len(all_items)
    if total == 0:
        print("No valid predictions found. Check the predictions file and dataset name.")
        return

    print_distribution(buckets, total)

    print(f"\n=== QA Performance by Hop ===")
    for b in BUCKET_ORDER:
        print_metrics(b, buckets[b])
    print("  " + "-" * 52)
    print_metrics("Overall", all_items)

    # Save per-sample results with hop label
    out_path = predict_file.replace("predictions.jsonl", "hop_analysis.jsonl")
    with open(out_path, "w") as fout:
        for b in BUCKET_ORDER:
            for item in buckets[b]:
                fout.write(json.dumps({"bucket": b, **item}) + "\n")
    print(f"\nPer-sample results saved to: {out_path}")


# ---------- entry point ----------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate QA performance stratified by reasoning hop count."
    )
    parser.add_argument(
        "-d", "--predict_file", type=str, required=True,
        help="Path to predictions.jsonl"
    )
    parser.add_argument(
        "--dataset", type=str, default="rmanluo/RoG-webqsp",
        choices=["rmanluo/RoG-webqsp", "rmanluo/RoG-cwq"],
        help="HuggingFace dataset to load graph structure from"
    )
    args = parser.parse_args()
    eval_result_by_hop(args.predict_file, args.dataset)
