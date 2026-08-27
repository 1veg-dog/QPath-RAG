import argparse
import json
import logging
import os
import time
import urllib.error
import urllib.request

from tqdm import tqdm


VALID_LABELS = {"necessary", "useful", "misleading", "noisy"}


JUDGE_SYSTEM_PROMPT = """You are an evidence-chain judge for KGQA.

Given a question, answer, and candidate path, classify the path into one of four categories:


necessary:
The path is a key evidence chain that directly and semantically supports the answer.

useful:
The path provides relevant intermediate evidence but is incomplete or insufficient alone.

misleading:
The path appears related but violates relation semantics, entity constraints, or reasoning logic.

noisy:
The path is irrelevant or provides weak evidence.


Rules:
- Judge paths based on semantic consistency between the question and path relations/entities.
- Do not assign positive labels only because the path reaches the answer entity.
- Incorrect reasoning chains should be labeled misleading or noisy.

Output rules:
- Return strict JSON only.
- The JSON schema must be:
  {"labels":[{"path_id":0,"label":"necessary"}]}
"""


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True, help="candidate_paths.jsonl from extract_candidate_paths.py")
    parser.add_argument("--output_file", required=True, help="Output sample-level labeled_paths.jsonl")
    parser.add_argument("--api_base", default=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"))
    parser.add_argument("--api_key", default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--model", required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_retries", type=int, default=3, help="Retry count after the first failed request")
    parser.add_argument("--request_timeout", type=int, default=120)
    parser.add_argument("--retry_sleep", type=float, default=2.0)
    parser.add_argument("--sleep_seconds", type=float, default=1.0, help="Optional sleep between successful API calls")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of samples to read")
    return parser.parse_args()


def read_jsonl(path):
    with open(path, encoding="utf-8") as fin:
        for line_num, line in enumerate(fin, start=1):
            if not line.strip():
                continue
            try:
                yield line_num, json.loads(line)
            except json.JSONDecodeError as exc:
                logging.warning("Skip malformed input line %s: %s", line_num, exc)


def load_label_cache(output_file):
    label_cache = {}
    if not os.path.exists(output_file):
        return label_cache

    with open(output_file, encoding="utf-8") as fin:
        for line_num, line in enumerate(fin, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                logging.warning("Ignore malformed output line %s while resuming: %s", line_num, exc)
                continue

            sample_id = record.get("sample_id", record.get("id"))
            if sample_id is None:
                logging.warning("Ignore output line %s without id/sample_id while resuming", line_num)
                continue

            candidate_paths = record.get("candidate_paths")
            if isinstance(candidate_paths, list):
                for fallback_id, path in enumerate(candidate_paths):
                    if not isinstance(path, dict):
                        continue
                    path_id = normalize_path_id(path, fallback_id)
                    label = path.get("label")
                    if label in VALID_LABELS:
                        cache_item = {"label": label}
                        if path.get("parse_error") is not None:
                            cache_item["parse_error"] = path.get("parse_error")
                        label_cache[(str(sample_id), str(path_id))] = cache_item
                continue

            path_id = record.get("path_id")
            label = record.get("label")
            if path_id is None or label not in VALID_LABELS:
                logging.warning("Ignore output line %s without reusable path label while resuming", line_num)
                continue
            cache_item = {"label": label}
            if record.get("parse_error") is not None:
                cache_item["parse_error"] = record.get("parse_error")
            label_cache[(str(sample_id), str(path_id))] = cache_item
    return label_cache


def normalize_path_id(path, fallback_id):
    return path.get("path_id", fallback_id)


def compact_path(path, fallback_id):
    path_id = normalize_path_id(path, fallback_id)
    return {
        "path_id": path_id,
        "path": path.get("path"),
    }


def build_user_prompt(sample, all_paths, pending_path_ids):
    judge_input = {
        "question": sample.get("question"),
        "answer": sample.get("answer"),
        "q_entity": sample.get("q_entity"),
        "a_entity": sample.get("a_entity"),
        "paths_to_label": pending_path_ids,
        "candidate_paths": all_paths,
    }
    return (
        "Label only the candidate paths whose path_id appears in paths_to_label. "
        "Use all candidate_paths as context when comparing evidence quality.\n\n"
        + json.dumps(judge_input, ensure_ascii=False, indent=2)
    )


def chat_completion(api_base, api_key, model, messages, temperature, request_timeout):
    endpoint = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer {}".format(api_key)

    request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=request_timeout) as response:
        response_body = response.read().decode("utf-8")

    data = json.loads(response_body)
    return data["choices"][0]["message"]["content"].strip()


def parse_label_response(response_text, pending_path_ids):
    # print(response_text)
    data = json.loads(response_text)
    if not isinstance(data, dict) or not isinstance(data.get("labels"), list):
        raise ValueError("response must be a JSON object with a labels list")

    pending_keys = {str(path_id) for path_id in pending_path_ids}
    labels = {}
    for item in data["labels"]:
        if not isinstance(item, dict):
            raise ValueError("each labels item must be an object")
        if "path_id" not in item or "label" not in item:
            raise ValueError("each labels item must contain path_id and label")

        path_id = item["path_id"]
        label = str(item["label"]).strip().lower()
        if label not in VALID_LABELS:
            raise ValueError("invalid label for path_id {}: {}".format(path_id, item["label"]))
        if str(path_id) in pending_keys:
            labels[str(path_id)] = label

    missing = pending_keys - set(labels)
    if missing:
        raise ValueError("missing labels for path_id(s): {}".format(", ".join(sorted(missing))))
    return labels
    
import re
def strip_think(response_text: str) -> str:
    """
    移除 response_text 中的 <think>...</think> 标签及其内容。
    如果存在多个，只移除第一个完整的 think 块（通常只有一个）。
    返回剩余文本，并去除前导空白。
    """
    # 使用非贪婪匹配，移除 <think>...</think>
    pattern = re.compile(r'<think>.*?</think>', re.DOTALL)
    cleaned = re.sub(pattern, '', response_text)
    # 去除可能留下的空白行，然后 strip
    cleaned = cleaned.lstrip()
    return cleaned
    
def request_labels(args, prompt, pending_path_ids):
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    last_error = None
    max_attempts = max(1, args.max_retries + 1)
    for attempt in range(1, max_attempts + 1):
        try:
            response_text = chat_completion(
                api_base=args.api_base,
                api_key=args.api_key,
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                request_timeout=args.request_timeout,
            )

            cleaned_response = strip_think(response_text)

            if not cleaned_response:
                raise ValueError("After stripping think tags, response is empty")
            return parse_label_response(cleaned_response, pending_path_ids), None
            # return parse_label_response(response_text, pending_path_ids), None
        except (json.JSONDecodeError, ValueError, KeyError, IndexError) as exc:
            last_error = "parse_error: {}".format(exc)
            logging.warning("LLM response parse failed on attempt %s/%s: %s", attempt, max_attempts, exc)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = "api_error: {}".format(exc)
            logging.warning("LLM request failed on attempt %s/%s: %s", attempt, max_attempts, exc)

        if attempt < max_attempts:
            time.sleep(args.retry_sleep * attempt)

    return None, last_error or "parse_error: unknown"


def make_labeled_sample(sample, label_items):
    record = dict(sample)
    labeled_paths = []
    for fallback_id, path in enumerate(sample.get("candidate_paths", [])):
        labeled_path = dict(path)
        path_id = normalize_path_id(path, fallback_id)
        label_item = label_items[str(path_id)]
        labeled_path["label"] = label_item["label"]
        if label_item.get("parse_error") is not None:
            labeled_path["parse_error"] = label_item["parse_error"]
        else:
            labeled_path.pop("parse_error", None)
        labeled_paths.append(labeled_path)
    record["candidate_paths"] = labeled_paths
    return record


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    output_dir = os.path.dirname(args.output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    label_cache = load_label_cache(args.output_file)
    logging.info("Loaded %s processed sample_id/path_id labels from %s", len(label_cache), args.output_file)

    samples_seen = 0
    samples_written = 0
    paths_written = 0
    paths_skipped = 0
    failed_paths = 0

    with open(args.output_file, "a", encoding="utf-8", buffering=1) as fout:
        for line_num, sample in tqdm(read_jsonl(args.input_file), desc="label samples"):
            samples_seen += 1
            if args.limit is not None and samples_seen > args.limit:
                break

            sample_id = sample.get("id")
            if sample_id is None:
                logging.warning("Skip input line %s without id", line_num)
                continue

            candidate_paths = sample.get("candidate_paths", [])
            if not isinstance(candidate_paths, list):
                logging.warning("Skip sample %s: candidate_paths is not a list", sample_id)
                continue

            all_paths = [compact_path(path, i) for i, path in enumerate(candidate_paths)]
            pending = []
            label_items = {}
            for i, path in enumerate(candidate_paths):
                path_id = normalize_path_id(path, i)
                key = (str(sample_id), str(path_id))
                if key in label_cache:
                    label_items[str(path_id)] = label_cache[key]
                    paths_skipped += 1
                    continue
                pending.append((i, path, path_id))

            if not pending:
                continue

            pending_path_ids = [path_id for _, _, path_id in pending]
            prompt = build_user_prompt(sample, all_paths, pending_path_ids)
            labels, error = request_labels(args, prompt, pending_path_ids)

            for fallback_id, path, path_id in pending:
                if labels is None:
                    label_item = {"label": "noisy", "parse_error": error}
                    failed_paths += 1
                else:
                    label_item = {"label": labels[str(path_id)]}

                label_items[str(path_id)] = label_item
                label_cache[(str(sample_id), str(path_id))] = label_item
                paths_written += 1

            record = make_labeled_sample(sample, label_items)
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            samples_written += 1

            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)

    logging.info(
        "Done. samples_seen=%s samples_written=%s paths_written=%s paths_skipped=%s failed_paths=%s output=%s",
        samples_seen,
        samples_written,
        paths_written,
        paths_skipped,
        failed_paths,
        args.output_file,
    )


if __name__ == "__main__":
    main()
