import argparse
import json
import logging
import os
from collections import defaultdict, deque

from tqdm import tqdm


def get_default_max_hops(dataset_name):
    dataset_name = (dataset_name or "").lower()
    if "cwq" in dataset_name:
        return 4
    if "webqsp" in dataset_name:
        return 2
    return 2


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("yes", "true", "t", "y", "1"):
        return True
    if value in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def read_json_records(path):
    with open(path, encoding="utf-8") as fin:
        first = fin.read(1)
        fin.seek(0)
        if first == "[":
            for record in json.load(fin):
                yield record
            return

        for line_num, line in enumerate(fin, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError("malformed JSONL line {} in {}: {}".format(line_num, path, exc))


def load_index_file(path):
    if path is None:
        return {}
    id_to_key = {}
    with open(path, encoding="utf-8") as fin:
        for index, line in enumerate(fin):
            value = line.strip()
            id_to_key[str(index)] = value
            id_to_key[index] = value
    return id_to_key


def load_entity_names(path):
    if path is None:
        return {}
    with open(path, encoding="utf-8") as fin:
        return {str(key): str(value) for key, value in json.load(fin).items()}


def resolve_default_mapping_files(args):
    if args.data_folder:
        data_folder = os.path.abspath(args.data_folder)
        if args.gnn_entity2id is None:
            entity2id = os.path.join(data_folder, "entities.txt")
            if os.path.exists(entity2id):
                args.gnn_entity2id = entity2id
        if args.gnn_relation2id is None:
            relation2id = os.path.join(data_folder, "relations.txt")
            if os.path.exists(relation2id):
                args.gnn_relation2id = relation2id

    if args.entity_name_file is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        entity_name_file = os.path.abspath(os.path.join(script_dir, "..", "entities_names.json"))
        if os.path.exists(entity_name_file):
            args.entity_name_file = entity_name_file


def get_dict_value(item, keys):
    if not isinstance(item, dict):
        return item
    for key in keys:
        if key in item:
            return item[key]
    return item


def normalize_with_id_map(value, id_to_key=None):
    if isinstance(value, dict):
        value = get_dict_value(value, ("text", "kb_id", "id"))
    if value is None:
        return None

    if id_to_key:
        if value in id_to_key:
            return id_to_key[value]
        value_str = str(value)
        if value_str in id_to_key:
            return id_to_key[value_str]
        try:
            value_int = int(value_str)
            if value_int in id_to_key:
                return id_to_key[value_int]
        except (TypeError, ValueError):
            pass

    return str(value)


def normalize_relation(value, relation_id_to_key=None):
    if isinstance(value, dict):
        value = get_dict_value(value, ("text", "id"))
    return normalize_with_id_map(value, relation_id_to_key)


def normalize_entity(value, entity_id_to_key=None):
    return normalize_with_id_map(value, entity_id_to_key)


def extract_query_entities(record, entity_id_to_key=None):
    raw_entities = record.get("entities_cid")
    if raw_entities is None:
        raw_entities = record.get("q_entity")
    if raw_entities is None:
        raw_entities = record.get("entities", [])

    entities = []
    for entity in raw_entities or []:
        normalized = normalize_entity(entity, entity_id_to_key)
        if normalized is not None and normalized not in entities:
            entities.append(normalized)
    return entities


def extract_answer_entities(record, entity_id_to_key=None):
    if record.get("answers_cid") is not None:
        raw_answers = record.get("answers_cid") or []
        return dedup(normalize_entity(answer, entity_id_to_key) for answer in raw_answers)

    if record.get("a_entity") is not None:
        return dedup(normalize_entity(answer, entity_id_to_key) for answer in record.get("a_entity") or [])

    answers = []
    for answer in record.get("answers", []) or []:
        if isinstance(answer, dict):
            if isinstance(answer.get("kb_id"), int):
                raw_answer = answer.get("text", answer.get("kb_id"))
            else:
                raw_answer = answer.get("kb_id", answer.get("text"))
        else:
            raw_answer = answer
        answers.append(normalize_entity(raw_answer, entity_id_to_key))
    return dedup(answers)


def extract_answer_text(record, answer_entities):
    if "answer" in record:
        return record["answer"]
    if record.get("answers"):
        values = []
        for answer in record["answers"]:
            if isinstance(answer, dict):
                values.append(answer.get("text", answer.get("kb_id")))
            else:
                values.append(answer)
        return values
    return answer_entities


def dedup(values):
    result = []
    seen = set()
    for value in values:
        if value is None:
            continue
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def normalize_edge(raw_edge, entity_id_to_key=None, relation_id_to_key=None):
    if not isinstance(raw_edge, (list, tuple)) or len(raw_edge) < 3:
        raise ValueError("subgraph tuple must contain at least 3 items: {}".format(raw_edge))
    head, relation, tail = raw_edge[:3]
    head = normalize_entity(head, entity_id_to_key)
    relation = normalize_relation(relation, relation_id_to_key)
    tail = normalize_entity(tail, entity_id_to_key)
    if head is None or relation is None or tail is None:
        return None
    return head, relation, tail


def build_adjacency(edges, traversal):
    adjacency = defaultdict(list)
    seen = set()
    for head, relation, tail in edges:
        forward = (head, relation, tail)
        if forward not in seen:
            adjacency[head].append((tail, relation))
            seen.add(forward)
        if traversal == "undirected":
            backward = (tail, relation, head)
            if backward not in seen:
                adjacency[tail].append((head, relation))
                seen.add(backward)
    return adjacency


def path_key(path):
    return tuple(tuple(edge) for edge in path)


def enumerate_answer_paths(adjacency, source_entities, answer_entities, max_hops, max_paths):
    if max_paths <= 0:
        return []

    answer_set = set(answer_entities)
    results = []
    seen = set()
    queue = deque()
    for source in source_entities:
        if source in adjacency:
            queue.append((source, [], {source}))

    while queue and len(results) < max_paths:
        current, current_path, visited = queue.popleft()
        if len(current_path) >= max_hops:
            continue

        for neighbor, relation in adjacency.get(current, []):
            if neighbor in visited:
                continue
            next_path = current_path + [(current, relation, neighbor)]
            key = path_key(next_path)
            if neighbor in answer_set and key not in seen:
                seen.add(key)
                results.append(next_path)
                if len(results) >= max_paths:
                    break
            if len(next_path) < max_hops:
                queue.append((neighbor, next_path, visited | {neighbor}))
    return results


def enumerate_local_paths(adjacency, source_entities, max_hops, max_paths, excluded_paths):
    if max_paths <= 0:
        return []

    results = []
    seen = set(excluded_paths)
    queue = deque()
    for source in source_entities:
        if source in adjacency:
            queue.append((source, [], {source}))

    while queue and len(results) < max_paths:
        current, current_path, visited = queue.popleft()
        if len(current_path) >= max_hops:
            continue

        for neighbor, relation in adjacency.get(current, []):
            if neighbor in visited:
                continue
            next_path = current_path + [(current, relation, neighbor)]
            key = path_key(next_path)
            if key not in seen:
                seen.add(key)
                results.append(next_path)
                if len(results) >= max_paths:
                    break
            if len(next_path) < max_hops:
                queue.append((neighbor, next_path, visited | {neighbor}))
    return results


def display_entity(entity, entity_names):
    return entity_names.get(str(entity), str(entity))


def display_entities(entities, entity_names):
    return [display_entity(entity, entity_names) for entity in entities]


def format_candidate_path(path, path_id, path_sources, answer_entities, entity_names):
    nodes = []
    relations = []
    for index, (head, relation, tail) in enumerate(path):
        if index == 0:
            nodes.append(head)
        nodes.append(tail)
        relations.append(relation)

    display_parts = []
    if nodes:
        display_parts.append(display_entity(nodes[0], entity_names))
        for relation, node in zip(relations, nodes[1:]):
            display_parts.append(str(relation))
            display_parts.append(display_entity(node, entity_names))

    target = nodes[-1] if nodes else None
    source = nodes[0] if nodes else None
    node_names = display_entities(nodes, entity_names)
    return {
        "path_id": path_id,
        "source": display_entity(source, entity_names) if source is not None else None,
        "target": display_entity(target, entity_names) if target is not None else None,
        "source_id": source,
        "target_id": target,
        "num_hops": len(relations),
        "path_sources": path_sources,
        "reaches_answer": target in set(answer_entities),
        "path": " -> ".join(display_parts),
        "nodes": nodes,
        "node_names": node_names,
        "relations": relations,
    }


def extract_candidate_paths_from_sample(
    record,
    target_paths_per_sample,
    max_hops,
    traversal,
    include_answer_paths,
    include_local_expand,
    entity_id_to_key=None,
    relation_id_to_key=None,
    entity_names=None,
):
    entity_names = entity_names or {}
    subgraph = record.get("subgraph")
    if not isinstance(subgraph, dict) or not isinstance(subgraph.get("tuples"), list):
        raise ValueError("sample has no subgraph.tuples list")

    edges = []
    for raw_edge in subgraph["tuples"]:
        edge = normalize_edge(raw_edge, entity_id_to_key, relation_id_to_key)
        if edge is not None:
            edges.append(edge)

    adjacency = build_adjacency(edges, traversal=traversal)
    q_entities = extract_query_entities(record, entity_id_to_key)
    a_entities = extract_answer_entities(record, entity_id_to_key)

    path_map = {}
    if include_answer_paths:
        answer_paths = enumerate_answer_paths(
            adjacency,
            q_entities,
            a_entities,
            max_hops=max_hops,
            max_paths=target_paths_per_sample,
        )
        for path in answer_paths:
            path_map[path_key(path)] = {"path": path, "sources": ["answer_path"]}
            if len(path_map) >= target_paths_per_sample:
                break

    if include_local_expand and len(path_map) < target_paths_per_sample:
        local_paths = enumerate_local_paths(
            adjacency,
            q_entities,
            max_hops=max_hops,
            max_paths=target_paths_per_sample - len(path_map),
            excluded_paths=path_map.keys(),
        )
        for path in local_paths:
            key = path_key(path)
            if key not in path_map:
                path_map[key] = {"path": path, "sources": ["local_expand"]}
            if len(path_map) >= target_paths_per_sample:
                break

    return [
        format_candidate_path(item["path"], index, item["sources"], a_entities, entity_names)
        for index, item in enumerate(list(path_map.values())[:target_paths_per_sample])
    ], q_entities, a_entities


def make_output_record(record, candidate_paths, q_entities, a_entities, entity_names):
    return {
        "id": record.get("id", record.get("question_id")),
        "question": record.get("question"),
        "answer": extract_answer_text(record, a_entities),
        "q_entity": display_entities(q_entities, entity_names),
        "a_entity": display_entities(a_entities, entity_names),
        "q_entity_ids": q_entities,
        "a_entity_ids": a_entities,
        "candidate_paths": candidate_paths,
    }


def process_file(args, input_file, output_file, max_hops, entity_id_to_key, relation_id_to_key, entity_names):
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    total = 0
    written = 0
    skipped = 0
    zero_path = 0
    path_counts = []

    with open(output_file, "w", encoding="utf-8") as fout:
        for record in tqdm(read_json_records(input_file), desc=os.path.basename(input_file)):
            total += 1
            if args.limit is not None and written >= args.limit:
                break

            sample_id = record.get("id", record.get("question_id", "unknown"))
            try:
                candidate_paths, q_entities, a_entities = extract_candidate_paths_from_sample(
                    record,
                    target_paths_per_sample=args.target_paths_per_sample,
                    max_hops=max_hops,
                    traversal=args.traversal,
                    include_answer_paths=args.include_answer_paths,
                    include_local_expand=args.include_local_expand,
                    entity_id_to_key=entity_id_to_key,
                    relation_id_to_key=relation_id_to_key,
                    entity_names=entity_names,
                )
            except Exception as exc:
                skipped += 1
                logging.warning("Skip sample %s: %s", sample_id, exc)
                continue

            if not candidate_paths:
                zero_path += 1
            path_counts.append(len(candidate_paths))
            output_record = make_output_record(record, candidate_paths, q_entities, a_entities, entity_names)
            fout.write(json.dumps(output_record, ensure_ascii=False) + "\n")
            written += 1

    avg_paths = sum(path_counts) / len(path_counts) if path_counts else 0.0
    max_paths = max(path_counts) if path_counts else 0
    logging.info(
        "Done %s -> %s. total=%s written=%s skipped=%s zero_path=%s avg_paths=%.2f max_paths=%s",
        input_file,
        output_file,
        total,
        written,
        skipped,
        zero_path,
        avg_paths,
        max_paths,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract candidate reasoning paths directly from GNN train/dev JSON subgraph.tuples."
    )
    parser.add_argument("--input_file", default=None, help="Single GNN json/jsonl file, e.g. data/CWQ/train.json")
    parser.add_argument("--output_file", default=None, help="Output jsonl for --input_file mode")
    parser.add_argument("--data_folder", default=None, help="Folder containing split files like train.json and dev.json")
    parser.add_argument("--output_dir", default=None, help="Output directory for --data_folder mode")
    parser.add_argument("--splits", default="train,dev", help="Comma-separated splits for --data_folder mode")
    parser.add_argument("--dataset_name", default="", help="Dataset name used only for default max_hops")
    parser.add_argument("--max_hops", type=int, default=None)
    parser.add_argument("--target_paths_per_sample", type=int, default=20)
    parser.add_argument("--traversal", choices=["undirected", "directed"], default="directed")
    parser.add_argument("--include_answer_paths", type=str2bool, default=True)
    parser.add_argument("--include_local_expand", type=str2bool, default=True)
    parser.add_argument("--gnn_entity2id", default=None, help="Optional entities.txt to map integer entity ids back to keys")
    parser.add_argument("--gnn_relation2id", default=None, help="Optional relations.txt to map integer relation ids back to keys")
    parser.add_argument("--entity_name_file", default=None, help="Optional entity-name JSON for readable path strings")
    parser.add_argument("--limit", type=int, default=None, help="Optional max written records per input file")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    resolve_default_mapping_files(args)

    if args.max_hops is None:
        args.max_hops = get_default_max_hops(args.dataset_name)

    entity_id_to_key = load_index_file(args.gnn_entity2id)
    relation_id_to_key = load_index_file(args.gnn_relation2id)
    entity_names = load_entity_names(args.entity_name_file)

    logging.info(
        "Using max_hops=%s target_paths_per_sample=%s traversal=%s include_answer_paths=%s include_local_expand=%s",
        args.max_hops,
        args.target_paths_per_sample,
        args.traversal,
        args.include_answer_paths,
        args.include_local_expand,
    )
    logging.info(
        "Mapping files: gnn_entity2id=%s gnn_relation2id=%s entity_name_file=%s",
        args.gnn_entity2id,
        args.gnn_relation2id,
        args.entity_name_file,
    )

    if args.input_file:
        if not args.output_file:
            raise ValueError("--output_file is required when --input_file is used")
        process_file(
            args,
            args.input_file,
            args.output_file,
            args.max_hops,
            entity_id_to_key,
            relation_id_to_key,
            entity_names,
        )
        return

    if not args.data_folder or not args.output_dir:
        raise ValueError("use either --input_file/--output_file or --data_folder/--output_dir")

    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        input_file = os.path.join(args.data_folder, "{}.json".format(split))
        output_file = os.path.join(args.output_dir, "{}_candidate_paths.jsonl".format(split))
        process_file(
            args,
            input_file,
            output_file,
            args.max_hops,
            entity_id_to_key,
            relation_id_to_key,
            entity_names,
        )


if __name__ == "__main__":
    main()
