
import argparse
import heapq
import json
import math
import os

import networkx as nx
import numpy as np
import torch
from tqdm import tqdm

from parsing import create_parser_rearev
from train_path_relevance_model import TrainerPathRelevanceModel, str2bool
from utils import create_logger


class PathExtractor(TrainerPathRelevanceModel):
    def load_path_labels(self):
        self.train_path_records = {}
        self.valid_path_records = {}


def load_entity_names(path):
    if path is None or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fin:
        return json.load(fin)


def load_fixed_candidate_records(path, data_loader):
    if path is None:
        return {}

    records = []
    with open(path, encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            record = json.loads(line)
            candidates = record.get("cand", [])
            if not isinstance(candidates, list):
                candidates = []
            normalized_candidates = []
            for item in candidates:
                if not isinstance(item, (list, tuple)) or len(item) == 0:
                    continue
                score = float(item[1]) if len(item) > 1 else 0.0
                normalized_candidates.append({"entity": item[0], "score": score})
            records.append(
                {
                    "id": record.get("id"),
                    "candidates": normalized_candidates,
                }
            )

    by_id = {}
    for index, record in enumerate(records):
        record_id = record["id"]
        if record_id is None:
            if index >= len(data_loader.question_id):
                break
            record_id = data_loader.question_id[index]
        by_id[str(record_id)] = record["candidates"]
    return by_id


def invert_dict(mapping):
    return {value: key for key, value in mapping.items()}


def entity_name(global_id, id2entity, entity_names):
    raw = id2entity.get(global_id, global_id)
    return entity_names.get(str(raw), str(raw))


def select_candidate_answers(
    local_entities,
    query_entity_mask,
    answer_dist,
    final_dist,
    pad_entity_id,
    mode,
    top_k,
    min_prob,
):
    candidates = []
    gold_candidates = []
    final_probs = final_dist.detach().cpu().numpy()
    answer_values = answer_dist.detach().cpu().numpy() if torch.is_tensor(answer_dist) else answer_dist

    for local_id, global_id in enumerate(local_entities.tolist()):
        if global_id == pad_entity_id:
            continue
        if query_entity_mask[local_id] > 0:
            continue

        pred_prob = float(final_probs[local_id])
        is_gold = bool(answer_values[local_id] > 0)
        if mode == "predicted" and pred_prob < min_prob:
            continue
        if mode == "gold" and not is_gold:
            continue
        if mode == "both" and pred_prob < min_prob and not is_gold:
            continue

        candidate = {
            "local_id": int(local_id),
            "global_id": int(global_id),
            "pred_prob": pred_prob,
            "is_gold": is_gold,
        }
        candidates.append(candidate)
        if is_gold:
            gold_candidates.append(candidate)

    candidates.sort(key=lambda item: item["pred_prob"], reverse=True)
    if mode == "predicted" and top_k > 0:
        candidates = candidates[:top_k]
    elif mode == "both" and top_k > 0:
        top_predicted = candidates[:top_k]
        by_local_id = {item["local_id"]: item for item in top_predicted}
        for item in gold_candidates:
            by_local_id[item["local_id"]] = item
        candidates = sorted(by_local_id.values(), key=lambda item: item["pred_prob"], reverse=True)
    return candidates


def select_fixed_candidate_answers(
    extractor,
    data_loader,
    sample_id,
    local_entities,
    query_entity_mask,
    answer_dist,
    final_dist,
    fixed_candidates,
    top_k,
):
    candidates = []
    g2l = data_loader.global2local_entity_maps[sample_id]
    answer_values = answer_dist.detach().cpu().numpy() if torch.is_tensor(answer_dist) else answer_dist
    final_probs = final_dist.detach().cpu().numpy()

    for item in fixed_candidates:
        raw_entity = item["entity"]
        global_ids = extractor.entity_to_global_ids(raw_entity)
        global_id = next((candidate_id for candidate_id in global_ids if candidate_id in g2l), None)
        if global_id is None:
            continue
        local_id = int(g2l[global_id])
        if query_entity_mask[local_id] > 0:
            continue
        candidates.append(
            {
                "local_id": local_id,
                "global_id": int(global_id),
                "pred_prob": float(item["score"]),
                "model_pred_prob": float(final_probs[local_id]),
                "is_gold": bool(answer_values[local_id] > 0),
                "raw_candidate_entity": raw_entity,
            }
        )

    candidates.sort(key=lambda item: item["pred_prob"], reverse=True)
    if top_k > 0:
        candidates = candidates[:top_k]
    return candidates


def add_extraction_args(parser):
    parser.add_argument("--output_file", required=True, type=str)
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument("--answer_mode", default="predicted", choices=["predicted", "gold", "both"])
    parser.add_argument("--top_k_answers", default=5, type=int)
    parser.add_argument("--top_k_paths", default=5, type=int)
    parser.add_argument("--paths_per_answer", default=2, type=int)
    parser.add_argument("--beam_size", default=64, type=int)
    parser.add_argument("--search_alg", default="beam", choices=["beam", "dijkstra", "bfs"])
    parser.add_argument(
        "--bfs_max_paths_per_pair",
        default=0,
        type=int,
        help="BFS 全最短路时每个 (q_entity, answer) 对最多枚举多少条最短路（0=不限，内部仍有 1e5 安全上限）。",
    )
    parser.add_argument("--path_pair_mode", default="any_query", choices=["any_query", "all_query_answer"])
    parser.add_argument("--max_hops", default=-1, type=int)
    parser.add_argument("--min_answer_prob", default=0.0, type=float)
    parser.add_argument("--length_penalty", default=0.0, type=float)
    parser.add_argument("--include_reverse_edges", default=True, type=str2bool)
    parser.add_argument("--entity_name_file", default="../llm/entities_names.json", type=str)
    parser.add_argument("--rog_dataset", default=None, type=str)
    parser.add_argument("--fixed_candidate_file", default=None, type=str)
    parser.add_argument("--path_score_eps", default=1e-6, type=float)
    parser.add_argument(
        "--score_source_node",
        default=False,
        type=str2bool,
        help="Whether to include source/query node relevance in formatted path aggregate scores.",
    )
    parser.add_argument(
        "--score_answer_node",
        default=False,
        type=str2bool,
        help="Whether to include target answer node relevance in path search cost and aggregate scores.",
    )
    parser.add_argument(
        "--path_label_targets",
        default="necessary:1.0,useful:0.7,misleading:0.0,noisy:0.0",
        type=str,
    )
    parser.add_argument(
        "--path_label_weights",
        default="necessary:1.0,useful:0.75,misleading:1.0,noisy:1.0",
        type=str,
    )
    parser.add_argument("--path_positive_threshold", default=0.5, type=float)
    parser.add_argument("--path_score_threshold", default=0.5, type=float)
    parser.add_argument("--path_score_pool", default="mean", choices=["mean", "min", "last", "geom"])
    parser.add_argument(
        "--relevance_source",
        default="path_model",
        choices=["path_model", "pred_dist"],
        help="Semantic relevance score source",
    )
    parser.add_argument("--path_score_include_source", action="store_true")
    parser.add_argument("--path_score_skip_query_entities", default=True, type=str2bool)
    parser.add_argument("--answer_node_loss_weight", default=1.0, type=float)
    parser.add_argument("--path_loss_weight", default=1.0, type=float)
    parser.add_argument("--path_ranking_loss_weight", default=0.2, type=float)
    parser.add_argument("--path_ranking_margin", default=0.1, type=float)


def build_rog_graph(triples):

    graph = nx.Graph()
    for triple in triples:
        if len(triple) < 3:
            continue
        h, r, t = triple[:3]
        graph.add_edge(h, t, relation=str(r).strip())
    return graph


def load_rog_graphs(dataset_name, split):
    if not dataset_name:
        raise ValueError("--rog_dataset is required for RoG-graph extraction.")
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, split=split)
    records = {}
    for sample in dataset:
        records[str(sample["id"])] = {
            "q_entity": list(sample.get("q_entity", [])),
            "graph": sample.get("graph", []),
        }
    return records


def triples_path_to_string(node_seq, rel_seq):
    parts = [str(node_seq[0])]
    for i, rel in enumerate(rel_seq):
        parts.append(str(rel))
        parts.append(str(node_seq[i + 1]))
    return " -> ".join(parts).strip()


def dijkstra_rog_ksp(graph, query_node, answer_set, score_fn, max_hops, eps,
                     length_penalty, score_answer_node, k):
    """ K-最短路 Dijkstra：从【单个】q_entity 出发，每个答案返回前 K 条最低代价路径。

    """
    if query_node not in graph or not answer_set:
        return {}

    INF = float("inf")
    heap = []
    push_index = 0
    best = {}
    completed = {a: [] for a in answer_set}
    remaining = set(answer_set)

    start_nodes = (query_node,)
    start_key = (query_node, 0, start_nodes)
    best[start_key] = 0.0
    heapq.heappush(heap, (0.0, push_index, query_node, start_nodes, ()))
    push_index += 1

    while heap and remaining:
        cost, _, node, nodes, rels = heapq.heappop(heap)
        hop = len(rels)
        state_key = (node, hop, nodes)
        if cost > best.get(state_key, INF):
            continue

        if hop > 0 and node in answer_set:
            bucket = completed[node]
            if len(bucket) < k:
                bucket.append((cost, list(nodes), list(rels)))
                if len(bucket) >= k:
                    remaining.discard(node)
            # 到达答案即停，不再向外扩展
            continue

        if hop >= max_hops:
            continue

        next_hop = hop + 1
        visited = set(nodes)                    # 无环约束
        for nb in graph.neighbors(node):
            if nb in visited:
                continue
            rel = graph[node][nb].get("relation")
            if nb in answer_set and not score_answer_node:
                step = length_penalty
            else:
                step = -math.log(max(float(score_fn(nb)), eps)) + length_penalty
            next_nodes = nodes + (nb,)
            next_rels = rels + (rel,)
            next_key = (nb, next_hop, next_nodes)
            next_cost = cost + step
            if next_cost >= best.get(next_key, INF):
                continue
            best[next_key] = next_cost
            heapq.heappush(heap, (next_cost, push_index, nb, next_nodes, next_rels))
            push_index += 1

    return {a: bucket for a, bucket in completed.items() if bucket}


def beam_rog_ksp(graph, query_node, answer_set, score_fn, max_hops, eps,
                 length_penalty, score_answer_node, k, beam_size):
    """beam search【每个节点向外扩展时，只保留代价最低的 beam_size 个邻居入堆】。

    """
    if query_node not in graph or not answer_set:
        return {}

    INF = float("inf")
    heap = []
    push_index = 0
    best = {}
    completed = {a: [] for a in answer_set}
    remaining = set(answer_set)

    start_nodes = (query_node,)
    best[(query_node, 0, start_nodes)] = 0.0
    heapq.heappush(heap, (0.0, push_index, query_node, start_nodes, ()))
    push_index += 1

    while heap and remaining:
        cost, _, node, nodes, rels = heapq.heappop(heap)
        hop = len(rels)
        state_key = (node, hop, nodes)
        if cost > best.get(state_key, INF):
            continue

        if hop > 0 and node in answer_set:
            bucket = completed[node]
            if len(bucket) < k:
                bucket.append((cost, list(nodes), list(rels)))
                if len(bucket) >= k:
                    remaining.discard(node)
            # 到达答案即停，不再向外扩展
            continue

        if hop >= max_hops:
            continue

        next_hop = hop + 1
        visited = set(nodes)                    # 无环约束
        expansions = []
        for nb in graph.neighbors(node):
            if nb in visited:
                continue
            rel = graph[node][nb].get("relation")
            if nb in answer_set and not score_answer_node:
                step = length_penalty
            else:
                step = -math.log(max(float(score_fn(nb)), eps)) + length_penalty
            expansions.append((cost + step, nb, rel))

        # beam 剪枝：每个节点只保留代价最低的 beam_size 个扩展（对齐原脚本 search_low_cost_paths）
        if beam_size > 0 and len(expansions) > beam_size:
            expansions = heapq.nsmallest(beam_size, expansions)

        for next_cost, nb, rel in expansions:
            next_nodes = nodes + (nb,)
            next_rels = rels + (rel,)
            next_key = (nb, next_hop, next_nodes)
            if next_cost >= best.get(next_key, INF):
                continue
            best[next_key] = next_cost
            heapq.heappush(heap, (next_cost, push_index, nb, next_nodes, next_rels))
            push_index += 1

    return {a: bucket for a, bucket in completed.items() if bucket}


def random_walk_rog(graph, query_node, answer_set, score_fn, max_hops, eps,
                    length_penalty, score_answer_node, k, num_walks, temperature):
    """随机游走。
    """
    if query_node not in graph or not answer_set:
        return {}

    # answer -> {path_key(tuple): (cost, node_seq, rel_seq)}，path_key 用于去重
    buckets = {a: {} for a in answer_set}

    for _ in range(num_walks):
        node = query_node
        node_seq = [node]
        rel_seq = []
        cost = 0.0
        visited = {node}

        for _ in range(max_hops):
            neighbors = [nb for nb in graph.neighbors(node) if nb not in visited]
            if not neighbors:
                break

            # 计算转移权重
            if temperature <= 0:
                # 贪心：直接取最高分邻居，不随机
                scores_nb = [max(float(score_fn(nb)), eps) for nb in neighbors]
                idx = int(np.argmax(scores_nb))
            else:
                raw = np.array(
                    [max(float(score_fn(nb)), eps) ** (1.0 / temperature) for nb in neighbors],
                    dtype=np.float64,
                )
                total = raw.sum()
                if total <= 0:
                    break
                probs = raw / total
                idx = int(np.random.choice(len(neighbors), p=probs))

            nb = neighbors[idx]
            rel = graph[node][nb].get("relation")

            # 累积代价（与 dijkstra/beam 同公式）
            if nb in answer_set and not score_answer_node:
                step = length_penalty
            else:
                step = -math.log(max(float(score_fn(nb)), eps)) + length_penalty
            cost += step

            node_seq.append(nb)
            rel_seq.append(rel)
            visited.add(nb)
            node = nb

            if nb in answer_set:
                path_key = tuple(node_seq)
                bucket = buckets[nb]
                if path_key not in bucket:
                    bucket[path_key] = (cost, list(node_seq), list(rel_seq))
                break

    result = {}
    for a, bucket in buckets.items():
        if not bucket:
            continue
        paths = sorted(bucket.values(), key=lambda x: x[0])[:k]
        result[a] = paths
    return result


def extract(extractor, data_loader, args):
    extractor.model.eval()
    extractor.path_model.eval()
    data_loader.reset_batches(is_sequential=True)
    num_batches = math.ceil(data_loader.num_data / args.test_batch_size)

    id2entity = invert_dict(extractor.entity2id)
    entity_names = load_entity_names(extractor.resolve_existing_path(args.entity_name_file))
    rog_graphs = load_rog_graphs(args.rog_dataset, args.split)
    pad_entity_id = len(extractor.entity2id)
    default_max_hops = getattr(extractor.model, "num_gnn", getattr(extractor.model, "num_iter", 1))
    max_hops = args.max_hops if args.max_hops > 0 else default_max_hops

    outputs = []
    total_paths = 0
    no_answer = 0
    no_path = 0
    no_rog_graph = 0

    for iteration in tqdm(range(num_batches)):
        batch = data_loader.get_batch(iteration, args.test_batch_size, fact_dropout=0.0, test=True)
        model_batch = batch[:-1]
        sample_ids = data_loader.sample_ids
        with torch.no_grad():
            _, _, pred_dist, _ = extractor.model(model_batch, training=False)
            if args.relevance_source == "pred_dist":
                relevance_scores = pred_dist.clamp(args.path_score_eps, 1.0 - args.path_score_eps)
            else:
                relevance_scores = extractor.compute_relevance_scores()
        scores_cpu = relevance_scores.detach().cpu().numpy()

        local_entities, query_entities, _, _, _, _, answer_dists, answer_lists = batch
        for batch_index, sample_id in enumerate(sample_ids):
            scores_1d = scores_cpu[batch_index]
            question_id = str(data_loader.question_id[sample_id])
            sample = data_loader.data[sample_id]
            local_entity_row = local_entities[batch_index]
            query_mask = query_entities[batch_index]
            answer_dist = answer_dists[batch_index]
            g2l = data_loader.global2local_entity_maps[sample_id]


            if args.fixed_candidate_file is not None:
                candidate_answers = select_fixed_candidate_answers(
                    extractor, data_loader, sample_id, local_entity_row, query_mask,
                    answer_dist, pred_dist[batch_index],
                    _fixed_records.get(question_id, []), args.top_k_answers,
                )
            else:
                candidate_answers = select_candidate_answers(
                    local_entity_row, query_mask, answer_dist, pred_dist[batch_index],
                    pad_entity_id, args.answer_mode, args.top_k_answers, args.min_answer_prob,
                )
            if not candidate_answers:
                no_answer += 1

            rog_record = rog_graphs.get(question_id)
            if rog_record is None:
                no_rog_graph += 1
                outputs.append({"id": question_id, "question": sample.get("question"), "reasoning_paths": []})
                continue

            graph = build_rog_graph(rog_record["graph"])
            query_nodes = [q for q in rog_record["q_entity"] if q in graph]


            answer_name_to_cand = {}
            for cand in candidate_answers:
                name = entity_name(cand["global_id"], id2entity, entity_names)
                if name in graph:
                    answer_name_to_cand.setdefault(name, cand)
            answer_set = set(answer_name_to_cand.keys())


            score_cache = {}

            def score_fn(name):
                if name in score_cache:
                    return score_cache[name]
                value = args.unknown_node_score
                for gid in extractor.entity_to_global_ids(name):
                    if gid in g2l:
                        value = float(scores_1d[g2l[gid]])
                        break
                score_cache[name] = value
                return value


            pair_paths = {name: [] for name in answer_set}
            if query_nodes and answer_set:
                for q in query_nodes:
                    if args.search_alg == "beam":
                        found = beam_rog_ksp(
                            graph, q, answer_set, score_fn, max_hops,
                            args.path_score_eps, args.length_penalty, args.score_answer_node,
                            args.k_shortest, args.beam_size,
                        )
                    elif args.search_alg == "random_walk":
                        found = random_walk_rog(
                            graph, q, answer_set, score_fn, max_hops,
                            args.path_score_eps, args.length_penalty, args.score_answer_node,
                            args.k_shortest, args.num_walks, args.walk_temperature,
                        )
                    else:
                        found = dijkstra_rog_ksp(
                            graph, q, answer_set, score_fn, max_hops,
                            args.path_score_eps, args.length_penalty, args.score_answer_node,
                            args.k_shortest,
                        )
                    for answer_name, plist in found.items():
                        for cost, node_seq, rel_seq in plist:
                            pair_paths[answer_name].append((cost, node_seq, rel_seq, q))

            reasoning_paths = []
            seen = set()
            for answer_name in answer_set:
                paths = pair_paths.get(answer_name, [])

                if args.paths_per_answer > 0:
                    paths = paths[: args.paths_per_answer]
                cand = answer_name_to_cand[answer_name]
                for cost, node_seq, rel_seq, q in paths:
                    if len(node_seq) < 2:
                        continue
                    path_str = triples_path_to_string(node_seq, rel_seq)
                    if not path_str or path_str in seen:
                        continue
                    seen.add(path_str)
                    node_scores = [float(score_fn(n)) for n in node_seq]
                    reasoning_paths.append({
                        "path": path_str,
                        "path_cost": float(cost),
                        "num_hops": len(rel_seq),
                        "source": q,
                        "answer_entity": answer_name,
                        "answer_entity_id": int(cand["global_id"]),
                        "answer_pred_prob": cand.get("pred_prob"),
                        "answer_is_gold": cand.get("is_gold"),
                        "node_relevance_scores": node_scores,
                    })

            reasoning_paths.sort(key=lambda item: item["path_cost"])
            if args.top_k_paths > 0:
                reasoning_paths = reasoning_paths[: args.top_k_paths]
            if not reasoning_paths:
                no_path += 1
            total_paths += len(reasoning_paths)

            outputs.append({
                "id": question_id,
                "question": sample.get("question"),
                "q_entity": rog_record["q_entity"],
                "candidate_answers": [
                    {"entity": entity_name(c["global_id"], id2entity, entity_names),
                     "entity_id": int(c["global_id"]),
                     "pred_prob": c.get("pred_prob"),
                     "is_gold": c.get("is_gold")}
                    for c in candidate_answers
                ],
                "reasoning_paths": reasoning_paths,
            })

    stats = {
        "records": len(outputs),
        "total_paths": total_paths,
        "no_candidate_answer_samples": no_answer,
        "no_path_samples": no_path,
        "no_rog_graph_samples": no_rog_graph,
        "max_hops": max_hops,
    }
    return outputs, stats



_fixed_records = {}


def build_parser():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="model", required=True)
    parser_rearev = subparsers.add_parser("ReaRev")
    create_parser_rearev(parser_rearev)
    add_extraction_args(parser_rearev)
    parser_rearev.add_argument(
        "--unknown_node_score",
        default=0.5,
        type=float,
        help="默认相关性分。",
    )
    parser_rearev.add_argument(
        "--k_shortest",
        default=1,
        type=int,
        help="每对 (q_entity, 答案) 取前 K 条最低代价路径（最短+次短+…）。1=只取最短(原行为)；"
             "2/3 可同时保留 1-hop 与 2-hop，提高召回。",
    )
    parser_rearev.add_argument(
        "--num_walks",
        default=200,
        type=int,
        help="random_walk 每个 q_entity 的游走试验次数（search_alg=random_walk 时生效）。"
             "越大路径越多样，但耗时线性增长。",
    )
    parser_rearev.add_argument(
        "--walk_temperature",
        default=1.0,
        type=float,
        help="random_walk 转移概率温度系数。1.0=按分数比例采样；≤0=贪心取最高分；→∞=均匀随机。",
    )

    for action in parser_rearev._actions:
        if hasattr(action, "option_strings") and "--search_alg" in action.option_strings:
            action.choices = list(action.choices or []) + ["random_walk"]
            break
    parser_rearev.set_defaults(search_alg="dijkstra")
    return parser


def main():
    global _fixed_records
    parser = build_parser()
    args = parser.parse_args()
    if args.search_alg not in ("dijkstra", "beam", "random_walk"):
        raise ValueError(
            "extract_rog_graph_relevance_paths.py 只实现了 --search_alg dijkstra / beam / random_walk；"
        )
    args.use_cuda = torch.cuda.is_available()
    if args.split in ("valid", "test"):
        args.is_eval = True
    args.train_path_label_file = None
    args.valid_path_label_file = None

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    logger = create_logger(args)
    extractor = PathExtractor(args=vars(args), model_name=args.model_name, logger=logger)
    if args.load_experiment is None:
        raise ValueError("--load_experiment is required")
    ckpt_path = os.path.join(args.checkpoint_dir, args.load_experiment)
    print("Loading checkpoint from {}".format(ckpt_path))
    extractor.load_ckpt(ckpt_path)

    data_loader = getattr(extractor, "{}_data".format(args.split))

    if args.fixed_candidate_file is not None:
        _fixed_records = load_fixed_candidate_records(args.fixed_candidate_file, data_loader)

    outputs, stats = extract(extractor, data_loader, args)

    output_dir = os.path.dirname(args.output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as fout:
        for record in outputs:
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        "Done. records={}, total_paths={}, no_candidate_answer_samples={}, "
        "no_path_samples={}, no_rog_graph_samples={}, max_hops={}, output={}".format(
            stats["records"], stats["total_paths"], stats["no_candidate_answer_samples"],
            stats["no_path_samples"], stats["no_rog_graph_samples"], stats["max_hops"],
            args.output_file,
        )
    )


if __name__ == "__main__":
    main()
