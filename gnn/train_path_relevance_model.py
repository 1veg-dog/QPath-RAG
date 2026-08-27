import argparse
import json
import math
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.optim.lr_scheduler import ExponentialLR
import torch.optim as optim
from tqdm import tqdm

from dataset_load import load_data

from models.ReaRev.rearev import ReaRev
from parsing import create_parser_rearev
from utils import create_logger



VALID_LABELS = {"necessary", "useful", "misleading", "noisy"}

DEFAULT_LABEL_TARGETS = {
    "necessary": 1.0,
    "useful": 0.7,
    "misleading": 0.0,
    "noisy": 0.1,
}
DEFAULT_LABEL_WEIGHTS = {
    "necessary": 1.0,
    "useful": 0.75,
    "misleading": 2.0,
    "noisy": 1.0,
}
def parse_label_map(value, defaults):
    result = dict(defaults)
    if value is None or value == "":
        return result
    for item in value.split(","):
        if not item.strip():
            continue
        if ":" not in item:
            raise ValueError("label map item must be LABEL:VALUE, got {}".format(item))
        label, raw_score = item.split(":", 1)
        label = label.strip().lower()
        if label not in VALID_LABELS:
            raise ValueError("unknown path label: {}".format(label))
        result[label] = float(raw_score)
    return result


def read_jsonl(path):
    with open(path, encoding="utf-8") as fin:
        for line_num, line in enumerate(fin, start=1):
            if not line.strip():
                continue
            try:
                yield line_num, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError("malformed jsonl line {} in {}: {}".format(line_num, path, exc))


def load_labeled_paths(path):
    records = {}
    if path is None:
        return records
    for _, record in read_jsonl(path):
        sample_id = record.get("sample_id", record.get("id"))
        if sample_id is None:
            continue
        paths = record.get("candidate_paths", [])
        if not isinstance(paths, list):
            continue
        labeled_paths = []
        for fallback_id, path_item in enumerate(paths):
            if not isinstance(path_item, dict):
                continue
            label = str(path_item.get("label", "")).strip().lower()
            if label not in VALID_LABELS:
                continue
            item = dict(path_item)
            item["path_id"] = item.get("path_id", fallback_id)
            item["label"] = label
            labeled_paths.append(item)
        if labeled_paths:
            records[str(sample_id)] = labeled_paths
    return records


class SemanticRelevanceModel(nn.Module):
    """Two-layer MLP implementing the relevance model"""

    ACTIVATIONS = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "tanh": nn.Tanh,
    }

    def __init__(self, input_dim, hidden_dim, activation="relu"):
        super().__init__()
        if activation not in self.ACTIVATIONS:
            raise ValueError("unsupported path model activation: {}".format(activation))

        # W_1 h_v + b_1
        self.hidden_layer = nn.Linear(input_dim, hidden_dim)
        self.activation = self.ACTIVATIONS[activation]()
        # w_2^T phi(.) - b_2;
        self.output_weight = nn.Linear(hidden_dim, 1, bias=False)
        self.output_bias = nn.Parameter(torch.zeros(1))

    def forward(self, node_embeddings):
        hidden = self.activation(self.hidden_layer(node_embeddings))
        return self.output_weight(hidden) - self.output_bias


class TrainerPathRelevanceModel(object):
    def __init__(self, args, model_name, logger=None):
        self.args = args
        self.logger = logger
        self.device = torch.device("cuda" if args["use_cuda"] else "cpu")
        self.learning_rate = args["lr"]
        self.decay_rate = args.get("decay_rate", 0.98)
        self.test_batch_size = args["test_batch_size"]
        self.best_h1 = 0.0
        self.best_mrr = 0.0
        self.label_targets = parse_label_map(args["path_label_targets"], DEFAULT_LABEL_TARGETS)
        self.label_weights = parse_label_map(args["path_label_weights"], DEFAULT_LABEL_WEIGHTS)
        self.positive_threshold = args["path_positive_threshold"]
        self.score_eps = args["path_score_eps"]
        self.freeze_backbone = args.get("freeze_backbone", False)
        self.load_data(args, args["lm"])
        self.load_entity_name_aliases()
        self.load_path_labels()

        if model_name == "ReaRev":
            self.model = ReaRev(self.args, len(self.entity2id), self.num_kb_relation, self.num_word)
        elif model_name == "NSM":
            self.model = NSM(self.args, len(self.entity2id), self.num_kb_relation, self.num_word)
        elif model_name == "GraftNet":
            self.model = GraftNet(self.args, len(self.entity2id), self.num_kb_relation, self.num_word)
        else:
            raise ValueError("unsupported model_name for path-label training: {}".format(model_name))

        if args["relation_word_emb"]:
            self.model.encode_rel_texts(self.rel_texts, self.rel_texts_inv)

        self.model.to(self.device)
        path_model_hidden_dim = args.get("path_model_hidden_dim", 0)
        if path_model_hidden_dim <= 0:
            path_model_hidden_dim = self.model.entity_dim
        self.path_model = SemanticRelevanceModel(
            input_dim=self.model.entity_dim,
            hidden_dim=path_model_hidden_dim,
            activation=args.get("path_model_activation", "relu"),
        ).to(self.device)
        self.load_pretrain()
        if self.freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False
            self.logger.info("Backbone frozen: only path_model parameters will be trained.")
        self.optim_def()

        self.num_relation = self.num_kb_relation
        self.num_entity = len(self.entity2id)
        self.num_word = len(self.word2id)
        print("Entity: {}, Relation: {}, Word: {}".format(self.num_entity, self.num_relation, self.num_word))

    def optim_def(self):
        trainable = list(filter(lambda p: p.requires_grad, self.model.parameters()))
        trainable.extend(filter(lambda p: p.requires_grad, self.path_model.parameters()))
        self.trainable_params = trainable
        self.optim_model = optim.Adam(trainable, lr=self.learning_rate)
        if self.decay_rate > 0:
            self.scheduler = ExponentialLR(self.optim_model, self.decay_rate)

    def load_data(self, args, tokenize):
        if args["model_name"] == "GraftNet":
            dataset = load_data_graft(args, tokenize)
        else:
            dataset = load_data(args, tokenize)
        self.train_data = dataset["train"]
        self.valid_data = dataset["valid"]
        self.test_data = dataset["test"]
        self.entity2id = dataset["entity2id"]
        self.relation2id = dataset["relation2id"]
        self.word2id = dataset["word2id"]
        self.num_word = dataset["num_word"]
        self.num_kb_relation = self.test_data.num_kb_relation
        self.rel_texts = dataset["rel_texts"]
        self.rel_texts_inv = dataset["rel_texts_inv"]

    def resolve_existing_path(self, path):
        if path is None:
            return None

        candidate_paths = [path]
        if not os.path.isabs(path):
            script_dir = os.path.dirname(os.path.abspath(__file__))
            repo_root = os.path.dirname(script_dir)
            candidate_paths.extend(
                [
                    os.path.join(os.getcwd(), path),
                    os.path.join(script_dir, path),
                    os.path.join(repo_root, path),
                ]
            )

        for candidate_path in candidate_paths:
            if candidate_path and os.path.exists(candidate_path):
                return candidate_path
        return None

    def add_name_alias(self, name, global_id):
        if name is None or global_id is None:
            return
        name = str(name).strip()
        if not name:
            return
        self.name_to_global_ids[name].append(global_id)
        self.lower_name_to_global_ids[name.lower()].append(global_id)

    def load_entity_name_aliases(self):
        self.name_to_global_ids = defaultdict(list)
        self.lower_name_to_global_ids = defaultdict(list)

        for entity_key, global_id in self.entity2id.items():
            self.add_name_alias(entity_key, global_id)

        alias_file = self.resolve_existing_path(self.args.get("entity_name_file"))
        if alias_file is None:
            self.logger.info("No entity name alias file loaded.")
            return

        with open(alias_file, encoding="utf-8") as fin:
            entity_names = json.load(fin)

        loaded_aliases = 0
        for mid, name in entity_names.items():
            global_id = None
            if mid in self.entity2id:
                global_id = self.entity2id[mid]
            elif str(mid) in self.entity2id:
                global_id = self.entity2id[str(mid)]
            else:
                try:
                    mid_int = int(mid)
                    if mid_int in self.entity2id:
                        global_id = self.entity2id[mid_int]
                    else:
                        global_id = mid_int
                except (TypeError, ValueError):
                    global_id = None

            if global_id is None:
                continue
            self.add_name_alias(name, global_id)
            loaded_aliases += 1

        for alias_map in (self.name_to_global_ids, self.lower_name_to_global_ids):
            for name, ids in list(alias_map.items()):
                alias_map[name] = list(dict.fromkeys(ids))

        self.logger.info(
            "Loaded entity name aliases from %s: names=%s aliases=%s",
            alias_file,
            len(self.name_to_global_ids),
            loaded_aliases,
        )

    def load_path_labels(self):
        self.train_path_records = load_labeled_paths(self.args["train_path_label_file"])
        valid_file = self.args.get("valid_path_label_file")
        self.valid_path_records = load_labeled_paths(valid_file) if valid_file else self.train_path_records
        self.logger.info(
            "Loaded path labels: train_records=%s valid_records=%s",
            len(self.train_path_records),
            len(self.valid_path_records),
        )
        self.logger.info(
            "Matched path labels: train_samples=%s valid_samples=%s",
            self.count_matched_samples(self.train_data, self.train_path_records),
            self.count_matched_samples(self.valid_data, self.valid_path_records),
        )

    @staticmethod
    def count_matched_samples(data_loader, path_records):
        if data_loader is None:
            return 0
        return sum(1 for sample_id in data_loader.question_id if str(sample_id) in path_records)

    @staticmethod
    def get_matched_sample_indices(data_loader, path_records):
        if data_loader is None:
            return np.array([], dtype=int)
        return np.array(
            [
                sample_index
                for sample_index, question_id in enumerate(data_loader.question_id)
                if str(question_id) in path_records
            ],
            dtype=int,
        )

    def load_pretrain(self):
        if self.args["load_experiment"] is not None:
            ckpt_path = os.path.join(self.args["checkpoint_dir"], self.args["load_experiment"])
            print("Load ckpt from", ckpt_path)
            self.load_ckpt(ckpt_path)

    def entity_to_global_ids(self, entity):
        if isinstance(entity, dict):
            for key in ("text", "kb_id", "id"):
                if key in entity:
                    return self.entity_to_global_ids(entity[key])
            return []
        if entity in self.entity2id:
            return [self.entity2id[entity]]
        if str(entity) in self.entity2id:
            return [self.entity2id[str(entity)]]

        entity_name = str(entity).strip()
        if entity_name in self.name_to_global_ids:
            return self.name_to_global_ids[entity_name]
        entity_name_lower = entity_name.lower()
        if entity_name_lower in self.lower_name_to_global_ids:
            return self.lower_name_to_global_ids[entity_name_lower]

        try:
            entity_int = int(entity)
            if entity_int in self.entity2id:
                return [self.entity2id[entity_int]]
            return [entity_int]
        except (TypeError, ValueError):
            return []

    def get_path_node_refs(self, data_loader, sample_id, path_item):
        nodes = path_item.get("nodes")
        if not isinstance(nodes, list) or len(nodes) == 0:
            return [], {"mapped": 0, "unmapped": 0}

        g2l = data_loader.global2local_entity_maps[sample_id]
        query_entity_mask = data_loader.query_entities[sample_id]
        answer_entity_mask = data_loader.answer_dists[sample_id]
        node_refs = []
        mapped_nodes = 0
        unmapped_nodes = 0
        for node_index, node in enumerate(nodes):
            if node_index == 0 and not self.args["path_score_include_source"]:
                continue
            global_ids = self.entity_to_global_ids(node)
            global_id = next((candidate_id for candidate_id in global_ids if candidate_id in g2l), None)
            if global_id is None:
                unmapped_nodes += 1
                continue
            local_id = g2l[global_id]
            if self.args["path_score_skip_query_entities"] and query_entity_mask[local_id] > 0:
                continue
            if not self.args.get("path_score_include_answer", False) and answer_entity_mask[local_id] > 0:
                continue
            node_refs.append((node_index, local_id))
            mapped_nodes += 1
        return node_refs, {"mapped": mapped_nodes, "unmapped": unmapped_nodes}

    def compute_relevance_scores(self):
        if not hasattr(self.model, "reasoning") or not hasattr(self.model.reasoning, "local_entity_emb"):
            raise RuntimeError("model does not expose reasoning.local_entity_emb for path relevance supervision")
        # s_v = sigmoid(w_2^T phi(W_1 h_v + b_1) - b_2)
        logits = self.path_model(self.model.reasoning.local_entity_emb).squeeze(-1)
        return torch.sigmoid(logits).clamp(self.score_eps, 1.0 - self.score_eps)

    def score_path(self, relevance_scores, batch_index, node_refs):
        scores = []
        for _, local_id in node_refs:
            scores.append(relevance_scores[batch_index, local_id])
        if not scores:
            return None
        score_tensor = torch.stack(scores).clamp(self.score_eps, 1.0 - self.score_eps)
        if self.args["path_score_pool"] == "min":
            path_score = torch.min(score_tensor)
        elif self.args["path_score_pool"] == "last":
            path_score = score_tensor[-1]
        elif self.args["path_score_pool"] == "geom":
            path_score = torch.exp(torch.mean(torch.log(score_tensor)))
        elif self.args["path_score_pool"] == "logsum":
            path_score = torch.sum(torch.log(score_tensor))
        else:
            path_score = torch.mean(score_tensor)
        return path_score, score_tensor

    def build_path_supervision(self, data_loader, path_records, sample_ids, relevance_scores):
        path_scores = []
        node_scores = []
        node_targets = []
        node_weights = []
        targets = []
        weights = []
        group_ids = []
        label_names = []
        stats = {
            "skipped_paths": 0,
            "mapped_path_nodes": 0,
            "unmapped_path_nodes": 0,
            "positive_path_samples": 0,
            "no_positive_path_samples": 0,
        }

        for batch_index, sample_id in enumerate(sample_ids):
            question_id = str(data_loader.question_id[sample_id])
            sample_paths = path_records.get(question_id, [])
            if not sample_paths:
                continue

            has_positive_path = any(
                self.label_targets[path_item["label"]] >= self.positive_threshold
                for path_item in sample_paths
            )
            if not has_positive_path:
                stats["no_positive_path_samples"] += 1
                continue
            stats["positive_path_samples"] += 1

            for path_item in sample_paths:
                node_refs, map_stats = self.get_path_node_refs(data_loader, sample_id, path_item)
                stats["mapped_path_nodes"] += map_stats["mapped"]
                stats["unmapped_path_nodes"] += map_stats["unmapped"]
                score = self.score_path(relevance_scores, batch_index, node_refs)
                if score is None:
                    stats["skipped_paths"] += 1
                    continue
                path_score, per_node_scores = score
                label = path_item["label"]
                target = self.label_targets[label]
                weight = self.label_weights[label]
                path_scores.append(path_score)
                node_scores.extend(per_node_scores.unbind())
                node_targets.extend([target] * per_node_scores.numel())
                node_weights.extend([weight] * per_node_scores.numel())
                targets.append(target)
                weights.append(weight)
                group_ids.append(question_id)
                label_names.append(label)

        if not path_scores:
            return None, stats

        path_scores = torch.stack(path_scores)
        if self.args["path_score_pool"] != "logsum":
            path_scores = path_scores.clamp(self.score_eps, 1.0 - self.score_eps)
        node_scores = torch.stack(node_scores).clamp(self.score_eps, 1.0 - self.score_eps)
        node_targets = torch.tensor(node_targets, dtype=torch.float32, device=self.device)
        node_weights = torch.tensor(node_weights, dtype=torch.float32, device=self.device)
        targets = torch.tensor(targets, dtype=torch.float32, device=self.device)
        weights = torch.tensor(weights, dtype=torch.float32, device=self.device)
        return {
            "scores": path_scores,
            "node_scores": node_scores,
            "node_targets": node_targets,
            "node_weights": node_weights,
            "targets": targets,
            "weights": weights,
            "group_ids": group_ids,
            "labels": label_names,
        }, stats

    def compute_path_loss(self, supervision):
        node_scores = supervision["node_scores"]
        node_targets = supervision["node_targets"]
        node_weights = supervision["node_weights"]
        bce = F.binary_cross_entropy(node_scores, node_targets, weight=node_weights, reduction="sum")
        loss = bce / torch.clamp(torch.sum(node_weights), min=1.0)

        if self.args["path_ranking_loss_weight"] <= 0:
            return loss

        scores = supervision["scores"]
        rank_losses = []
        by_group = defaultdict(list)
        for index, group_id in enumerate(supervision["group_ids"]):
            by_group[group_id].append(index)
        for indices in by_group.values():
            target_values = supervision["targets"][indices]
            score_values = scores[indices]
            pos_scores = score_values[target_values >= self.positive_threshold]
            neg_scores = score_values[target_values < self.positive_threshold]
            if pos_scores.numel() == 0 or neg_scores.numel() == 0:
                continue
            margins = self.args["path_ranking_margin"] - pos_scores.unsqueeze(1) + neg_scores.unsqueeze(0)
            rank_losses.append(torch.relu(margins).mean())
        if rank_losses:
            loss = loss + self.args["path_ranking_loss_weight"] * torch.stack(rank_losses).mean()
        return loss

    def path_metrics(
        self,
        all_scores,
        all_targets,
        all_groups,
        all_losses,
        skipped_paths,
        no_positive_path_samples,
        mapped_path_nodes,
        unmapped_path_nodes,
        all_answer_losses=None,
        all_path_losses=None,
    ):
        all_answer_losses = all_answer_losses or []
        all_path_losses = all_path_losses or []
        if not all_scores:
            return {
                "loss": float(np.mean(all_losses)) if all_losses else 0.0,
                "answer_loss": float(np.mean(all_answer_losses)) if all_answer_losses else 0.0,
                "path_loss": float(np.mean(all_path_losses)) if all_path_losses else 0.0,
                "h1": 0.0,
                "mrr": 0.0,
                "path_acc": 0.0,
                "num_paths": 0,
                "num_positive": 0,
                "skipped_paths": skipped_paths,
                "no_positive_path_samples": no_positive_path_samples,
                "mapped_path_nodes": mapped_path_nodes,
                "unmapped_path_nodes": unmapped_path_nodes,
            }

        score_array = np.asarray(all_scores)
        target_array = np.asarray(all_targets)
        pred_positive = score_array >= self.args["path_score_threshold"]
        gold_positive = target_array >= self.positive_threshold
        path_acc = float(np.mean(pred_positive == gold_positive))

        by_group = defaultdict(list)
        for score, target, group_id in zip(all_scores, all_targets, all_groups):
            by_group[group_id].append((score, target))

        h1_values = []
        rr_values = []
        for items in by_group.values():
            ranked = sorted(items, key=lambda x: x[0], reverse=True)
            positives = [i for i, (_, target) in enumerate(ranked) if target >= self.positive_threshold]
            if not positives:
                continue
            h1_values.append(float(ranked[0][1] >= self.positive_threshold))
            rr_values.append(1.0 / (positives[0] + 1))

        return {
            "loss": float(np.mean(all_losses)) if all_losses else 0.0,
            "answer_loss": float(np.mean(all_answer_losses)) if all_answer_losses else 0.0,
            "path_loss": float(np.mean(all_path_losses)) if all_path_losses else 0.0,
            "h1": float(np.mean(h1_values)) if h1_values else 0.0,
            "mrr": float(np.mean(rr_values)) if rr_values else 0.0,
            "path_acc": path_acc,
            "num_paths": int(len(all_scores)),
            "num_positive": int(np.sum(gold_positive)),
            "skipped_paths": skipped_paths,
            "no_positive_path_samples": no_positive_path_samples,
            "mapped_path_nodes": mapped_path_nodes,
            "unmapped_path_nodes": unmapped_path_nodes,
        }

    def train(self, start_epoch, end_epoch):
        eval_every = self.args["eval_every"]
        print("Start Path Relevance Model Training------------------")
        for epoch in range(start_epoch, end_epoch + 1):
            st = time.time()
            train_metrics = self.train_epoch()

            if self.decay_rate > 0:
                self.scheduler.step()

            self.logger.info(
                "Epoch: {}, loss : {:.4f}, time: {}".format(
                    epoch + 1, train_metrics["loss"], time.time() - st
                )
            )
            self.logger.info(
                "Training answer_loss : {:.4f}, path_loss : {:.4f}".format(
                    train_metrics["answer_loss"],
                    train_metrics["path_loss"],
                )
            )
            self.logger.info(
                "Training path_h1 : {:.4f}, path_mrr : {:.4f}, path_acc : {:.4f}, paths : {}, skipped_paths : {}, no_positive_path_samples : {}, mapped_path_nodes : {}, unmapped_path_nodes : {}".format(
                    train_metrics["h1"],
                    train_metrics["mrr"],
                    train_metrics["path_acc"],
                    train_metrics["num_paths"],
                    train_metrics["skipped_paths"],
                    train_metrics["no_positive_path_samples"],
                    train_metrics["mapped_path_nodes"],
                    train_metrics["unmapped_path_nodes"],
                )
            )

            if (epoch + 1) % eval_every == 0:
                eval_metrics = self.evaluate_paths(self.valid_data, self.valid_path_records, self.test_batch_size)
                self.logger.info(
                    "EVAL LOSS: {:.4f}, ANSWER LOSS: {:.4f}, PATH LOSS: {:.4f}, H1: {:.4f}, MRR: {:.4f}, ACC: {:.4f}, PATHS: {}, POS: {}, SKIPPED: {}, NO_POS_PATH_SAMPLES: {}, MAPPED_PATH_NODES: {}, UNMAPPED_PATH_NODES: {}".format(
                        eval_metrics["loss"],
                        eval_metrics["answer_loss"],
                        eval_metrics["path_loss"],
                        eval_metrics["h1"],
                        eval_metrics["mrr"],
                        eval_metrics["path_acc"],
                        eval_metrics["num_paths"],
                        eval_metrics["num_positive"],
                        eval_metrics["skipped_paths"],
                        eval_metrics["no_positive_path_samples"],
                        eval_metrics["mapped_path_nodes"],
                        eval_metrics["unmapped_path_nodes"],
                    )
                )
                if epoch > self.args["warmup_epoch"]:
                    if eval_metrics["h1"] > self.best_h1:
                        self.best_h1 = eval_metrics["h1"]
                        self.save_ckpt("path-h1", epoch + 1, eval_metrics)
                        self.logger.info("BEST EVAL PATH H1: {:.4f}".format(eval_metrics["h1"]))
                    if eval_metrics["mrr"] > self.best_mrr:
                        self.best_mrr = eval_metrics["mrr"]
                        self.save_ckpt("path-mrr", epoch + 1, eval_metrics)
                        self.logger.info("BEST EVAL PATH MRR: {:.4f}".format(eval_metrics["mrr"]))

        self.save_ckpt("path-final", end_epoch + 1, None)
        self.logger.info("Path Relevance model Train Done!")
        print("End Path Relevance model Training------------------")

    def train_epoch(self):
        if self.freeze_backbone:
            self.model.eval()
        else:
            self.model.train()
        self.path_model.train()
        self.train_data.reset_batches(is_sequential=False)
        if self.args.get("train_labeled_only"):
            labeled_sample_ids = self.get_matched_sample_indices(self.train_data, self.train_path_records)
            if len(labeled_sample_ids) == 0:
                raise ValueError("No train samples matched --train_path_label_file.")
            self.train_data.batches = np.random.permutation(labeled_sample_ids)
        num_epoch = math.ceil(len(self.train_data.batches) / self.args["batch_size"])
        all_scores, all_targets, all_groups, all_losses = [], [], [], []
        all_answer_losses, all_path_losses = [], []
        skipped_paths = 0
        no_positive_path_samples = 0
        mapped_path_nodes = 0
        unmapped_path_nodes = 0

        for iteration in tqdm(range(num_epoch)):
            batch = self.train_data.get_batch(iteration, self.args["batch_size"], self.args["fact_drop"])
            sample_ids = self.train_data.sample_ids
            self.optim_model.zero_grad()
            if self.freeze_backbone:
                with torch.no_grad():
                    answer_loss, _, _, _ = self.model(batch, training=False)
            else:
                answer_loss, _, _, _ = self.model(batch, training=False)
            relevance_scores = self.compute_relevance_scores()   ###
            supervision, batch_stats = self.build_path_supervision(
                self.train_data,
                self.train_path_records,
                sample_ids,
                relevance_scores,
            )
            skipped_paths += batch_stats["skipped_paths"]
            no_positive_path_samples += batch_stats["no_positive_path_samples"]
            mapped_path_nodes += batch_stats["mapped_path_nodes"]
            unmapped_path_nodes += batch_stats["unmapped_path_nodes"]

            if self.freeze_backbone:
                loss = torch.zeros((), dtype=answer_loss.dtype, device=self.device)
            else:
                loss = self.args["answer_node_loss_weight"] * answer_loss
            path_loss = None
            if supervision is not None:
                path_loss = self.compute_path_loss(supervision)
                loss = loss + self.args["path_loss_weight"] * path_loss
            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.trainable_params, self.args["gradient_clip"])
                self.optim_model.step()

            if not self.freeze_backbone or path_loss is not None:
                all_losses.append(loss.item())
            all_answer_losses.append(answer_loss.item())
            if path_loss is not None:
                all_path_losses.append(path_loss.item())
                all_scores.extend(supervision["scores"].detach().cpu().tolist())
                all_targets.extend(supervision["targets"].detach().cpu().tolist())
                all_groups.extend(supervision["group_ids"])

        return self.path_metrics(
            all_scores,
            all_targets,
            all_groups,
            all_losses,
            skipped_paths,
            no_positive_path_samples,
            mapped_path_nodes,
            unmapped_path_nodes,
            all_answer_losses,
            all_path_losses,
        )

    def evaluate_paths(self, data_loader, path_records, test_batch_size=20):
        self.model.eval()
        self.path_model.eval()
        data_loader.reset_batches(is_sequential=True)
        num_epoch = math.ceil(data_loader.num_data / test_batch_size)
        all_scores, all_targets, all_groups, all_losses = [], [], [], []
        all_answer_losses, all_path_losses = [], []
        skipped_paths = 0
        no_positive_path_samples = 0
        mapped_path_nodes = 0
        unmapped_path_nodes = 0

        for iteration in tqdm(range(num_epoch)):
            batch = data_loader.get_batch(iteration, test_batch_size, fact_dropout=0.0)
            sample_ids = data_loader.sample_ids
            with torch.no_grad():
                answer_loss, _, _, _ = self.model(batch, training=False)
                relevance_scores = self.compute_relevance_scores()
                supervision, batch_stats = self.build_path_supervision(
                    data_loader,
                    path_records,
                    sample_ids,
                    relevance_scores,
                )
                skipped_paths += batch_stats["skipped_paths"]
                no_positive_path_samples += batch_stats["no_positive_path_samples"]
                mapped_path_nodes += batch_stats["mapped_path_nodes"]
                unmapped_path_nodes += batch_stats["unmapped_path_nodes"]

                if self.freeze_backbone:
                    loss = torch.zeros((), dtype=answer_loss.dtype, device=self.device)
                else:
                    loss = self.args["answer_node_loss_weight"] * answer_loss
                path_loss = None
                if supervision is not None:
                    path_loss = self.compute_path_loss(supervision)
                    loss = loss + self.args["path_loss_weight"] * path_loss
            all_losses.append(loss.item())
            all_answer_losses.append(answer_loss.item())
            if path_loss is not None:
                all_path_losses.append(path_loss.item())
                all_scores.extend(supervision["scores"].detach().cpu().tolist())
                all_targets.extend(supervision["targets"].detach().cpu().tolist())
                all_groups.extend(supervision["group_ids"])

        return self.path_metrics(
            all_scores,
            all_targets,
            all_groups,
            all_losses,
            skipped_paths,
            no_positive_path_samples,
            mapped_path_nodes,
            unmapped_path_nodes,
            all_answer_losses,
            all_path_losses,
        )

    def save_ckpt(self, reason="path-h1", epoch=None, metrics=None):
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "path_model_state_dict": self.path_model.state_dict(),
            "optimizer_state_dict": self.optim_model.state_dict(),
            "epoch": epoch,
            "path_label_targets": self.label_targets,
            "path_label_weights": self.label_weights,
            "answer_node_loss_weight": self.args["answer_node_loss_weight"],
            "path_loss_weight": self.args["path_loss_weight"],
            "freeze_backbone": self.freeze_backbone,
            "path_model_hidden_dim": self.path_model.hidden_layer.out_features,
            "path_model_activation": self.args.get("path_model_activation", "relu"),
            "metrics": metrics,
        }
        model_name = os.path.join(
            self.args["checkpoint_dir"],
            "{}-{}.ckpt".format(self.args["experiment_name"], reason),
        )
        torch.save(checkpoint, model_name)
        print("Best {}, save model as {}".format(reason, model_name))

    def load_ckpt(self, filename):
        checkpoint = torch.load(filename, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        if "path_model_state_dict" in checkpoint:
            try:
                self.path_model.load_state_dict(checkpoint["path_model_state_dict"], strict=True)
            except RuntimeError as exc:
                raise ValueError(
                    "The checkpoint path model is incompatible"
                ) from exc


def add_path_label_args(parser):
    parser.add_argument("--train_path_label_file", required=True, type=str)
    parser.add_argument("--valid_path_label_file", default=None, type=str)
    parser.add_argument("--entity_name_file", default="../llm/entities_names.json", type=str)
    parser.add_argument(
        "--path_label_targets",
        default="necessary:1.0,useful:0.7,misleading:0.0,noisy:0.1",
        type=str,
        help="LLM label to sigmoid relevance target mapping.",
    )
    parser.add_argument(
        "--path_label_weights",
        default="necessary:1.0,useful:0.75,misleading:2.0,noisy:1.0",
        type=str,
        help="LLM label to loss weight mapping.",
    )
    parser.add_argument("--path_positive_threshold", default=0.5, type=float)
    parser.add_argument("--path_score_threshold", default=-0.7, type=float)
    parser.add_argument("--path_score_eps", default=1e-6, type=float)
    parser.add_argument(
        "--path_model_hidden_dim",
        default=0,
        type=int,
        help="Hidden size of the two-layer relevance MLP; <= 0 uses model.entity_dim.",
    )
    parser.add_argument(
        "--path_model_activation",
        default="relu",
        choices=["relu", "gelu", "tanh"],
        help="Nonlinear activation phi used by the relevance MLP.",
    )
    parser.add_argument(
        "--path_score_pool",
        default="logsum",
        choices=["mean", "min", "last", "geom", "logsum"],
        help="Aggregate node relevance scores along a path; logsum computes sum(log(s_v)).",
    )
    parser.add_argument("--path_score_include_source", action="store_true")
    parser.add_argument("--path_score_include_answer", default=True, type=str2bool,
                        help="Include answer/terminal nodes in path scoring. Required for 1-hop paths to receive any supervision signal.")
    parser.add_argument("--path_score_skip_query_entities", default=False, type=str2bool)
    parser.add_argument("--train_labeled_only", default=False, type=str2bool)
    parser.add_argument(
        "--freeze_backbone",
        default=False,
        type=str2bool,
        help="Freeze the GNN backbone and train only the independent path relevance model.",
    )
    parser.add_argument("--answer_node_loss_weight", default=1.0, type=float)
    parser.add_argument("--path_loss_weight", default=1.0, type=float)
    parser.add_argument("--path_ranking_loss_weight", default=0.5, type=float)
    parser.add_argument("--path_ranking_margin", default=0, type=float)


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("yes", "true", "t", "y", "1"):
        return True
    if value in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def build_parser():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(help="Path relevance model GNN training", dest="model")

    parser_rearev = subparsers.add_parser("ReaRev")
    create_parser_rearev(parser_rearev)
    add_path_label_args(parser_rearev)



    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.use_cuda = torch.cuda.is_available()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not args.experiment_name:
        timestamp = str(int(time.time()))
        args.experiment_name = "{}-{}-path-relevance-model-{}".format(args.name, args.model_name, timestamp)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    logger = create_logger(args)
    trainer = TrainerPathRelevanceModel(args=vars(args), model_name=args.model_name, logger=logger)

    if not args.is_eval:
        trainer.train(0, args.num_epoch - 1)
    else:
        assert args.load_experiment is not None
        ckpt_path = os.path.join(args.checkpoint_dir, args.load_experiment)
        print("Loading pre trained model from {}".format(ckpt_path))
        trainer.load_ckpt(ckpt_path)
        eval_metrics = trainer.evaluate_paths(trainer.valid_data, trainer.valid_path_records, trainer.test_batch_size)
        logger.info(
            "EVAL  : {:.4f}, ANSWER LOSS: {:.4f}, PATH LOSS: {:.4f}, H1: {:.4f}, MRR: {:.4f}, ACC: {:.4f}, PATHS: {}, POS: {}, SKIPPED: {}, NO_POS_PATH_SAMPLES: {}, MAPPED_PATH_NODES: {}, UNMAPPED_PATH_NODES: {}".format(
                eval_metrics["loss"],
                eval_metrics["answer_loss"],
                eval_metrics["path_loss"],
                eval_metrics["h1"],
                eval_metrics["mrr"],
                eval_metrics["path_acc"],
                eval_metrics["num_paths"],
                eval_metrics["num_positive"],
                eval_metrics["skipped_paths"],
                eval_metrics["no_positive_path_samples"],
                eval_metrics["mapped_path_nodes"],
                eval_metrics["unmapped_path_nodes"],
            )
        )


if __name__ == "__main__":
    main()
