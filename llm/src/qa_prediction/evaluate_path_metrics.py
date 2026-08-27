
import argparse
import json
import os
import re
from collections import defaultdict, deque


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



def _strip_filters(s: str) -> str:
    """Remove FILTER(...) clauses, honouring nested parentheses."""
    out, i, n = [], 0, len(s)
    while i < n:
        if s[i:i + 6].upper() == "FILTER":
            j = i + 6
            while j < n and s[j] != "(":
                j += 1
            depth = 0
            while j < n:
                if s[j] == "(":
                    depth += 1
                elif s[j] == ")":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                j += 1
            i = j
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _extract_triples(sparql: str):

    where = re.search(r"WHERE\s*\{(.*)\}", sparql, re.DOTALL)
    body = where.group(1) if where else sparql
    body = _strip_filters(body)
    body = re.sub(r"\bOPTIONAL\b|\bUNION\b|[{}]", " ", body)

    triples, cur, semi_subj = [], [], None
    for tok in body.split():
        if tok == ".":
            if len(cur) >= 3:
                triples.append((cur[0], cur[1], cur[2]))
            cur, semi_subj = [], None
        elif tok == ";":
            if len(cur) >= 3:
                triples.append((cur[0], cur[1], cur[2]))
                semi_subj = cur[0]
            cur = [semi_subj] if semi_subj else []
        else:
            cur.append(tok)
    if len(cur) >= 3:
        triples.append((cur[0], cur[1], cur[2]))

    return [(s, p, o) for s, p, o in triples if p.startswith("ns:")]




def _strip_ns(rel: str) -> str:
    return rel.replace("ns:", "").strip()


# Relations that express type/constraint pins rather than reasoning hops.
CONSTRAINT_RELS = {
    "common.topic.notable_types",
    "common.topic.notable_for",
    "type.object.type",
    "kg.object_profile.prominent_type",
}


def extract_cwq_gold_paths(sparql: str, gold_mode: str = "all"):

    triples = _extract_triples(sparql)
    if not triples:
        return []

    # Directed adjacency: node -> list of (neighbour, relation, traversed_reverse)
    adj = defaultdict(list)
    for s, p, o in triples:
        rel = _strip_ns(p)
        adj[s].append((o, rel, False))   # forward edge s --rel--> o
        adj[o].append((s, rel, True))    # same edge walked backwards

    fixed_entities = [n for n in adj if re.match(r"ns:m\.\w+$", n)]
    if not fixed_entities or "?x" not in adj:
        return []

    paths = []
    for start in fixed_entities:
        prev = {start: None}            # node -> (parent, relation, reverse)
        q = deque([start])
        reached = False
        while q and not reached:
            node = q.popleft()
            for nbr, rel, rev in adj[node]:
                if nbr in prev:
                    continue
                prev[nbr] = (node, rel, rev)
                if nbr == "?x":
                    reached = True
                    break
                q.append(nbr)
        if "?x" not in prev:
            continue
        # Backtrack ?x -> start, then reverse to get topic -> answer order.
        seq = []
        cur = "?x"
        while prev[cur] is not None:
            parent, rel, rev = prev[cur]
            seq.append(rel)
            cur = parent
        seq.reverse()
        if seq:
            paths.append(seq)

    # Drop paths made up entirely of type/constraint pins.
    paths = [p for p in paths if any(r not in CONSTRAINT_RELS for r in p)]

    # Deduplicate while preserving order.
    seen, uniq = set(), []
    for p in paths:
        key = tuple(p)
        if key not in seen:
            seen.add(key)
            uniq.append(p)

    if gold_mode == "main" and uniq:
        longest = max(len(p) for p in uniq)
        uniq = [next(p for p in uniq if len(p) == longest)]
    return uniq


def _webqsp_gold_from_sparql(sparql: str, gold_mode: str = "all"):

    return extract_cwq_gold_paths(sparql, gold_mode)   # identical triple structure


def build_cwq_gold(cwq_file: str, gold_mode: str = "all") -> dict:
    with open(cwq_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    gold = {}
    empty = 0
    for q in data:
        paths = extract_cwq_gold_paths(q.get("sparql", ""), gold_mode)
        gold[q["ID"]] = {
            "paths": paths,
            "compositionality_type": q.get("compositionality_type", "unknown"),
        }
        if not paths:
            empty += 1
    print(f"  Built gold paths for {len(gold)} CWQ questions "
          f"({empty} had no extractable path).")
    return gold


def build_webqsp_gold(webqsp_file: str, gold_mode: str = "all") -> dict:
    with open(webqsp_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    gold = {}
    empty = 0
    for q in data["Questions"]:
        qid = q["QuestionId"]
        paths, seen = [], set()
        for p in q.get("Parses", []):
            chain = p.get("InferentialChain")
            if chain:
                key = tuple(chain)
                if key not in seen:
                    seen.add(key)
                    paths.append(list(chain))
        if gold_mode == "main" and paths:
            longest = max(len(p) for p in paths)
            paths = [next(p for p in paths if len(p) == longest)]
        if not paths:                       # fall back to SPARQL parsing
            for p in q.get("Parses", []):
                for path in _webqsp_gold_from_sparql(p.get("Sparql") or "", gold_mode):
                    key = tuple(path)
                    if key not in seen:
                        seen.add(key)
                        paths.append(path)
        gold[qid] = {"paths": paths, "compositionality_type": "n/a"}
        if not paths:
            empty += 1
    print(f"  Built gold paths for {len(gold)} WebQSP questions "
          f"({empty} had no extractable path).")
    return gold


def load_or_build_gold(args):
    cache = args.gold_cache
    if cache and os.path.exists(cache) and not args.rebuild_gold:
        with open(cache, "r", encoding="utf-8") as f:
            print(f"Loaded cached gold paths: {cache}")
            return json.load(f)

    if args.cwq_file:
        gold = build_cwq_gold(args.cwq_file, args.gold_mode)
    else:
        gold = build_webqsp_gold(args.webqsp_file, args.gold_mode)

    if cache:
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(gold, f, ensure_ascii=False)
        print(f"Saved gold paths cache: {cache}")
    return gold




def parse_predicted_paths(input_text: str):

    m = re.search(r"Reasoning Paths:\s*(.*?)\n\s*Question:", input_text, re.DOTALL)
    if not m:
        return []
    block = m.group(1)
    paths = []
    for line in block.splitlines():
        line = line.strip()
        if not line or "->" not in line:
            continue
        tokens = [t.strip() for t in line.split("->")]
        if len(tokens) < 3:
            continue
        entities = tokens[0::2]
        relations = tokens[1::2]
        paths.append({
            "relations": relations,
            "head": entities[0],
            "tail": entities[-1],
            "entities": entities,
        })
    return paths



class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def learn_reverse_classes(all_predictions, extra_pairs, min_support=2, ratio=0.4):

    uf = UnionFind()

    # pair_rels[(h, t)] = set of relations connecting h -> t
    pair_rels = defaultdict(set)
    for pred in all_predictions:
        for path in pred["paths"]:
            ents, rels = path["entities"], path["relations"]
            for i, r in enumerate(rels):
                h = normalize(ents[i])
                t = normalize(ents[i + 1])
                if h and t:
                    pair_rels[(h, t)].add(r)
                    uf.find(r)               # register

    # Count reverse co-occurrences: r at (h,t) and r2 at (t,h).
    votes = defaultdict(int)
    for (h, t), rels in pair_rels.items():
        back = pair_rels.get((t, h))
        if not back:
            continue
        for r in rels:
            for r2 in back:
                if r != r2:
                    votes[frozenset((r, r2))] += 1

    # Support = how many times each relation participates as a directed pair.
    rel_pair_count = defaultdict(int)
    for (h, t), rels in pair_rels.items():
        for r in rels:
            rel_pair_count[r] += 1

    for pair, v in votes.items():
        r1, r2 = tuple(pair)
        denom = min(rel_pair_count[r1], rel_pair_count[r2]) or 1
        if v >= min_support and v / denom >= ratio:
            uf.union(r1, r2)

    for r1, r2 in extra_pairs:
        uf.union(r1, r2)

    n_classes = len({uf.find(r) for r in uf.parent})
    print(f"  Reverse learner: {len(uf.parent)} relations -> "
          f"{n_classes} equivalence classes "
          f"({len(uf.parent) - n_classes} merges).")
    return uf


def make_canon(uf):
    if uf is None:
        return lambda r: r
    return lambda r: uf.find(r)



def canon_seq(rels, canon):
    return [canon(r) for r in rels]


def ordered_match(pred_rels, gold_rels, canon):
    return canon_seq(pred_rels, canon) == canon_seq(gold_rels, canon)


def set_match(pred_rels, gold_rels, canon):
    return set(canon_seq(pred_rels, canon)) == set(canon_seq(gold_rels, canon))


def jaccard(pred_rels, gold_rels, canon):
    p, g = set(canon_seq(pred_rels, canon)), set(canon_seq(gold_rels, canon))
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    return len(p & g) / len(p | g)


K_VALUES = (1, 3, 5, 10)


def evaluate(predictions, gold_map, canon, dataset_label):

    def fresh():
        return {
            "n": 0,
            "precision_set": 0.0,     # frac of predicted paths matching a gold (set)
            "precision_ord": 0.0,     # frac of predicted paths matching a gold (ordered)
            "coverage": 0.0,          # best Jaccard between any predicted & gold
            "recall@k": {k: 0.0 for k in K_VALUES},   # frac of gold paths hit in top-k
            "hit@k": {k: 0.0 for k in K_VALUES},      # >=1 gold hit in top-k
            "ans_hit@k": {k: 0.0 for k in K_VALUES},  # answer-anchored hit in top-k
        }

    groups = defaultdict(fresh)
    n_no_gold = 0
    per_sample = []

    for pred in predictions:
        gid = pred["id"]
        gentry = gold_map.get(gid)
        if not gentry or not gentry["paths"]:
            n_no_gold += 1
            continue
        gold_paths = gentry["paths"]
        ctype = gentry.get("compositionality_type", "n/a")
        ppaths = pred["paths"]
        answers = pred["answers"]

        # ---- precision: how many retrieved paths are on-gold ----
        if ppaths:
            set_hits = sum(
                any(set_match(pp["relations"], gp, canon) for gp in gold_paths)
                for pp in ppaths
            )
            ord_hits = sum(
                any(ordered_match(pp["relations"], gp, canon) for gp in gold_paths)
                for pp in ppaths
            )
            prec_set = set_hits / len(ppaths)
            prec_ord = ord_hits / len(ppaths)
            coverage = max(
                jaccard(pp["relations"], gp, canon)
                for pp in ppaths for gp in gold_paths
            )
        else:
            prec_set = prec_ord = coverage = 0.0

        # ---- recall@k / hit@k (gold path retrieved within top-k) ----
        recall_at = {}
        hit_at = {}
        for k in K_VALUES:
            topk = ppaths[:k]
            matched_gold = sum(
                any(set_match(pp["relations"], gp, canon) for pp in topk)
                for gp in gold_paths
            )
            recall_at[k] = matched_gold / len(gold_paths)
            hit_at[k] = 1.0 if matched_gold > 0 else 0.0

        # ---- answer-anchored hit@k (reverse-name independent) ----
        gold_len = min(len(gp) for gp in gold_paths)
        ans_hit_at = {}
        for k in K_VALUES:
            topk = ppaths[:k]
            ok = any(
                (any(match(pp["tail"], a) for a in answers))
                and len(pp["relations"]) == gold_len
                for pp in topk
            )
            ans_hit_at[k] = 1.0 if ok else 0.0

        for g in ("__all__", ctype):
            acc = groups[g]
            acc["n"] += 1
            acc["precision_set"] += prec_set
            acc["precision_ord"] += prec_ord
            acc["coverage"] += coverage
            for k in K_VALUES:
                acc["recall@k"][k] += recall_at[k]
                acc["hit@k"][k] += hit_at[k]
                acc["ans_hit@k"][k] += ans_hit_at[k]

        per_sample.append({
            "id": gid,
            "compositionality_type": ctype,
            "n_pred_paths": len(ppaths),
            "n_gold_paths": len(gold_paths),
            "precision_set": round(prec_set, 4),
            "precision_ord": round(prec_ord, 4),
            "coverage": round(coverage, 4),
            "hit@1": hit_at[1], "hit@3": hit_at[3], "hit@5": hit_at[5],
            "ans_hit@5": ans_hit_at[5],
        })

    _report(groups, dataset_label, n_no_gold)
    return per_sample


def _report(groups, dataset_label, n_no_gold):
    print(f"\n{'='*72}\n  Reasoning-Path Metrics — {dataset_label}\n{'='*72}")
    if n_no_gold:
        print(f"  ({n_no_gold} predictions skipped: no gold path / id not found)\n")

    order = ["__all__"] + sorted(
        g for g in groups if g not in ("__all__", "n/a"))
    for g in order:
        acc = groups[g]
        n = acc["n"]
        if n == 0:
            continue
        label = "OVERALL" if g == "__all__" else g
        print(f"\n  [{label}]  n={n}")
        print(f"    Path Precision (set)   : {acc['precision_set']/n*100:5.1f}")
        print(f"    Path Precision (ordered): {acc['precision_ord']/n*100:5.1f}")
        print(f"    Gold coverage (Jaccard): {acc['coverage']/n*100:5.1f}")
        rk = "  ".join(f"@{k}={acc['recall@k'][k]/n*100:4.1f}" for k in K_VALUES)
        hk = "  ".join(f"@{k}={acc['hit@k'][k]/n*100:4.1f}" for k in K_VALUES)
        ak = "  ".join(f"@{k}={acc['ans_hit@k'][k]/n*100:4.1f}" for k in K_VALUES)
        print(f"    Gold-path Recall@k     : {rk}")
        print(f"    Gold-path Hit@k        : {hk}")
        print(f"    Answer-anchored Hit@k  : {ak}")



def load_predictions(predict_file):
    preds = []
    with open(predict_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            gt = d.get("ground_truth", [])
            if not isinstance(gt, list):
                gt = [gt]
            preds.append({
                "id": str(d["id"]),
                "paths": parse_predicted_paths(d.get("input", "")),
                "answers": gt,
            })
    return preds


def main():
    ap = argparse.ArgumentParser(description="Reasoning-path quality evaluation.")
    ap.add_argument("-d", "--predict_file", required=True,
                    help="predictions.jsonl with reasoning paths in `input`")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cwq_file", help="ComplexWebQuestions_test.json")
    src.add_argument("--webqsp_file", help="WebQSP.test.json")

    ap.add_argument("--gold_cache", default=None,
                    help="JSON cache for extracted gold paths "
                         "(default: alongside the dataset file)")
    ap.add_argument("--rebuild_gold", action="store_true",
                    help="ignore an existing gold cache and rebuild it")
    ap.add_argument("--gold_mode", choices=["all", "main"], default="all",
                    help="'all': every non-constraint topic->answer path; "
                         "'main': only the single longest reasoning chain "
                         "(closest to WebQSP InferentialChain). Default: all")
    ap.add_argument("--auto_reverse", action="store_true",
                    help="learn reverse-relation equivalence classes from the "
                         "prediction corpus")
    ap.add_argument("--reverse_map", default=None,
                    help="JSON file with extra [[r1,r2],...] inverse pairs")
    args = ap.parse_args()

    if args.gold_cache is None:
        base = args.cwq_file or args.webqsp_file
        tag = "cwq" if args.cwq_file else "webqsp"
        args.gold_cache = os.path.join(
            os.path.dirname(os.path.abspath(base)) or ".",
            f"{tag}_gold_paths_{args.gold_mode}.json")

    dataset_label = "CWQ" if args.cwq_file else "WebQSP"

    print("Step 1/3  Gold paths")
    gold_map = load_or_build_gold(args)

    print("\nStep 2/3  Predictions")
    preds = load_predictions(args.predict_file)
    n_paths = sum(len(p["paths"]) for p in preds)
    print(f"  Loaded {len(preds)} predictions, "
          f"{n_paths} reasoning paths "
          f"({n_paths/max(len(preds),1):.1f} per question).")

    print("\nStep 3/3  Reverse classes + metrics")
    uf = None
    extra_pairs = []
    if args.reverse_map and os.path.exists(args.reverse_map):
        with open(args.reverse_map, "r", encoding="utf-8") as f:
            extra_pairs = [tuple(p) for p in json.load(f)]
    if args.auto_reverse or extra_pairs:
        uf = learn_reverse_classes(preds, extra_pairs)
    canon = make_canon(uf)

    per_sample = evaluate(preds, gold_map, canon, dataset_label)

    out_path = args.predict_file.replace(".jsonl", "_path_metrics.jsonl")
    if out_path == args.predict_file:
        out_path = args.predict_file + ".path_metrics.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in per_sample:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nPer-sample metrics saved to: {out_path}")


if __name__ == "__main__":
    main()
