import networkx as nx
from collections import deque
from itertools import product
#import walker

import json
import os
ENTITIES_NAMES_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "entities_names.json")
)
with open(ENTITIES_NAMES_PATH) as f:
    entities_names = json.load(f)
names_entities = {v: k for k, v in entities_names.items()}

def build_graph(graph: list, entities=None, encrypt=False) -> nx.Graph:
    G = nx.Graph()
    for triplet in graph:
        h, r, t = triplet
        #entities=[]
        if encrypt:
            if (h in names_entities) and (names_entities[h]  in entities):
                h = names_entities[h]
            if (t in names_entities) and (names_entities[t]  in entities):
                t = names_entities[t]
        G.add_edge(h, t, relation=r.strip())
    return G

def build_multi_graph(graph: list, entities=None, encrypt=False) -> nx.MultiGraph:
    G = nx.MultiGraph()
    for triplet in graph:
        if len(triplet) < 3:
            continue
        h, r, t = triplet[:3]
        if encrypt:
            if (h in names_entities) and (names_entities[h] in entities):
                h = names_entities[h]
            if (t in names_entities) and (names_entities[t] in entities):
                t = names_entities[t]
        G.add_edge(h, t, relation=str(r).strip())
    return G

def _get_edge_relations(graph, u, v):
    if not graph.has_edge(u, v):
        return []
    edge_data = graph.get_edge_data(u, v)
    if graph.is_multigraph():
        relations = [attrs.get('relation') for attrs in edge_data.values()]
    else:
        relations = [edge_data.get('relation')]

    dedup_relations = []
    seen = set()
    for rel in relations:
        if rel is None:
            continue
        rel = str(rel).strip()
        if rel not in seen:
            dedup_relations.append(rel)
            seen.add(rel)
    return dedup_relations

def _node_path_to_relation_paths(graph, node_path, max_relations_per_pair=20):
    relation_options = []
    for i in range(len(node_path) - 1):
        rels = _get_edge_relations(graph, node_path[i], node_path[i + 1])
        if len(rels) == 0:
            return []
        relation_options.append(rels[:max_relations_per_pair])

    relation_paths = []
    for rel_path in product(*relation_options):
        triples = []
        for i, rel in enumerate(rel_path):
            triples.append((node_path[i], rel, node_path[i + 1]))
        relation_paths.append(triples)
    return relation_paths

def get_paths_within_hops(q_entity: list, a_entity: list, graph, max_hops=2,
                          max_paths=200, max_relations_per_pair=20):
    '''
    Get all simple paths connecting question and answer entities within max_hops.
    Parallel edges are expanded into separate relation paths.
    '''
    result_paths = []
    seen = set()
    for h in q_entity:
        if h not in graph:
            continue
        for t in a_entity:
            if t not in graph:
                continue
            try:
                node_paths = nx.all_simple_paths(graph, h, t, cutoff=max_hops)
                for node_path in node_paths:
                    for rel_path in _node_path_to_relation_paths(
                        graph, node_path, max_relations_per_pair=max_relations_per_pair
                    ):
                        path_key = tuple(rel_path)
                        if path_key in seen:
                            continue
                        seen.add(path_key)
                        result_paths.append(rel_path)
                        if max_paths is not None and len(result_paths) >= max_paths:
                            return result_paths
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
    return result_paths

def get_shortest_paths_with_relations(q_entity: list, a_entity: list, graph,
                                      max_paths=200, max_relations_per_pair=20):
    '''
    Get shortest paths connecting question and answer entities.
    Parallel edges are expanded into separate relation paths.
    '''
    result_paths = []
    seen = set()
    for h in q_entity:
        if h not in graph:
            continue
        for t in a_entity:
            if t not in graph:
                continue
            try:
                node_paths = nx.all_shortest_paths(graph, h, t)
                for node_path in node_paths:
                    for rel_path in _node_path_to_relation_paths(
                        graph, node_path, max_relations_per_pair=max_relations_per_pair
                    ):
                        path_key = tuple(rel_path)
                        if path_key in seen:
                            continue
                        seen.add(path_key)
                        result_paths.append(rel_path)
                        if max_paths is not None and len(result_paths) >= max_paths:
                            return result_paths
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
    return result_paths

def bfs_with_rule_multi(graph, start_node, target_rule, max_paths=50):
    '''
    Follow a relation rule from start_node on a graph that may contain parallel edges.
    '''
    result_paths = []
    if start_node not in graph:
        return result_paths

    queue = deque([(start_node, [])])
    while queue:
        current_node, current_path = queue.popleft()
        if len(current_path) == len(target_rule):
            result_paths.append(current_path)
            if max_paths is not None and len(result_paths) >= max_paths:
                break
            continue

        rule_rel = target_rule[len(current_path)]
        if current_node not in graph:
            continue
        for neighbor in graph.neighbors(current_node):
            rels = _get_edge_relations(graph, current_node, neighbor)
            for rel in rels:
                if rel != rule_rel:
                    continue
                queue.append((neighbor, current_path + [(current_node, rel, neighbor)]))
    return result_paths

def bfs_with_rule(graph, start_node, target_rule, max_p = 10):
    result_paths = []
    queue = deque([(start_node, [])])
    while queue:
        current_node, current_path = queue.popleft()


        if len(current_path) == len(target_rule):
            result_paths.append(current_path)
            # if len(result_paths) >= max_p:
            #     break
            

        if len(current_path) < len(target_rule):
            if current_node not in graph:
                continue
            for neighbor in graph.neighbors(current_node):

                rel = graph[current_node][neighbor]['relation']
                if rel != target_rule[len(current_path)] or len(current_path) > len(target_rule):
                    continue
                queue.append((neighbor, current_path + [(current_node, rel,neighbor)]))
    
    return result_paths

def get_truth_paths(q_entity: list, a_entity: list, graph: nx.Graph) -> list:
    '''
    Get shortest paths connecting question and answer entities.
    '''
    # Select paths
    paths = []
    for h in q_entity:
        if h not in graph:
            continue
        for t in a_entity:
            if t not in graph:
                continue
            try:
                for p in nx.all_shortest_paths(graph, h, t):
                    paths.append(p)
            except:
                pass
    # Add relation to paths
    result_paths = []
    for p in paths:
        tmp = []
        for i in range(len(p)-1):
            u = p[i]
            v = p[i+1]
            tmp.append((u, graph[u][v]['relation'], v))
        result_paths.append(tmp)
    return result_paths
    
def get_simple_paths(q_entity: list, a_entity: list, graph: nx.Graph, hop=2) -> list:
    '''
    Get all simple paths connecting question and answer entities within given hop
    '''
    # Select paths
    paths = []
    for h in q_entity:
        if h not in graph:
            continue
        for t in a_entity:
            if t not in graph:
                continue
            try:
                for p in nx.all_simple_edge_paths(graph, h, t, cutoff=hop):
                    paths.append(p)
            except:
                pass
    # Add relation to paths
    result_paths = []
    for p in paths:
        result_paths.append([(e[0], graph[e[0]][e[1]]['relation'], e[1]) for e in p])
    return result_paths

def get_negative_paths(q_entity: list, a_entity: list, graph: nx.Graph, n_neg: int, hop=2) -> list:
    '''
    Get negative paths for question witin hop
    '''
    # sample paths
    start_nodes = []
    end_nodes = []
    node_idx = list(graph.nodes())
    for h in q_entity:
        if h in graph:
            start_nodes.append(node_idx.index(h))
    for t in a_entity:
        if t in graph:
            end_nodes.append(node_idx.index(t))
    paths = walker.random_walks(graph, n_walks=n_neg, walk_len=hop, start_nodes=start_nodes, verbose=False)
    # Add relation to paths
    result_paths = []
    for p in paths:
        tmp = []
        # remove paths that end with answer entity
        if p[-1] in end_nodes:
            continue
        for i in range(len(p)-1):
            u = node_idx[p[i]]
            v = node_idx[p[i+1]]
            tmp.append((u, graph[u][v]['relation'], v))
        result_paths.append(tmp)
    return result_paths

def get_random_paths(q_entity: list, graph: nx.Graph, n=3, hop=2):# -> tuple [list, list]:
    '''
    Get negative paths for question witin hop
    '''
    # sample paths
    start_nodes = []
    node_idx = list(graph.nodes())
    for h in q_entity:
        if h in graph:
            start_nodes.append(node_idx.index(h))
    paths = walker.random_walks(graph, n_walks=n, walk_len=hop, start_nodes=start_nodes, verbose=False)
    # Add relation to paths
    result_paths = []
    rules = []
    for p in paths:
        tmp = []
        tmp_rule = []
        for i in range(len(p)-1):
            u = node_idx[p[i]]
            v = node_idx[p[i+1]]
            tmp.append((u, graph[u][v]['relation'], v))
            tmp_rule.append(graph[u][v]['relation'])
        result_paths.append(tmp)
        rules.append(tmp_rule)
    return result_paths, rules
