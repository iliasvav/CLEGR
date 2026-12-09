"""SSLT structural audit for CLEGR compact_fixed.pt, seed-0 graph split.
Run from CLEGR/CLEGR: python /path/to/sslt_stats.py
"""
import csv
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch

SEED = 0
TASK = 'StationSameLineTrue'
DATASET = Path('datasets/clegr-reasoning/processed/compact_fixed.pt')
OUTPUT = Path('sslt_test_statistics.csv')


def as_bool(value):
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ('true', '1', 'yes'):
        return True
    if s in ('false', '0', 'no'):
        return False
    raise ValueError(f'Unrecognized Boolean label: {value!r}')


def parse_question(question):
    pattern = (
        r"^\s*Are\s+(.+?)\s+and\s+(.+?)"
        r"\s+on\s+the\s+same\s+line\s*\?"
    )

    match = re.match(
        pattern,
        str(question),
        flags=re.IGNORECASE
    )

    if match is None:
        raise ValueError(
            f"Could not parse SSLT question: {question!r}"
        )

    return match.group(1).strip(), match.group(2).strip()


def parse_tables(context):
    context = str(context)
    markers = re.search(r'---\s*Nodes\s*---(.*?)---\s*Edges\s*---(.*)', context, flags=re.I | re.S)
    if markers is None:
        raise ValueError('Node/edge table delimiters not found in graph context')
    nodes_part, edges_part = markers.groups()
    node_reader = csv.DictReader(io.StringIO(nodes_part.strip()))
    if not node_reader.fieldnames or not {'id','name'}.issubset(node_reader.fieldnames):
        raise ValueError(f'Unexpected nodes headers: {node_reader.fieldnames}')
    nodes = []
    for r in node_reader:
        try:
            int(r['id'])
        except (ValueError,TypeError):
            continue
        nodes.append(r)
    edge_reader = csv.DictReader(io.StringIO(edges_part.strip()))
    if not edge_reader.fieldnames or not {'source_id','target_id'}.issubset(edge_reader.fieldnames):
        raise ValueError(f'Unexpected edges headers: {edge_reader.fieldnames}')
    edges = []
    for r in edge_reader:
        try:
            int(r['source_id']); int(r['target_id'])
        except (ValueError,TypeError):
            continue
        edges.append(r)
    return nodes, edges, [x.strip() for x in edge_reader.fieldnames]


def build_graph_info(graph):
    nodes, edges, edge_cols = parse_tables(graph['context'])
    names = {int(r['id']): r['name'].strip() for r in nodes}
    if len(set(names.values())) != len(names):
        raise ValueError('Duplicate station names; cannot uniquely identify queried nodes')
    lookup = {name: nid for nid, name in names.items()}
    n = graph['x'].shape[0]
    if set(names) != set(range(n)):
        raise ValueError(f'Context node IDs are not 0..N-1: {sorted(names)}')
    g = nx.Graph()
    g.add_nodes_from(names)
    edge_index_pairs = {tuple(sorted(map(int, pair))) for pair in graph['edge_index'].t().tolist() if pair[0] != pair[1]}
    g.add_edges_from(edge_index_pairs)
    csv_pairs = {tuple(sorted((int(r['source_id']),int(r['target_id'])))) for r in edges if int(r['source_id']) != int(r['target_id'])}
    if edge_index_pairs != csv_pairs:
        raise ValueError(f'Edge inconsistency between context and edge_index: {len(edge_index_pairs ^ csv_pairs)} differing pairs')

    # Candidate line identifiers. These are hypotheses, NOT validated line IDs.
    candidates = [c for c in ('line_id','line_name','line_color') if c in edge_cols]
    memberships = {}
    for field in candidates:
        incident = defaultdict(set)
        comps_by_value = defaultdict(list)
        graphs_by_value = defaultdict(nx.Graph)
        for r in edges:
            val = str(r.get(field, '') or '').strip()
            if not val:
                continue
            a,b = int(r['source_id']), int(r['target_id'])
            incident[a].add(val); incident[b].add(val)
            graphs_by_value[val].add_edge(a,b)
        for val, subg in graphs_by_value.items():
            for k, component in enumerate(nx.connected_components(subg)):
                comps_by_value[val].append(set(component))
        memberships[field] = (incident, comps_by_value)
    return g, lookup, names, edge_cols, memberships


def main():
    obj = torch.load(DATASET, map_location='cpu', weights_only=False)
    bank, records = obj['graph_bank'], obj['qa_records']
    graph_ids = np.unique([r['graph_id'] for r in records])
    shuffled = np.random.RandomState(SEED).permutation(graph_ids)
    test_graph_ids = set(shuffled[int(0.8*len(shuffled)):])
    indices = [i for i,r in enumerate(records) if r['graph_id'] in test_graph_ids and r.get('question_type') == TASK]
    print(f'Total graphs: {len(graph_ids)} | Test graphs: {len(test_graph_ids)} | SSLT test questions: {len(indices)}')
    if not indices:
        raise ValueError('No SSLT records found: check question_type and split')
    cache = {}
    rows = []
    for i in indices:
        rec = records[i]
        gid = rec['graph_id']
        if gid not in cache:
            cache[gid] = build_graph_info(bank[gid])
        g, lookup, names, edge_cols, memberships = cache[gid]
        name_a,name_b = parse_question(rec['question'])
        if name_a not in lookup or name_b not in lookup:
            raise ValueError(f'Station not found in graph {gid}: {name_a}, {name_b}')
        a,b = lookup[name_a],lookup[name_b]
        truth = as_bool(rec['label'])
        try:
            distance = nx.shortest_path_length(g,a,b)
        except nx.NetworkXNoPath:
            distance = None
        row = dict(qa_index=i, graph_id=str(gid), question_type=TASK, question=str(rec['question']),
                   ground_truth=truth, station_a=name_a, station_b=name_b, station_a_id=a, station_b_id=b,
                   same_station=(a==b), adjacent=g.has_edge(a,b), shortest_distance=distance,
                   degree_a=g.degree(a), degree_b=g.degree(b), graph_nodes=g.number_of_nodes(), graph_edges=g.number_of_edges())
        for field in ('line_id','line_name','line_color'):
            if field in memberships:
                incident, comps = memberships[field]
                shared = sorted(incident[a] & incident[b])
                connected_on_one = sorted([val for val, components in comps.items() if any(a in comp and b in comp for comp in components)])
                row[f'shared_incident_{field}'] = json.dumps(shared,ensure_ascii=False)
                row[f'shares_incident_{field}'] = bool(shared)
                row[f'same_connected_{field}'] = bool(connected_on_one)
                row[f'connected_values_{field}'] = json.dumps(connected_on_one,ensure_ascii=False)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT,index=False)
    print('\n=== Schema ===')
    print('Context edge fields:', edge_cols)
    print('\n=== Class distribution ===')
    print(df['ground_truth'].value_counts(dropna=False).to_string())
    print('\n=== Distance vs label ===')
    print(pd.crosstab(df['shortest_distance'], df['ground_truth'], dropna=False).to_string())
    print('\n=== Adjacency vs label ===')
    print(pd.crosstab(df['adjacent'],df['ground_truth'],dropna=False).to_string())
    print('\n=== Candidate line semantics (UNVERIFIED) ===')
    candidate_cols = [c for c in df if c.startswith('shares_incident_') or c.startswith('same_connected_')]
    for col in candidate_cols:
        print(f'{col}: match={(df[col]==df.ground_truth).sum()}/{len(df)}')
        print(pd.crosstab(df[col],df['ground_truth'],dropna=False).to_string())
    print('\n=== Additional checks ===')
    print('Unique graphs:',df.graph_id.nunique())
    print('Station pair duplicates (unordered, within graph):',len(df)-len(set((r.graph_id,tuple(sorted((r.station_a_id,r.station_b_id)))) for r in df.itertuples())))
    print('Same station pairs:',int(df.same_station.sum()))
    print('Nodes and edges distribution:')
    print(df[['graph_nodes','graph_edges']].describe().to_string())
    print('\nFirst five instances:')
    print(df[['question','ground_truth','adjacent','shortest_distance']].head().to_string(index=False))
    print('\nSaved CSV:',OUTPUT.resolve())

if __name__ == '__main__':
    main()
