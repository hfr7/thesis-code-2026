"""Network Analysis Module - Community detection, centrality analysis, graph reshuffling."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime
import networkx as nx
import random
from collections import defaultdict
import json

def clean_graph_and_calculate_communities(community_dir, file="../data/baseline.csv", weight_path="weight"):
    """
    Load network and detect communities using Louvain algorithm.
    
    Parameters:
    -----------
    community_dir : str
        Directory to save community files
    file : str, optional
        Path to graph file (CSV or edgelist) (default: '../data/baseline.csv')
    weight_path : str, optional
        Edge attribute name for weights (default: 'weight')
    """
    split_filename = file.split('.')
    df = None
    if split_filename[-1] == "edgelist":
        g = nx.read_edgelist(file)
    else:
        df = pd.read_csv(file)
        g = nx.from_pandas_edgelist(df, source="source", target="target", edge_attr=[weight_path], create_using=nx.DiGraph())
    print(f"Loaded graph with {len(g.nodes())} nodes and {len(g.edges())} edges.")
    calculate_communities(g, df, community_dir)

def calculate_communities(g, df, community_dir):
    """
    Detect communities in graph and save results to files.
    
    Parameters:
    -----------
    g : nx.Graph
        NetworkX graph object
    df : pd.DataFrame
        DataFrame with source and target titles
    community_dir : str
        Directory to save community CSV files
    """
    communities = nx.community.louvain_communities(g, resolution=1, weight="weight")
    print(f"Found {len(communities)} communities")
    for idx, community in enumerate(communities):
        sub_graph = g.subgraph(list(community))
        store_graph(sub_graph, f"{community_dir}/community_{idx}.csv", df)
        print("Community {:3d} has {:5d} entries".format(idx, len(community)))

def store_graph(g, file_name, df):
    """
    Save graph to CSV with node titles.
    
    Parameters:
    -----------
    g : nx.Graph
        Graph to save
    file_name : str
        Output file path
    df : pd.DataFrame
        DataFrame with source_title and target_title columns
    """
    df_to_store = nx.to_pandas_edgelist(g)
    source_title = []
    target_title = []
    for idx, row in df_to_store.iterrows():
        source_title.append(df[(df["source"] == row["source"]) & (df["target"] == row["target"])]["source_title"].values[0])
        target_title.append(df[(df["source"] == row["source"]) & (df["target"] == row["target"])]["target_title"].values[0])
    df_to_store["source_title"] = source_title
    df_to_store["target_title"] = target_title
    df_to_store.to_csv(file_name, index=False)
    print(f"Wrote graph to {file_name}")

def load_graph(file, weight="weight"):
    """
    Load graph from CSV file.
    
    Parameters:
    -----------
    file : str
        Path to CSV file
    weight : str, optional
        Edge attribute name for weights (default: 'weight')
        
    Returns:
    --------
    nx.DiGraph
        Loaded directed graph
    """
    df = pd.read_csv(file, header=0)
    return nx.from_pandas_edgelist(df, source="source", target="target", edge_attr=[weight], create_using=nx.DiGraph())

def calculate_all_centralities(G, results_dir, node_classes, classes, sample_size=None):
    """
    Calculate multiple centrality measures (degree, PageRank, closeness, eigenvector, betweenness, Katz, HITS).
    
    Parameters:
    -----------
    G : nx.DiGraph
        Directed network graph
    results_dir : str
        Directory to save results
    node_classes : dict
        Mapping of node IDs to class labels
    classes : list
        List of class names
    sample_size : int, optional
        Sample size for expensive calculations (default: None)
        
    Returns:
    --------
    tuple
        (centrality_results dict, stats_df DataFrame)
    """
    if sample_size and G.number_of_nodes() > sample_size:
        sampled_nodes = np.random.choice(list(G.nodes()), size=min(sample_size, G.number_of_nodes()), replace=False)
        G_sample = G.subgraph(sampled_nodes)
        use_sample = True
    else:
        G_sample = G
        use_sample = False
    centrality_results = {}
    in_degree_cent = dict(G.in_degree())
    out_degree_cent = dict(G.out_degree())
    centrality_results['in_degree'] = in_degree_cent
    centrality_results['out_degree'] = out_degree_cent
    centrality_results['total_degree'] = {node: in_degree_cent.get(node, 0) + out_degree_cent.get(node, 0) for node in G.nodes()}
    try:
        centrality_results['pagerank'] = nx.pagerank(G_sample, alpha=0.85, max_iter=100)
    except Exception as e:
        print(f"PageRank failed: {e}")
        centrality_results['pagerank'] = {}
    try:
        centrality_results['closeness_in'] = nx.closeness_centrality(G_sample.reverse())
    except:
        centrality_results['closeness_in'] = {}
    try:
        centrality_results['closeness_out'] = nx.closeness_centrality(G_sample)
    except:
        centrality_results['closeness_out'] = {}
    try:
        centrality_results['eigenvector'] = nx.eigenvector_centrality(G_sample, max_iter=100)
    except:
        centrality_results['eigenvector'] = {}
    try:
        centrality_results['katz'] = nx.katz_centrality(G_sample, alpha=0.005, max_iter=1000)
    except:
        centrality_results['katz'] = {}
    try:
        hubs, authorities = nx.hits(G_sample, max_iter=100)
        centrality_results['hub_score'] = hubs
        centrality_results['authority_score'] = authorities
    except:
        centrality_results['hub_score'] = {}
        centrality_results['authority_score'] = {}
    try:
        centrality_results['betweenness'] = nx.betweenness_centrality(G_sample)
    except:
        centrality_results['betweenness'] = {}
    print("\nCentrality calculations complete!")
    stats_df = aggregate_centrality_by_class(centrality_results, use_sample, G_sample, G, classes, node_classes)
    save_centrality_results(centrality_results, stats_df, results_dir, node_classes)
    return centrality_results, stats_df

def aggregate_centrality_by_class(centrality_results, use_sample, G_sample, G, classes, node_classes):
    """
    Aggregate centrality statistics by node class.
    
    Parameters:
    -----------
    centrality_results : dict
        Dictionary of centrality measures
    use_sample : bool
        Whether sampling was used
    G_sample : nx.Graph
        Sampled graph (if used)
    G : nx.Graph
        Full graph
    classes : list
        List of class names
    node_classes : dict
        Mapping of nodes to classes
        
    Returns:
    --------
    pd.DataFrame
        Statistics aggregated by class
    """
    stats_data = []
    for measure_name, measure_dict in centrality_results.items():
        if not measure_dict:
            continue
        for cls in classes:
            cls_nodes = [n for n in (G_sample.nodes() if use_sample else G.nodes()) if node_classes.get(n) == cls]
            values = [measure_dict[node] for node in cls_nodes if node in measure_dict]
            if values:
                stats_data.append({'class': cls, 'measure': measure_name, 'mean': np.mean(values), 'std': np.std(values), 'median': np.median(values), 'min': np.min(values), 'max': np.max(values), 'sum': np.sum(values), 'count': len(values), 'cv': np.std(values) / np.mean(values) if np.mean(values) > 0 else 0})
    return pd.DataFrame(stats_data)

def save_centrality_results(centrality_results, stats_df, results_dir, node_classes):
    """
    Save centrality results to CSV and JSON files.
    
    Parameters:
    -----------
    centrality_results : dict
        Centrality results dictionary
    stats_df : pd.DataFrame
        Statistics dataframe
    results_dir : str
        Output directory
    node_classes : dict
        Node class mapping
    """
    stats_df.to_csv(os.path.join(results_dir, 'all_centrality_statistics.csv'), index=False)
    stats_df.to_json(os.path.join(results_dir, 'all_centrality_statistics.json'), orient='records', indent=2)
    print(f"Saved: {os.path.join(results_dir, 'all_centrality_statistics.csv')}")
    top_nodes_all = {}
    for measure_name, measure_dict in centrality_results.items():
        if measure_dict:
            sorted_nodes = sorted(measure_dict.items(), key=lambda x: x[1], reverse=True)[:50]
            top_nodes_all[measure_name] = [{'node': node, 'value': value, 'class': node_classes.get(node, 'unknown')} for node, value in sorted_nodes]
    with open(os.path.join(results_dir, 'top_nodes_all_centralities.json'), 'w') as f:
        json.dump(top_nodes_all, f, indent=2)
    print(f"Saved: {os.path.join(results_dir, 'top_nodes_all_centralities.json')}")

def get_community_map(folder_to_communities):
    """
    Load community structure from folder of CSV files.
    
    Parameters:
    -----------
    folder_to_communities : str
        Path to folder containing community CSV files
        
    Returns:
    --------
    dict
        Mapping of community indices to community numbers
    """
    all_communities = os.listdir(folder_to_communities)
    community_map = {}
    for idx, com in enumerate(all_communities):
        if not com.endswith(".csv"):
            continue
        data = pd.read_csv(folder_to_communities + com)
        com_num = com.split("_")[1].split(".")[0]
        community_map[idx] = int(com_num)
    return community_map

def get_community_transition_matrix(folder_to_communities, file_to_graph):
    """
    Calculate normalized transition matrix between communities from graph edges.
    
    Parameters:
    -----------
    folder_to_communities : str
        Path to communities folder
    file_to_graph : str
        Path to graph CSV file
        
    Returns:
    --------
    np.ndarray
        Normalized transition matrix
    """
    G = load_graph(file_to_graph)
    community_map = get_community_map(folder_to_communities)
    num_communities = len(community_map)
    transition_matrix = np.zeros((num_communities, num_communities))
    node_to_community = {}
    for community_id, nodes in community_map.items():
        for node in nodes:
            node_to_community[node] = community_id
    print("Start Calculating community transition matrix")
    for i, community_i in enumerate(community_map):
        community_nodes_i = community_map[community_i]
        for node_i in community_nodes_i:
            for _, node_j in G.out_edges(node_i):
                if node_j in node_to_community:
                    community_j = node_to_community[node_j]
                    j = list(community_map.keys()).index(community_j)
                    transition_matrix[i][j] += 1
    for i in range(num_communities):
        row_sum = transition_matrix[i].sum()
        if row_sum > 0:
            transition_matrix[i] /= row_sum
    return transition_matrix

def print_top_k_values(arr, k=20, order_descending=True):
    """
    Print top k values from 2D array with indices.
    
    Parameters:
    -----------
    arr : array-like
        2D array to analyze
    k : int, optional
        Number of top values to print (default: 20)
    order_descending : bool, optional
        Sort descending if True, ascending if False (default: True)
        
    Returns:
    --------
    list
        Top k values as (row, col, value) tuples
    """
    arr = np.array(arr)
    sorted_values = [(row_index, col_index, arr[row_index, col_index]) for row_index in range(arr.shape[0]) for col_index in range(arr.shape[1]) if row_index != col_index]
    sorted_values.sort(key=lambda x: x[2], reverse=order_descending)
    for i in range(k):
        print(f"{sorted_values[i][0]}, {sorted_values[i][1]}, {round(sorted_values[i][2], 4)}")
    return sorted_values[:k]

def get_node_classes(G, descriptor_file_path):
    """
    Load and classify nodes by trustworthiness from descriptor file.
    
    Parameters:
    -----------
    G : nx.Graph
        Network graph
    descriptor_file_path : str
        Path to descriptor CSV file with trustworthiness scores
        
    Returns:
    --------
    dict
        Mapping of nodes to class labels
    """
    df = pd.read_csv(descriptor_file_path, header=0)
    node_classes = {}
    print("0. Create node classes")
    for node in G.nodes():
        trustworthiness_value = df[df["page_id"] == node]["avg_reputation_score"].item()
        label = "Trustworthy" if trustworthiness_value > 0.6 else ("Untrustworthy" if trustworthiness_value <= 0.6 else "Unscored")
        node_classes[node] = label
    return node_classes

def class_mixing_matrix(G, node_classes, normalize=True):
    """
    Calculate class mixing matrix for graph edges.
    
    Parameters:
    -----------
    G : nx.Graph
        Network graph
    node_classes : dict
        Mapping of nodes to class labels
    normalize : bool, optional
        Whether to normalize by row sums (default: True)
        
    Returns:
    --------
    np.ndarray
        Class mixing matrix (3x3)
    """
    matrix = defaultdict(lambda: defaultdict(int))
    classes = list(set(node_classes.values()))
    for source, target in G.edges():
        source, target = int(source), int(target)
        if source in node_classes and target in node_classes:
            matrix[node_classes[source]][node_classes[target]] += 1
    df = pd.DataFrame(matrix).fillna(0)
    df = df.reindex(index=classes, columns=classes, fill_value=0)
    if normalize:
        df = df.div(df.sum(axis=1), axis=0).fillna(0)
    new_order = ['Trustworthy', 'Unscored', 'Untrustworthy']
    df = df.loc[new_order, new_order]
    return df.to_numpy()

def calculate_mixing_matrix_preserving_edge_count(G, folder, original_mixing, node_classes, normalize=True):
    """
    Calculate z-scores for class mixing matrix against randomized graphs.
    
    Parameters:
    -----------
    G : nx.Graph
        Original graph
    folder : str
        Folder with randomized graph edgelists
    original_mixing : np.ndarray
        Original mixing matrix
    node_classes : dict
        Node class mapping
    normalize : bool, optional
        Whether to normalize (default: True)
        
    Returns:
    --------
    np.ndarray
        Z-score matrix
    """
    dir_list = os.listdir(folder)
    results = np.zeros((100, 3, 3))
    for idx, file in enumerate(dir_list):
        if not file.endswith(".edgelist"):
            continue
        if idx >= 100:
            break
        G_rand = nx.read_edgelist(os.path.join(folder, file), create_using=nx.DiGraph(), nodetype=int)
        set_additional_edges(G, G_rand)
        results[idx] = class_mixing_matrix(G_rand, node_classes, normalize)
    means = results.mean(axis=0)
    std_matrix = results.std(axis=0)
    z_value = (original_mixing - means) / std_matrix
    return z_value

def dict_diff(a, b):
    """
    Calculate dictionary differences.
    
    Parameters:
    -----------
    a : dict
        First dictionary
    b : dict
        Second dictionary
        
    Returns:
    --------
    dict
        Dictionary with differences
    """
    only_in_a = a.keys() - b.keys()
    only_in_b = b.keys() - a.keys()
    different_values = {k: a[k] - b[k] for k in a.keys() & b.keys() if a[k] != b[k]}
    return {"only_in_a": only_in_a, "only_in_b": only_in_b, "different_values": different_values}

def make_pairs(A, B, allow_self_if_odd=True):
    """
    Pair elements avoiding self-matches.
    
    Parameters:
    -----------
    A : list
        First list
    B : list
        Second list
    allow_self_if_odd : bool, optional
        Allow self-match if odd length (default: True)
        
    Returns:
    --------
    list
        List of (a, b) tuples
    """
    A = list(A)
    B = list(B)
    if len(A) % 2 == 1 and allow_self_if_odd:
        allowed_self = random.choice(A)
    else:
        allowed_self = None
    while True:
        random.shuffle(B)
        if all(a == b == allowed_self or a != b for a, b in zip(A, B)):
            break
    return list(zip(A, B))

def set_additional_edges(G, G_rand):
    """
    Add edges to randomized graph to match degree sequence.
    
    Parameters:
    -----------
    G : nx.Graph
        Original graph
    G_rand : nx.Graph
        Randomized graph (modified in place)
    """
    diff_in = dict_diff(dict(G.in_degree), dict(G_rand.in_degree))["different_values"]
    diff_out = dict_diff(dict(G.out_degree), dict(G_rand.out_degree))["different_values"]
    if len(diff_in) == 0 and len(diff_out) == 0:
        return
    negatives = [key for key, value in diff_out.items() if value < 0]
    for node in negatives:
        successors = G_rand.successors(node)
        random_target = random.choice(list(successors))
        G_rand.remove_edge(node, random_target)
        diff_out.pop(node)
        if random_target in diff_in:
            diff_in[random_target] += 1
        else:
            diff_in[random_target] = 1
    pairs = make_pairs(diff_out, diff_in, allow_self_if_odd=False)
    missing_pairs = list()
    for pair in pairs:
        source = pair[0]
        target = pair[1]
        successors = G_rand.successors(source)
        if target not in successors:
            G_rand.add_edge(source, target)
        else:
            missing_pairs.append((source, target))
    for source, target in missing_pairs:
        while True:
            new_target = random.choice(list(G_rand.nodes()))
            while len(list(G_rand.predecessors(new_target))) < 1:
                new_target = random.choice(list(G_rand.nodes()))
            target_prede = G_rand.predecessors(new_target)
            new_source = random.choice(list(target_prede))
            curr_source_succ = G_rand.successors(source)
            if new_target in curr_source_succ:
                continue
            curr_target_prede = G_rand.predecessors(target)
            if new_source in curr_target_prede:
                continue
            break
        G_rand.remove_edge(new_source, new_target)
        G_rand.add_edge(source, new_target)
        G_rand.add_edge(new_source, target)
    diff_in = dict_diff(dict(G.in_degree), dict(G_rand.in_degree))["different_values"]
    diff_out = dict_diff(dict(G.out_degree), dict(G_rand.out_degree))["different_values"]
    last_pairs = make_pairs(diff_out.keys(), diff_in.keys())
    for source, target in last_pairs:
        if G_rand.has_edge(source, target):
            continue
        G_rand.add_edge(source, target)

def calc_randomized_mixing_matrix(G, node_classes, normalize=True):
    """
    Calculate mixing matrix between classes from randomized graphs.
    
    Parameters:
    -----------
    G : nx.Graph
        Original graph
    node_classes : dict
        Node class mapping
    normalize : bool, optional
        Whether to normalize (default: True)
    """
    original_mixing = class_mixing_matrix(G, node_classes)
    print("Calculate mixing matrix for randomized edges")
    random_edges_preserving_degree_z_values = calculate_mixing_matrix_preserving_edge_count(G, "RandomEdges_FilteredNetwork", original_mixing, node_classes, normalize=normalize)
    print("Finished calculating mixing matrix for randomized edges")
    heatmap_mixing_matrix(original_mixing, random_edges_preserving_degree_z_values, 0.77)

def heatmap_mixing_matrix(original_mixing, random_edges_preserving_degree_z_values, shrinking_value):
    """
    Visualize original and randomized mixing matrices as heatmaps.
    
    Parameters:
    -----------
    original_mixing : np.ndarray
        Original mixing matrix
    random_edges_preserving_degree_z_values : np.ndarray
        Z-score matrix
    shrinking_value : float
        Colorbar shrink value (0-1)
    """
    labels = ['T', 'US', 'UT']
    plt.figure(figsize=(6, 6))
    ax1 = sns.heatmap(original_mixing, annot=True, fmt='.3f', cmap='Blues', square=True, cbar_kws={'shrink': shrinking_value}, annot_kws={"size": 14})
    ax1.set_xticklabels(labels, fontsize=14)
    ax1.set_yticklabels(labels, rotation=0, fontsize=14)
    plt.tight_layout()
    plt.show()
    plt.figure(figsize=(6, 6))
    ax2 = sns.heatmap(random_edges_preserving_degree_z_values, annot=True, fmt='.3f', cmap='Blues', square=True, cbar_kws={'shrink': shrinking_value}, annot_kws={"size": 14})
    ax2.set_xticklabels(labels, fontsize=14)
    ax2.set_yticklabels(labels, rotation=0, fontsize=14)
    plt.tight_layout()
    plt.show()

def verify_reshuffling(G_original, G_reshuffled):
    """
    Verify that graph reshuffling preserved all properties.
    
    Parameters:
    -----------
    G_original : nx.Graph
        Original graph
    G_reshuffled : nx.Graph
        Reshuffled graph
        
    Returns:
    --------
    dict
        Verification results
    """
    is_directed = G_original.is_directed()
    results = {
        'num_nodes_preserved': G_original.number_of_nodes() == G_reshuffled.number_of_nodes(),
        'num_edges_preserved': G_original.number_of_edges() == G_reshuffled.number_of_edges(),
        'no_selfloops': len(list(nx.selfloop_edges(G_reshuffled))) == 0,
        'edges_changed': set(G_original.edges()) != set(G_reshuffled.edges())
    }
    if is_directed:
        out_preserved = dict(G_original.out_degree()) == dict(G_reshuffled.out_degree())
        in_preserved = dict(G_original.in_degree()) == dict(G_reshuffled.in_degree())
        results['out_degree_preserved'] = out_preserved
        results['in_degree_preserved'] = in_preserved
        results['degree_sequence_preserved'] = out_preserved and in_preserved
    else:
        deg_preserved = dict(G_original.degree()) == dict(G_reshuffled.degree())
        results['degree_preserved'] = deg_preserved
        results['degree_sequence_preserved'] = deg_preserved
    original_edges = set(G_original.edges())
    new_edges = set(G_reshuffled.edges())
    unchanged = original_edges.intersection(new_edges)
    results['num_unchanged_edges'] = len(unchanged)
    results['percent_changed'] = (1 - len(unchanged) / len(original_edges)) * 100 if original_edges else 0
    return results

def save_graph(G, folder="ReshuffledNetworks", filename=None):
    """
    Save graph to edgelist file.
    
    Parameters:
    -----------
    G : nx.Graph
        Graph to save
    folder : str, optional
        Output folder (default: 'ReshuffledNetworks')
    filename : str, optional
        Filename (default: auto-generated with timestamp)
        
    Returns:
    --------
    str
        Path to saved file
    """
    if not os.path.exists(folder):
        os.makedirs(folder)
        print(f"Created folder: {folder}")
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"reshuffled_graph_{timestamp}.edgelist"
    if not filename.endswith('.edgelist'):
        filename += '.edgelist'
    filepath = os.path.join(folder, filename)
    nx.write_edgelist(G, filepath, data=False)
    print(f"\n✓ Graph saved successfully to: {filepath}")
    return filepath

def reshuffle_single_edges(source, number_out_degrees, valid_targets, G, G_old):
    """
    Reshuffle edges for a single source node.
    
    Parameters:
    -----------
    source : int
        Source node ID
    number_out_degrees : int
        Number of out-edges to fix
    valid_targets : list
        Valid target nodes
    G : nx.Graph
        Randomized graph (modified in place)
    G_old : nx.Graph
        Original graph
    """
    fixed_nodes = 0
    while fixed_nodes < number_out_degrees:
        random_edge = random.choice(list(G.edges()))
        new_source = random_edge[0]
        new_target = random_edge[1]
        curr_node_targets = G.successors(source)
        if source == new_source or source == new_target or new_target in curr_node_targets:
            continue
        new_source_targets = G.successors(new_source)
        for target in valid_targets:
            if target not in new_source_targets and source != target:
                G.remove_edge(new_source, new_target)
                G.add_edge(new_source, target)
                G.add_edge(source, new_target)
                fixed_nodes += 1
                if G.in_degree(target) == G_old.in_degree(target):
                    if type(valid_targets) is dict:
                        valid_targets.pop(target)
                    else:
                        valid_targets.remove(target)
                break

def reshuffle_all_edges(G_old):
    """
    Completely reshuffle all edges while preserving degree sequence.
    
    Parameters:
    -----------
    G_old : nx.Graph
        Original graph
        
    Returns:
    --------
    nx.Graph
        Reshuffled graph
    """
    G = nx.create_empty_copy(G_old, with_data=True)
    valid_sources = G_old.out_degree()
    valid_sources = sorted(valid_sources, key=lambda x: x[1], reverse=True)
    valid_sources = [x[0] for x in valid_sources]
    for i in range(6):
        print(f"=== Create graph number {i} ===")
        G = nx.create_empty_copy(G_old, with_data=True)
        valid_targets = [n for n in G_old.nodes if G_old.in_degree(n) > 0]
        for source in valid_sources:
            number_out_degrees = G_old.out_degree(source)
            already_connected_targets = list()
            if number_out_degrees < len(valid_targets):
                for i in range(number_out_degrees):
                    random_target = random.choice(valid_targets)
                    while random_target in already_connected_targets or random_target == source:
                        random_target = random.choice(valid_targets)
                    G.add_edge(source, random_target)
                    already_connected_targets.append(random_target)
                    if G.in_degree(random_target) == G_old.in_degree(random_target):
                        valid_targets.remove(random_target)
            else:
                reshuffle_single_edges(source, number_out_degrees, valid_targets, G, G_old)
        wrong_source = get_wrong_out_going_edges(G, G_old)
        wrong_targets = get_wrong_incoming_edges(G, G_old)
        if len(wrong_source) == 0 and len(wrong_targets) == 0:
            print("No wrong sources and targets")
            print("\n--- VERIFICATION ---")
            results = verify_reshuffling(G_old, G)
            all_valid = True
            for key, value in results.items():
                status = "✓" if value else "✗"
                if key == 'edges_changed':
                    status = "✓" if value else "✗ (WARNING: edges didn't change!)"
                print(f"{status} {key}: {value}")
                all_valid = all_valid and value
            if all_valid:
                save_graph(G, "/RandomEdges_BaselineNetwork/")
        else:
            print(f"{len(wrong_targets)} wrong targets and {len(wrong_source)} wrong sources")
            if sum(wrong_source.values()) == sum(wrong_targets.values()):
                for source in wrong_source:
                    missing_degrees = wrong_source[source]
                    if missing_degrees > len(wrong_targets):
                        reshuffle_single_edges(source, missing_degrees, wrong_targets, G, G_old)
                    else:
                        for degree in range(missing_degrees):
                            for target in wrong_targets:
                                curr_targets = G.successors(source)
                                if target in curr_targets:
                                    continue
                                G.add_edge(source, target)
                                wrong_targets[target] -= 1
                                if wrong_targets[target] == 0:
                                    break
                wrong_source = get_wrong_out_going_edges(G, G_old)
                wrong_targets = get_wrong_incoming_edges(G, G_old)
                print("\n--- VERIFICATION ---")
                results = verify_reshuffling(G_old, G)
                all_valid = True
                for key, value in results.items():
                    status = "✓" if value else "✗"
                    if key == 'edges_changed':
                        status = "✓" if value else "✗ (WARNING: edges didn't change!)"
                    print(f"{status} {key}: {value}")
                    all_valid = all_valid and value
                if all_valid:
                    save_graph(G, "/RandomEdges_BaseLineNetwork/")
                random.shuffle(valid_sources)
    print("finished")
    return G

def get_wrong_out_going_edges(G, G_old):
    """
    Identify nodes with incorrect out-degree.
    
    Parameters:
    -----------
    G : nx.Graph
        Randomized graph
    G_old : nx.Graph
        Original graph
        
    Returns:
    --------
    dict
        Nodes and their out-degree mismatches
    """
    wrong_source = dict()
    for node in list(G.nodes()):
        new_out_degree = G.out_degree(node)
        original_out_degree = G_old.out_degree(node)
        if new_out_degree == original_out_degree:
            continue
        wrong_source[node] = original_out_degree - new_out_degree
    return wrong_source

def get_wrong_incoming_edges(G, G_old):
    """
    Identify nodes with incorrect in-degree.
    
    Parameters:
    -----------
    G : nx.Graph
        Randomized graph
    G_old : nx.Graph
        Original graph
        
    Returns:
    --------
    dict
        Nodes and their in-degree mismatches
    """
    wrong_targets = dict()
    for node in list(G.nodes()):
        new_out_degree = G.in_degree(node)
        original_out_degree = G_old.in_degree(node)
        if new_out_degree == original_out_degree:
            continue
        wrong_targets[node] = original_out_degree - new_out_degree
    return wrong_targets

def remove_arthropod(G):
    """
    Remove Arthropod hub and associated leaf nodes.
    
    Parameters:
    -----------
    G : nx.Graph
        Network graph (modified in place)
        
    Returns:
    --------
    nx.Graph
        Graph with Arthropod hub removed
    """
    A = 19827221
    edges_to_remove = []
    nodes_to_remove = []
    for u, v in G.in_edges(A):
        if G.out_degree(u) == 1 and G.in_degree(u) == 0:
            edges_to_remove.append((u, v))
            nodes_to_remove.append(u)
    G.remove_edges_from(edges_to_remove)
    G.remove_nodes_from(nodes_to_remove)
    return G

def calculate_assortativity(G, classes, node_classes):
    """
    Calculate attribute assortativity coefficient for node classes.
    
    Parameters:
    -----------
    G : nx.Graph
        Network graph
    classes : list
        List of class labels
    node_classes : dict
        Node to class mapping
        
    Returns:
    --------
    float
        Assortativity coefficient
    """
    class_to_num = {cls: i for i, cls in enumerate(classes)}
    node_values = {node: class_to_num[node_classes[node]] for node in G.nodes() if node in node_classes}
    nx.set_node_attributes(G, node_values, "class_label")
    return nx.attribute_assortativity_coefficient(G, "class_label")

def calculate_kcore_by_class(G, node_class_attr='class'):
    """
    Calculate k-core decomposition and analyze by node classes.
    
    Parameters:
    -----------
    G : nx.DiGraph
        Network graph with node class attributes
    node_class_attr : str, optional
        Node attribute name for classes (default: 'class')
        
    Returns:
    --------
    dict
        K-core analysis results including core numbers, statistics, and distribution
    """
    G_undirected = G.to_undirected()
    core_numbers = nx.core_number(G_undirected)
    nx.set_node_attributes(G, core_numbers, 'core_number')
    node_classes = nx.get_node_attributes(G, node_class_attr)
    class_core_dict = defaultdict(list)
    for node, core_num in core_numbers.items():
        if node in node_classes:
            class_core_dict[node_classes[node]].append(core_num)
    class_stats = {}
    for cls, cores in class_core_dict.items():
        class_stats[cls] = {'mean_core': np.mean(cores), 'median_core': np.median(cores), 'std_core': np.std(cores), 'min_core': np.min(cores), 'max_core': np.max(cores), 'count': len(cores)}
    max_core = max(core_numbers.values())
    kcore_class_distribution = {}
    for k in range(1, max_core + 1):
        kcore_subgraph = nx.k_core(G_undirected, k=k)
        class_counts = defaultdict(int)
        for node in kcore_subgraph.nodes():
            if node in node_classes:
                class_counts[node_classes[node]] += 1
        kcore_class_distribution[k] = dict(class_counts)
    return {'core_numbers': core_numbers, 'class_statistics': class_stats, 'max_core': max_core, 'kcore_class_distribution': kcore_class_distribution, 'G_with_cores': G}
