"""
Beautiful Plots Module

This module provides comprehensive visualization and analysis functions for network
and article trustworthiness data, including centrality analysis, class distribution,
and statistical comparisons across different network configurations.
"""

import pandas as pd
import networkx as nx
import json
import seaborn as sns
import numpy as np
from scipy import stats
from database import Database
from collections import Counter
import matplotlib.pyplot as plt
from scipy.stats import levene
from scipy.stats import spearmanr
from scipy.stats import mannwhitneyu
from scipy.stats import chi2_contingency
from scipy.stats import pointbiserialr

BASE = "Baseline"
ALTERNATIVE = "Alternative Network"
REMOVED_HUB = "Network without Arthropod hub"
COLORS = sns.color_palette('pastel')
TRUST = "Trustworthy"
UNTRUST = "Untrustworthy"
UNSCORED = "Unscored"
COLOR_DICT = {
    TRUST:    '#1a9850',
    UNTRUST:  "#fee08b",
    UNSCORED: "#4575b4",
}


def get_graphs(baseline_path, alternative_path):
    """
    Load and construct directed graphs from CSV network files.
    
    Loads baseline and alternative networks from CSV files, creates NetworkX
    directed graphs, and removes the Arthropod hub from the alternative network.
    
    Parameters:
    -----------
    baseline_path : str
        Path to baseline network CSV file
    alternative_path : str
        Path to alternative/reverse network CSV file
        
    Returns:
    --------
    tuple
        (G_base, G_A, G_WO_A) - baseline graph, alternative graph, and 
        alternative graph without Arthropod hub
    """
    df = pd.read_csv(baseline_path, header=0)
    G_base = nx.from_pandas_edgelist(df, source="source", target="target", create_using=nx.DiGraph())

    df = pd.read_csv(alternative_path, header=0)
    G_A = nx.from_pandas_edgelist(df, source="source", target="target", create_using=nx.DiGraph())

    G_WO_A = remove_arthropod(G_A)

    return G_base, G_A, G_WO_A


def load_and_prepare_json(file_path):
    """
    Load and prepare centrality statistics data from JSON file.
    
    Reads JSON file containing centrality statistics, calculates standard error,
    and categorizes data by trustworthiness class in sorted order.
    
    Parameters:
    -----------
    file_path : str
        Path to JSON file containing centrality statistics
        
    Returns:
    --------
    pd.DataFrame
        Prepared dataframe with sorted categorical data and standard error
    """
    with open(file_path, "r") as f:
        data = json.load(f)

    df = pd.DataFrame(data)
    df["se"] = df["std"] / np.sqrt(df["count"])
    df = df.replace("None", "Unscored")
    df = df.replace("UnTrustworthy", "Untrustworthy")
    df['metric'] = pd.Categorical(df['class'], categories=(TRUST, UNSCORED, UNTRUST), ordered=True)

    # Sort by the categorical column
    df_sorted = df.sort_values('metric')
    return df_sorted


def load_centrality_data(baseline_json_path, alternative_json_path, filtered_json_path):
    """
    Load centrality statistics for all three networks.
    
    Parameters:
    -----------
    baseline_json_path : str
        Path to baseline network centrality statistics JSON file
    alternative_json_path : str
        Path to alternative network centrality statistics JSON file
    filtered_json_path : str
        Path to filtered network centrality statistics JSON file
        
    Returns:
    --------
    tuple
        (base_data, A_data, WO_A_data) - DataFrames with centrality statistics
    """
    base_data = load_and_prepare_json(baseline_json_path)
    A_data = load_and_prepare_json(alternative_json_path)
    WO_A_data = load_and_prepare_json(filtered_json_path)

    return base_data, A_data, WO_A_data


def classify(row):
    """
    Classify articles into trustworthiness categories.
    
    Assigns articles to 'Trustworthy' (≥0.6), 'Untrustworthy' (<0.6), or
    'Unscored' (missing) categories based on reputation score.
    
    Parameters:
    -----------
    row : dict or float
        Article data row or reputation score value
        
    Returns:
    --------
    str
        Classification: 'Trustworthy', 'Untrustworthy', or 'Unscored'
    """
    if type(row) != float:
        score = row["avg_reputation_score"]
    else:
        score = row

    if pd.isna(score):
        return "Unscored"
    elif score < 0.6:
        return "Untrustworthy"
    else:
        return "Trustworthy"


def get_node_classes(descriptor_file_path):
    """
    Load and classify article nodes by trustworthiness.
    
    Reads article descriptor CSV file and creates a mapping from page_id
    to trustworthiness class.
    
    Parameters:
    -----------
    descriptor_file_path : str
        Path to article descriptor CSV file
        
    Returns:
    --------
    dict
        Mapping of page_id to trustworthiness class
    """
    df = pd.read_csv(descriptor_file_path, header=0)

    # Apply the classification
    df['class'] = df['avg_reputation_score'].apply(classify)

    return df.set_index('page_id')['class'].to_dict()


def remove_arthropod(G):
    """
    Remove Arthropod hub and associated leaf nodes from graph.
    
    Identifies and removes the Arthropod hub node (19827221) and any
    leaf nodes that only connect to it.
    
    Parameters:
    -----------
    G : nx.DiGraph
        Input directed graph
        
    Returns:
    --------
    nx.DiGraph
        Modified graph with Arthropod hub and leaf nodes removed
    """
    G = G.copy()
    A = 19827221  # the Arthropod id
    edges_to_remove = []
    nodes_to_remove = []
    for u, v in G.in_edges(A):
        if G.out_degree(u) == 1 and G.in_degree(u) == 0:
            edges_to_remove.append((u, v))
            nodes_to_remove.append(u)

    # Remove the selected edges
    G.remove_edges_from(edges_to_remove)
    G.remove_nodes_from(nodes_to_remove)
    return G


def plot_pie_chart_of_node_classes(G_base, G_A, G_WO_A, node_classes):
    """
    Create pie charts showing node class distribution for all three networks.
    
    Generates bar chart showing percentage distribution of Trustworthy,
    Untrustworthy, and Unscored nodes across baseline, alternative,
    and filtered networks.
    
    Parameters:
    -----------
    G_base : nx.DiGraph
        Baseline network graph
    G_A : nx.DiGraph
        Alternative network graph
    G_WO_A : nx.DiGraph
        Filtered network graph (without Arthropod hub)
    node_classes : dict
        Mapping of node IDs to trustworthiness classes
    """
    values = {
        BASE: {},
        ALTERNATIVE: {},
        REMOVED_HUB: {}
    }

    missing_nodes = {
        BASE: set(),
        ALTERNATIVE: set(),
        REMOVED_HUB: set()
    }

    for node in G_base.nodes:
        if node not in node_classes:
            missing_nodes[BASE].add(node)
            continue
        node_class = node_classes[node]
        if node_class not in values[BASE]:
            values[BASE][node_class] = 0
        values[BASE][node_class] += 1

    for node in G_A.nodes:
        if node not in node_classes:
            missing_nodes[ALTERNATIVE].add(node)
            continue

        node_class = node_classes[node]

        if node_class not in values[ALTERNATIVE]:
            values[ALTERNATIVE][node_class] = 0
        values[ALTERNATIVE][node_class] += 1

    for node in G_WO_A.nodes:
        if node not in node_classes:
            missing_nodes[REMOVED_HUB].add(node)
            continue

        node_class = node_classes[node]

        if node_class not in values[REMOVED_HUB]:
            values[REMOVED_HUB][node_class] = 0

        values[REMOVED_HUB][node_class] += 1

    df = pd.DataFrame(values)

    # Reset index so class labels become a column
    df = df.reset_index().melt(id_vars='index', var_name='group', value_name='count')

    # Rename columns for clarity
    df.rename(columns={'index': 'class'}, inplace=True)
    plt.figure(figsize=(10, 5))
    df['percent'] = df.groupby('group')['count'].transform(lambda x: x / x.sum() * 100)
    sns.barplot(x="group", y="percent", hue="class", data=df, palette=COLORS)
    plt.ylabel("Percent")
    plt.title("Distribution of node classes for all three networks")
    plt.tight_layout()
    plt.show()
    pass


def directed_network_summary(G):
    """
    Calculate comprehensive summary statistics for a directed network.
    
    Computes network metrics including node/edge counts, density, connected
    components, path lengths, clustering, assortativity, and global efficiency.
    
    Parameters:
    -----------
    G : nx.DiGraph
        Input directed graph
        
    Returns:
    --------
    dict
        Dictionary containing all calculated network metrics
    """
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()

    density = nx.density(G)

    # Strongly and weakly connected components
    n_weak_components = nx.number_weakly_connected_components(G)
    n_strong_components = nx.number_strongly_connected_components(G)
    largest_weak_cc = len(max(nx.weakly_connected_components(G), key=len))

    # Average path length & diameter (on largest strongly connected component if possible)
    if n_nodes > 1:
        if nx.is_strongly_connected(G):
            Gc = G
        else:
            Gc = G.subgraph(max(nx.strongly_connected_components(G), key=len))
        avg_path = nx.average_shortest_path_length(Gc)
        diameter = nx.diameter(Gc)
    else:
        avg_path = 0
        diameter = 0

    # Clustering coefficient (directed version)
    clustering = nx.average_clustering(G.to_undirected())

    # Assortativity (degree correlation)
    assortativity = nx.degree_assortativity_coefficient(G)

    # Global efficiency
    efficiency = nx.global_efficiency(G.to_undirected())

    return {
        'Nodes': n_nodes,
        'Edges': n_edges,
        'Density': round(density, 3),
        'Weak Components': n_weak_components,
        'Strong Components': n_strong_components,
        'Largest Weak CC': largest_weak_cc,
        'Avg Path Length (SCC)': round(avg_path, 3),
        'Diameter (SCC)': diameter,
        'Clustering': round(clustering, 3),
        'Assortativity': round(assortativity, 3),
        'Global Efficiency': round(efficiency, 3)
    }


def plot_datasets(baseline, alternative, removed_hub, measure,
                  labels=(BASE, ALTERNATIVE, REMOVED_HUB)):
    """
    Create errorbar plots for all three networks showing centrality measures.
    
    Generates separate subplots for baseline, alternative, and filtered networks,
    displaying mean values with standard error for different node classes.
    
    Parameters:
    -----------
    baseline : pd.DataFrame
        Centrality statistics for baseline network
    alternative : pd.DataFrame
        Centrality statistics for alternative network
    removed_hub : pd.DataFrame
        Centrality statistics for filtered network
    measure : str
        Name of the centrality measure to plot
    labels : tuple, optional
        Labels for the three networks (default: BASE, ALTERNATIVE, REMOVED_HUB)
    """

    baseline = baseline[baseline["measure"] == measure]
    alternative = alternative[alternative["measure"] == measure]
    removed_hub = removed_hub[removed_hub["measure"] == measure]

    titles = labels
    dfs = [baseline, alternative, removed_hub]
    dict = {
        UNTRUST: "UT",
        TRUST: "T",
        UNSCORED: "US"
    }

    # your mapping: e.g. {"T": 0, "US": 1, "UT": 2}
    class_to_x = dict

    idx = 0
    for df, title, color in zip(dfs, titles, COLORS):

        fig, ax = plt.subplots(figsize=(4, 7))

        # store label y-positions per x to avoid overlap
        label_positions = {x: [] for x in class_to_x.values()}

        # choose minimum gap between labels (tune if needed)
        min_gap = 0.0005

        for i, row in df.iterrows():
            xpos = class_to_x[row['class']]
            mean = row["mean"]
            se = row["se"]

            # plot point + error bar
            ax.errorbar(
                x=xpos,
                y=mean,
                yerr=se,
                fmt='s',
                capsize=8,
                markersize=8,
                ecolor='gray',
                color=COLOR_DICT[row['class']],
                linewidth=2
            )

            # --- collision-free label placement ---
            base_y = mean + se
            ypos = base_y

            # adjust label upward if too close to others
            for existing_y in sorted(label_positions[xpos]):
                if abs(ypos - existing_y) < min_gap:
                    ypos = existing_y + min_gap

            # store final position
            label_positions[xpos].append(ypos)

            # add label
            ax.text(
                xpos,
                ypos,
                f"{mean:.9f}",
                ha='center',
                va='bottom',
                fontsize=10
            )

        # formatting
        ax.set_xticks(list(class_to_x.values()))
        ax.set_xticklabels(list(class_to_x.values()), fontsize=16)

        ax.grid(True, axis='y', linestyle='--', alpha=0.5)

        if idx == 0:
            ax.set_ylabel(f"Mean {measure}", fontsize=16)
        idx += 1

        # tighten limits around plotted values
        means = df["mean"]
        ses = df["se"]
        ax.set_ylim(
            means.min() - 3 * ses.max(),
            max(label_positions[x][-1] for x in label_positions) + 3 * ses.max()
        )

        plt.tight_layout()
        plt.show()


def plot_datasets2(baseline, alternative, removed_hub, measure,
                  labels=(BASE, ALTERNATIVE, REMOVED_HUB)):
    """
    Create minimalist errorbar plots with smart label placement for three networks.
    
    Generates errorbar visualizations with minimal styling, avoiding label overlap
    through intelligent positioning and optional connecting lines.
    
    Parameters:
    -----------
    baseline : pd.DataFrame
        Centrality statistics for baseline network
    alternative : pd.DataFrame
        Centrality statistics for alternative network
    removed_hub : pd.DataFrame
        Centrality statistics for filtered network
    measure : str
        Name of the centrality measure to plot
    labels : tuple, optional
        Labels for the three networks (default: BASE, ALTERNATIVE, REMOVED_HUB)
    """

    baseline = baseline[baseline["measure"] == measure]
    alternative = alternative[alternative["measure"] == measure]
    removed_hub = removed_hub[removed_hub["measure"] == measure]

    titles = labels
    dfs = [baseline, alternative, removed_hub]
    class_to_x = {
        UNTRUST: "UT",
        TRUST: "T",
        UNSCORED: "US"
    }

    idx = 0
    for df, title in zip(dfs, titles):

        fig, ax = plt.subplots(figsize=(4, 7))

        # Collect all data points first for smart label placement
        points = []
        xpos_map = {"T": 0, "US": 1, "UT": 2}

        for i, row in df.iterrows():
            xpos_label = class_to_x[row['class']]
            xpos = xpos_map[xpos_label]
            mean = row["mean"]
            se = row["se"]
            color = COLOR_DICT[row['class']]
            points.append({
                'xpos': xpos,
                'xpos_label': xpos_label,
                'mean': mean,
                'se': se,
                'color': color
            })

        # Sort points by mean value for smart label placement
        points_sorted = sorted(points, key=lambda p: p['mean'])

        # Calculate label positions to avoid overlap
        label_info = []
        for p in points:
            label_info.append({
                'xpos': p['xpos'],
                'mean': p['mean'],
                'se': p['se'],
                'label_y': p['mean'] + p['se']
            })

        # Sort by y position and adjust overlapping labels
        label_info_sorted = sorted(label_info, key=lambda x: x['label_y'])

        # Get y-axis range for calculating minimum gap
        all_means = [p['mean'] for p in points]
        all_ses = [p['se'] for p in points]
        y_range = max(all_means) + max(all_ses) - (min(all_means) - max(all_ses))
        min_gap = y_range * 0.06  # 6% of y-range as minimum gap

        # Adjust labels to avoid overlap
        for i in range(1, len(label_info_sorted)):
            prev = label_info_sorted[i - 1]
            curr = label_info_sorted[i]
            if curr['label_y'] - prev['label_y'] < min_gap:
                curr['label_y'] = prev['label_y'] + min_gap

        # Create lookup for adjusted label positions
        label_y_lookup = {(p['xpos'], p['mean']): p['label_y'] for p in label_info_sorted}

        # Plot points and labels
        for p in points:
            xpos = p['xpos']
            mean = p['mean']
            se = p['se']
            color = p['color']

            # Minimal style: thin vertical line with small horizontal caps
            ax.vlines(xpos, mean - se, mean + se,
                      color=color, linewidth=1.5, alpha=0.8)
            ax.hlines([mean - se, mean + se],
                      xpos - 0.08, xpos + 0.08, color=color, linewidth=1.5, alpha=0.8)
            ax.scatter(xpos, mean, s=60, color=color, zorder=5)

            # Get adjusted label position
            label_y = label_y_lookup[(xpos, mean)]

            # Add label with offset based on x position to spread horizontally
            x_offset = (xpos - 1) * 0.15  # Spread labels left/right based on position

            ax.annotate(
                f"{mean:.9f}",
                xy=(xpos, mean + se),
                xytext=(xpos + x_offset, label_y + min_gap * 0.3),
                ha='center',
                va='bottom',
                fontsize=10,
                arrowprops=dict(arrowstyle='-', color='gray', alpha=0.5, lw=0.5) if abs(
                    label_y - (mean + se)) > min_gap * 0.5 else None
            )

        # Styling
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["T", "US", "UT"], fontsize=16)
        ax.set_xlim(-0.5, 2.5)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cccccc')
        ax.spines['bottom'].set_color('#cccccc')
        ax.tick_params(colors='#666666')
        ax.set_facecolor('#fafafa')
        ax.grid(axis='y', linestyle='--', alpha=0.3, color='#999999')

        if idx == 0:
            ax.set_ylabel(f"Mean {measure}", fontsize=16, color='#333333')
        idx += 1

        # Tighten limits around plotted values
        means = df["mean"]
        ses = df["se"]
        max_label_y = max(p['label_y'] for p in label_info_sorted)
        ax.set_ylim(
            means.min() - 3 * ses.max(),
            max_label_y + 2 * min_gap
        )

        plt.tight_layout()
        plt.savefig(f'{title}.png', dpi=150, bbox_inches='tight', facecolor='white')
        plt.show()


def plot_class_percentages_for_all_networks(descriptor_file_path, baseline_path, alternative_path):
    """
    Create pie charts showing node class distribution for all networks.
    
    Generates individual pie charts for baseline, alternative, and filtered
    networks showing the distribution of node trustworthiness classes.
    
    Parameters:
    -----------
    descriptor_file_path : str
        Path to article descriptor CSV file
    baseline_path : str
        Path to baseline network CSV file
    alternative_path : str
        Path to alternative network CSV file
    """
    node_classes = get_node_classes(descriptor_file_path)
    graphs = get_graphs(baseline_path, alternative_path)

    titles = ["Baseline", "Reverse Network", "Filtered Reverse Network"]

    for i in range(len(graphs)):
        class_counts = {
            TRUST : 0,
            UNTRUST : 0,
            UNSCORED : 0
        }

        graph = graphs[i]
        for node in graph.nodes():

            class_counts[node_classes[node]] += 1



        plt.figure(figsize=(6,6))
        plt.pie(
            class_counts.values(),
            labels=class_counts.keys(),
            colors=COLORS,
            autopct='%1.1f%%',
            startangle=90
        )
        plt.title(f'Distribution of Node Classes of {titles[i]}')
        plt.show()


def get_common_articles(descriptor_file_path, baseline_path, alternative_path):
    """
    Analyze and visualize common nodes across different network versions.
    
    Creates bar chart showing how many nodes from each class in baseline appear
    in alternative and filtered networks.
    
    Parameters:
    -----------
    descriptor_file_path : str
        Path to article descriptor CSV file
    baseline_path : str
        Path to baseline network CSV file
    alternative_path : str
        Path to alternative network CSV file
    """
    node_classes = get_node_classes(descriptor_file_path)
    G_base, G_reverse, G_filtered = list(get_graphs(baseline_path, alternative_path))

    common_nodes = {
        ALTERNATIVE: {},
        REMOVED_HUB: {}
    }

    base_line_counts = {
        TRUST : 0,
        UNSCORED: 0,
        UNTRUST : 0,
    }
    for node in G_base.nodes():
        base_line_counts[node_classes[node]] += 1

        if G_reverse.has_node(node):
            node_class = node_classes[node]
            if node_class not in common_nodes[ALTERNATIVE]:
                common_nodes[ALTERNATIVE][node_class] = set()
            common_nodes[ALTERNATIVE][node_classes[node]].add(node)


        if G_filtered.has_node(node):
            node_class = node_classes[node]
            if node_class not in common_nodes[REMOVED_HUB]:
                common_nodes[REMOVED_HUB][node_class] = set()
            common_nodes[REMOVED_HUB][node_classes[node]].add(node)

    reverse_data = [ len(set) for set in common_nodes[ALTERNATIVE].values()]
    filtered_data = [ len(set) for set in common_nodes[REMOVED_HUB].values()]
    # Example data
    data = {
        'Class': base_line_counts.keys(),
        'Baseline': base_line_counts.values(),
        'Reverse': reverse_data,
        'Filtered': filtered_data,
    }

    df = pd.DataFrame(data)

    # Calculate percentages of baseline for labels
    # Calculate percentages for overlap bars
    df['Pct_Reverse'] = df['Reverse'] / df['Baseline'] * 100
    df['Pct_Filtered'] = df['Filtered'] / df['Baseline'] * 100

    # Prepare data for plotting
    df_melted = df.melt(id_vars='Class', value_vars=['Baseline', 'Reverse', 'Filtered'],
                        var_name='Network', value_name='Nodes')

    # Rename networks for clarity
    df_melted['Network'] = df_melted['Network'].replace({
        'Baseline': 'Baseline',
        'Overlap_Net2': 'Reverse',
        'Overlap_Net3': 'Filtered'
    })

    # Melt for seaborn

    plt.figure(figsize=(10, 5))
    ax = sns.barplot(data=df_melted,  x='Class', y='Nodes', hue='Network', palette=COLORS)
    # Add text labels on top of bars
    # Add percentage labels only on overlap bars
    for p, network, class_name in zip(ax.patches, df_melted['Network'], df_melted['Class']):
        if network in ['Reverse', 'Filtered']:
            # Get percentage for this class and network
            pct_col = f'Pct_{network.replace(" ", "_")}'
            percent = df.loc[df['Class'] == class_name, pct_col].values[0]
            # Center text on the bar
            x = p.get_x() + p.get_width() / 2
            y = p.get_height() + max(df['Baseline']) * 0.001
            ax.text(x, y, f'{percent:.1f}%', ha='center', fontsize=10)
    plt.title('Overlap of Nodes per Class with Baseline Network')
    plt.ylabel('Number of Nodes in log scale')
    plt.yscale('log')
    plt.show()

    t = 2


def calculate_assortativity(G, classes, node_classes):
    """
    Calculate assortativity coefficient for node classes in graph.
    
    Measures the tendency of nodes to connect to other nodes of the same class,
    indicating homophilic (positive) or heterophilic (negative) network patterns.
    
    Parameters:
    -----------
    G : nx.DiGraph
        Input directed graph
    classes : list
        List of class labels
    node_classes : dict
        Mapping of node IDs to class labels
        
    Returns:
    --------
    float
        Assortativity coefficient value
    """
    # Create numerical mapping for classes
    node_values = {node: node_classes[node]
                   for node in G.nodes() if node in node_classes}
    nx.set_node_attributes(G, node_values, "class_label")

    assortativity = nx.attribute_assortativity_coefficient(G, "class_label")
    return assortativity


def common_nodes_same_class_degree(G1, G2, class_label, df=None):
    """
    Calculate same-class degree for common nodes across two graphs.
    
    Returns degree computed only for edges between nodes of the same class,
    for nodes present in both graphs.
    
    Parameters:
    -----------
    G1 : nx.DiGraph
        First input graph (with node attributes)
    G2 : nx.DiGraph
        Second graph for common node filtering
    class_label : str
        Target class label for analysis
    df : pd.DataFrame, optional
        Dataframe with page_id and title columns to replace node IDs with titles
        
    Returns:
    --------
    dict
        Mapping of node ID/title to same-class degree
    """

    # 1. Nodes in G1 with the given class_label
    nodes_with_label = {n for n, data in G1.nodes(data=True) if data.get("class_label") == class_label}

    # 2. Filter nodes that also exist in G2
    common_nodes = nodes_with_label.intersection(G2.nodes())

    # 3. Compute same-class degree for these nodes in G1
    degree_dict = {node: 0 for node in common_nodes}
    seen_pairs = set()

    for node in nodes_with_label:
        # Out-edges
        for _, v in G1.out_edges(node):
            if v == node or v not in common_nodes:
                continue  # skip self-loops and nodes outside common_nodes

            pair = frozenset([node, v])
            if pair not in seen_pairs:
                degree_dict[node] += 1
                degree_dict[v] += 1  # count the edge for both endpoints
                seen_pairs.add(pair)

    # 4. Replace node_id with title if df is provided
    if df is not None:
        id_to_title = dict(zip(df["page_id"], df["title"]))
        degree_dict = {id_to_title.get(node, node): deg for node, deg in degree_dict.items()}

    return degree_dict


def show_scatter_plot():
    """
    Create scatter plot visualization of trustworthiness data.
    
    Retrieves average reputation scores and reference domain counts from
    database and displays scatter plot.
    """
    db = Database()
    data = db.get_specific_data("avg_reputation_score, number_references_rep_score")


def plot_trustworthiness_distributions(file_path, domain_count_limit=20):
    """
    Create violin plots showing trustworthiness distributions by domain count.
    
    Filters articles by maximum domain count and creates violin plot visualization
    with correlation analysis between domain count and trustworthiness.
    
    Parameters:
    -----------
    file_path : str
        Path to article descriptor CSV file
    domain_count_limit : int, optional
        Maximum number of domains to include in plot (default: 20)
    """
    df = pd.read_csv(file_path)
    # Assuming your columns are named 'trustworthiness_score' and 'number_domains'
    # Adjust column names if needed
    trustworthiness_col = 'avg_reputation_score'
    domains_col = 'number_references_rep_score'
    # Option 1: FILTER BY DOMAIN COUNT
    # Keep only articles with domains 1-20 (removes rare cases with many domains)
    df_filtered = df[df[domains_col] <= domain_count_limit].copy()


    df_filtered = df_filtered.dropna(subset=[trustworthiness_col])

    fig, ax = plt.subplots(figsize=(16, 6))

    # Create violin plot with only filtered data
    sns.violinplot(data=df_filtered, x=domains_col, y=trustworthiness_col, ax=ax, palette='Set2')

    # Get sample sizes
    sample_sizes = df_filtered[domains_col].value_counts().sort_index()

    # Create new x-axis labels with article counts
    x_labels = [f"{domain}\n(n={sample_sizes[domain]})" for domain in sorted(df_filtered[domains_col].unique())]
    ax.set_xticklabels(x_labels, fontsize=10)

    # Customize
    ax.set_xlabel('Number of Domains', fontsize=14, fontweight='bold')
    ax.set_ylabel('Trustworthiness Score', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.show()

    print(f"Original data points: {len(df)}")
    print(f"Filtered data points: {len(df_filtered)}")
    print(f"\nSample sizes per domain count:")
    print(sample_sizes)

    correlation, p_value = spearmanr(df_filtered[domains_col],
                                     df_filtered[trustworthiness_col])

    print(f"Correlation: {correlation:.4f}")
    print(f"P-value: {p_value:.10e}")



    # Get scores for single-domain vs multi-domain articles
    single_domain = df_filtered[df_filtered[domains_col] == 1][trustworthiness_col]
    multi_domain = df_filtered[df_filtered[domains_col] >= 5][trustworthiness_col]

    # Test if variance differs significantly
    stat, p_value = levene(single_domain, multi_domain)

    print(f"Levene's test p-value: {p_value:.4f}")
    print(f"Single-domain std: {single_domain.std():.4f}")
    print(f"Multi-domain std: {multi_domain.std():.4f}")


def get_mean_std_of_selected_attributes(file_path, columns):
    """
    Calculate summary statistics and statistical tests for selected attributes.
    
    Computes mean, std, and median by class, performs Kruskal-Wallis and
    Mann-Whitney U tests, and calculates effect sizes (Cohen's d).
    
    Parameters:
    -----------
    file_path : str
        Path to article descriptor CSV file
    columns : list
        List of column names to analyze
        
    Returns:
    --------
    pd.DataFrame
        Summary statistics grouped by class
    """
    df = pd.read_csv(file_path, header=0)
    # Apply condition to each row to classify it
    df["avg_reputation_score"] = df.apply(classify, axis=1)
    #df = df[(df["number_references_rep_score"] <= 2) & (df["number_references_rep_score"] > 0)]
    # Group by class and compute summary statistics
    summary = (
        df.groupby("avg_reputation_score")[columns]
          .agg(['mean', 'std', "median"])
    )

    # Flatten MultiIndex columns: (col, stat) → col_stat
    summary.columns = ['_'.join(col).strip() for col in summary.columns.values]
    class_col = "avg_reputation_score"
    features = [
        'article_length',
        'total_revisions',
        'total_references',
        'user_count',
        'anon_count',
        'bot_count',
        'num_distinct_reference_domains'
    ]

    print("=" * 100)
    print("KRUSKAL-WALLIS TEST: Statistical Significance for Each Feature Across Three Classes")
    print("=" * 100)

    # Store results for summary
    results = []

    for feature in features:
        # Get data for each class
        trustworthy = df[df[class_col] == 'Trustworthy'][feature].dropna()
        untrustworthy = df[df[class_col] == 'Untrustworthy'][feature].dropna()

        # Perform Kruskal-Wallis test
        h_stat, p_value = stats.kruskal(trustworthy, untrustworthy)

        # Determine significance
        significance = "✓ SIGNIFICANT" if p_value < 0.05 else "✗ NOT significant"

        # Print results
        print(f"\n{feature.upper()}")
        print("-" * 100)
        print(f"H-statistic: {h_stat:.6f}")
        print(f"P-value: {p_value:.2e}")
        print(f"Result: {significance} (p {'<' if p_value < 0.05 else '>'} 0.05)")

        # Store for summary table
        results.append({
            'Feature': feature,
            'H-statistic': h_stat,
            'P-value': f"{p_value:.2e}",
            'Significant': significance
        })

    # Print summary table
    print("\n" + "=" * 100)
    print("SUMMARY TABLE")
    print("=" * 100)
    summary_df = pd.DataFrame(results)
    print(summary_df.to_string(index=False))

    # LaTeX table format
    print("\n" + "=" * 100)
    print("LATEX TABLE FORMAT")
    print("=" * 100)
    print("\n\\begin{tabular}{l|c|c}")
    print("\\hline")
    print("Feature & H-statistic & p-value \\\\")
    print("\\hline")
    for result in results:
        sig = "***" if "SIGNIFICANT" in result['Significant'] else ""
        print(f"{result['Feature']} & {result['H-statistic']:.4f} & {result['P-value']} {sig} \\\\")
    print("\\hline")
    print("\\end{tabular}")
    print("\n*** $p < 0.05$ (statistically significant)")

    # Count how many are significant
    sig_count = sum(1 for r in results if "SIGNIFICANT" in r['Significant'])
    print(
        f"\n\nSummary: {sig_count}/{len(features)} features show statistically significant differences across classes.")



    for feature in features:
        print("FEATURE ", feature)
        trustworthy = df[df[class_col] == 'Trustworthy'][feature]
        untrustworthy = df[df[class_col] == 'Untrustworthy'][feature]

        # P-value
        u_stat, p_value = mannwhitneyu(trustworthy, untrustworthy)

        # Effect size (Cohen's d)
        cohens_d = (trustworthy.mean() - untrustworthy.mean()) / np.sqrt((trustworthy.std() ** 2 + untrustworthy.std() ** 2) / 2)


        print(f"p-value: {p_value:.4f}")
        print(f"Cohen's d: {cohens_d:.4f}")
        print(f"Effect: {'Small' if abs(cohens_d) < 0.5 else 'Medium' if abs(cohens_d) < 0.8 else 'Large'}")
        print()

    return summary


def trust_untrust_dependency(file_path):
    """
    Analyze dependency between domain count and article trustworthiness.
    
    Performs statistical tests (Chi-square, Point-biserial correlation) to determine
    if domain count is associated with trustworthiness classification.
    
    Parameters:
    -----------
    file_path : str
        Path to article descriptor CSV file
    """
    df = pd.read_csv(file_path, header=0)
    # Apply condition to each row to classify it
    df["class"] = df.apply(classify, axis=1)
    # Assuming your dataframe is called 'df' and has columns:
    # - 'class' (with values 'Trustworthy', 'Untrustworthy', 'Unscored')
    # - 'domain_count' (or whatever your column is called for number of domains used for scoring)

    # Filter out Unscored articles (since they are not relevant for this analysis)
    df_scored = df[df['class'].isin(['Trustworthy', 'Untrustworthy'])].copy()

    # 1. Overall proportion of Untrustworthy articles
    total_trust = (df_scored['class'] == 'Trustworthy').sum()
    total_untrust = (df_scored['class'] == 'Untrustworthy').sum()
    overall_proportion = total_untrust / (total_trust + total_untrust)

    print("=" * 60)
    print("OVERALL STATISTICS")
    print("=" * 60)
    print(f"Total Trustworthy: {total_trust}")
    print(f"Total Untrustworthy: {total_untrust}")
    print(f"Overall Untrustworthy proportion: {overall_proportion:.4f} ({overall_proportion * 100:.2f}%)")
    print()

    # 2. Proportion of Untrustworthy articles by domain count
    print("=" * 60)
    print("PROPORTION OF UNTRUSTWORTHY BY DOMAIN COUNT")
    print("=" * 60)

    proportions_by_dc = df_scored.groupby('number_references_rep_score').apply(
        lambda x: pd.Series({
            'total': len(x),
            'trustworthy': (x['class'] == 'Trustworthy').sum(),
            'untrustworthy': (x['class'] == 'Untrustworthy').sum(),
            'untrust_proportion': (x['class'] == 'Untrustworthy').sum() / len(x)
        })
    ).reset_index()

    print(proportions_by_dc.to_string(index=False))
    print()

    # 3. Summary for low domain counts (1-5) vs higher domain counts (6+)
    print("=" * 60)
    print("COMPARISON: LOW VS HIGH DOMAIN COUNTS")
    print("=" * 60)

    low_dc = df_scored[df_scored['number_references_rep_score'] <= 5]
    high_dc = df_scored[df_scored['number_references_rep_score'] > 5]

    low_dc_proportion = (low_dc['class'] == 'Untrustworthy').sum() / len(low_dc)
    high_dc_proportion = (high_dc['class'] == 'Untrustworthy').sum() / len(high_dc)

    print(f"Domain count 1-5:")
    print(f"  Total articles: {len(low_dc)}")
    print(f"  Untrustworthy: {(low_dc['class'] == 'Untrustworthy').sum()}")
    print(f"  Proportion: {low_dc_proportion:.4f} ({low_dc_proportion * 100:.2f}%)")
    print()
    print(f"Domain count 6+:")
    print(f"  Total articles: {len(high_dc)}")
    print(f"  Untrustworthy: {(high_dc['class'] == 'Untrustworthy').sum()}")
    print(f"  Proportion: {high_dc_proportion:.4f} ({high_dc_proportion * 100:.2f}%)")
    print()

    # 4. Statistical test: Chi-square test for independence
    print("=" * 60)
    print("CHI-SQUARE TEST: IS DOMAIN COUNT ASSOCIATED WITH CLASS?")
    print("=" * 60)


    # Create contingency table: low vs high domain count × class
    contingency_table = pd.crosstab(
        df_scored['number_references_rep_score'] <= 5,  # True = low, False = high
        df_scored['class']
    )
    contingency_table.index = ['High (>5)', 'Low (1-5)']

    print("Contingency table:")
    print(contingency_table)
    print()

    chi2, p_value, dof, expected = chi2_contingency(contingency_table)
    print(f"Chi-square statistic: {chi2:.4f}")
    print(f"p-value: {p_value:.6f}")
    print(f"Degrees of freedom: {dof}")
    print()

    if p_value < 0.05:
        print("Result: Statistically significant association between domain count and class (p < 0.05)")
    else:
        print("Result: No statistically significant association between domain count and class (p >= 0.05)")
    print()

    # 5. Correlation between domain count and being untrustworthy
    print("=" * 60)
    print("POINT-BISERIAL CORRELATION")
    print("=" * 60)


    # Convert class to binary: 1 = Untrustworthy, 0 = Trustworthy
    df_scored['is_untrustworthy'] = (df_scored['class'] == 'Untrustworthy').astype(int)

    corr, p_val = pointbiserialr(df_scored['number_references_rep_score'], df_scored['is_untrustworthy'])
    print(f"Point-biserial correlation: {corr:.4f}")
    print(f"p-value: {p_val:.6f}")
    print()

    if corr < 0:
        print(
            "Interpretation: Negative correlation suggests that lower domain counts are associated with higher likelihood of being Untrustworthy")
    else:
        print(
            "Interpretation: Positive correlation suggests that higher domain counts are associated with higher likelihood of being Untrustworthy")


def new_error_bars(baseline_data, reverse_data, filtered_data, categories, colors, 
                  baseline_output_path, reverse_output_path, filtered_output_path, ylabel=None):
    """
    Create minimal style errorbar plots for three datasets.
    
    Generates professional quality errorbar visualizations with customizable
    colors, categories, and output paths.
    
    Parameters:
    -----------
    baseline_data : dict
        Baseline data with keys for each category containing (mean, lower_error, upper_error)
    reverse_data : dict
        Reverse network data with same structure as baseline_data
    filtered_data : dict
        Filtered network data with same structure as baseline_data
    categories : list
        List of category labels
    colors : list
        List of colors for each category
    baseline_output_path : str
        Path to save baseline plot
    reverse_output_path : str
        Path to save reverse plot
    filtered_output_path : str
        Path to save filtered plot
    ylabel : str, optional
        Label for y-axis (default: None)
    """

    def create_minimal_errorbar_plot(data, categories, colors, ylabel, filename):
        """
        Creates a minimal style errorbar plot.

        Parameters:
        - data: dict with keys for each category containing (mean, lower_error, upper_error)
        - categories: list of category labels
        - colors: list of colors for each category
        - ylabel: label for y-axis (None to hide)
        - filename: output filename
        """
        fig, ax = plt.subplots(figsize=(3.5, 4))

        x_pos = np.arange(len(categories))

        means = [data[cat][0] for cat in categories]
        lower_errors = [data[cat][1] for cat in categories]
        upper_errors = [data[cat][2] for cat in categories]

        for i, (x, y, color) in enumerate(zip(x_pos, means, colors)):
            # Minimal thin lines with small horizontal caps
            ax.vlines(x, y - lower_errors[i], y + upper_errors[i],
                      color=color, linewidth=1.5, alpha=0.8)
            ax.hlines([y - lower_errors[i], y + upper_errors[i]],
                      x - 0.08, x + 0.08, color=color, linewidth=1.5, alpha=0.8)
            ax.scatter(x, y, s=60, color=color, zorder=5)

            # Add value labels
            ax.annotate(f'{y:.2f}', (x, y), textcoords='offset points',
                        xytext=(0, 14), ha='center', fontsize=9, color='#333333')

        # Styling
        ax.set_xticks(x_pos)
        ax.set_xticklabels(categories)
        ax.set_xlim(-0.5, len(categories) - 0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cccccc')
        ax.spines['bottom'].set_color('#cccccc')
        ax.tick_params(colors='#666666')
        ax.set_facecolor('#fafafa')
        ax.grid(axis='y', linestyle='--', alpha=0.3, color='#999999')

        if ylabel:
            ax.set_ylabel(ylabel, fontsize=11, color='#333333')

        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='white')
        plt.show()

    # Create three separate plots
    create_minimal_errorbar_plot(baseline_data, categories, colors, ylabel, baseline_output_path)
    create_minimal_errorbar_plot(reverse_data, categories, colors, ylabel, reverse_output_path)
    create_minimal_errorbar_plot(filtered_data, categories, colors, ylabel, filtered_output_path)


def get_class_percentages(graph, node_classes):
    """
    Calculate percentage of nodes per class in a graph.
    
    Parameters:
    -----------
    graph : nx.DiGraph
        Input graph
    node_classes : dict
        Mapping of node IDs to class names
        
    Returns:
    --------
    dict
        Mapping of class names to their percentages
    """
    # Get classes for all nodes in the graph
    classes = [node_classes[node] for node in graph.nodes() if node in node_classes]

    # Count occurrences of each class
    class_counts = Counter(classes)

    # Calculate percentages
    total = len(classes)
    if total == 0:
        return {}

    percentages = {cls: (count / total) * 100 for cls, count in class_counts.items()}
    print(percentages)
    return percentages


def percentage_domains_used_per_class(descriptor_file_path):
    """
    Analyze percentage of references with reputation scores per class.
    
    Calculates what proportion of domain references have trustworthiness scores
    for trustworthy vs untrustworthy articles.
    
    Parameters:
    -----------
    descriptor_file_path : str
        Path to article descriptor CSV file
    """
    df = pd.read_csv(descriptor_file_path, header=0)
    # Apply condition to each row to classify it
    df["class"] = df.apply(classify, axis=1)

    # Filter to only Trustworthy and Untrustworthy
    df_scored = df[df['class'].isin(['Trustworthy', 'Untrustworthy'])].copy()

    # Calculate percentage of references that have a reputation score
    # Only for articles with at least one reference
    df_scored['domain_percentage'] = df_scored.apply(
        lambda row: (row['number_references_rep_score'] / row['total_references']) * 100
        if row['total_references'] > 0 else 0,
        axis=1
    )

    # Check for any remaining inf values
    print(f"Inf values: {(df_scored['domain_percentage'] == float('inf')).sum()}")
    print(f"NaN values: {df_scored['domain_percentage'].isna().sum()}")
    print()

    # Overall statistics
    print("=" * 60)
    print("PERCENTAGE OF REFERENCES WITH REPUTATION SCORE")
    print("=" * 60)
    print(f"Mean: {df_scored['domain_percentage'].mean():.2f}%")
    print(f"Median: {df_scored['domain_percentage'].median():.2f}%")
    print(f"Std: {df_scored['domain_percentage'].std():.2f}%")
    print()

    # Statistics by class
    print("=" * 60)
    print("BY CLASS")
    print("=" * 60)
    for class_name in ['Trustworthy', 'Untrustworthy']:
        subset = df_scored[df_scored['class'] == class_name]['domain_percentage']
        print(f"{class_name}:")
        print(f"  Mean: {subset.mean():.2f}%")
        print(f"  Median: {subset.median():.2f}%")
        print(f"  Std: {subset.std():.2f}%")
        print()

    # Optional: How many articles have zero references?
    print("=" * 60)
    print("ARTICLES WITH ZERO REFERENCES")
    print("=" * 60)
    print(f"Total: {(df_scored['total_references'] == 0).sum()}")
    for class_name in ['Trustworthy', 'Untrustworthy']:
        subset = df_scored[df_scored['class'] == class_name]
        zero_refs = (subset['total_references'] == 0).sum()
        print(f"{class_name}: {zero_refs}")


def minimalist_linechart(baseline_kcore_path, reverse_kcore_path, filtered_kcore_path,
                        baseline_output_path, reverse_output_path, filtered_output_path):
    """
    Create minimalist line charts showing k-core decomposition results.
    
    Generates three separate plots for baseline, reverse, and filtered networks
    with professional styling and logarithmic y-axis.
    
    Parameters:
    -----------
    baseline_kcore_path : str
        Path to baseline k-core CSV file
    reverse_kcore_path : str
        Path to reverse network k-core CSV file
    filtered_kcore_path : str
        Path to filtered network k-core CSV file
    baseline_output_path : str
        Path to save baseline plot
    reverse_output_path : str
        Path to save reverse plot
    filtered_output_path : str
        Path to save filtered plot
    """

    # Read all data
    df_baseline = pd.read_csv(baseline_kcore_path)
    df_reverse = pd.read_csv(reverse_kcore_path)
    df_filtered = pd.read_csv(filtered_kcore_path)

    # Colors matching the thesis figure style (orange, blue, green)
    colors = {
        'Trustworthy': '#E67E22',  # Orange
        'Unscored': '#3498DB',  # Blue
        'Untrustworthy': '#27AE60'  # Green
    }

    def create_kcore_plot(df, title, filename, show_ylabel=False, show_legend=False):
        """Create a single k-core plot with consistent styling."""

        fig, ax = plt.subplots(figsize=(4, 6))

        # Plot each series
        for col in ['Trustworthy', 'Unscored', 'Untrustworthy']:
            ax.plot(df['k-core'], df[col], '-', color=COLOR_DICT[col],
                    linewidth=2, label=col)

        # Log scale
        ax.set_yscale('log')

        # Axis labels
        ax.set_xlabel('k-core', fontsize=14)
        if show_ylabel:
            ax.set_ylabel('Node count (log scale)', fontsize=14)

        # Clean styling
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#CCCCCC')
        ax.spines['bottom'].set_color('#CCCCCC')

        # Light gray horizontal grid lines only
        ax.yaxis.grid(True, color='#E5E5E5', linestyle='-', linewidth=0.5)
        ax.xaxis.grid(False)

        # Background
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')

        # Legend (only if requested)
        if show_legend:
            ax.legend(frameon=False, loc='upper right', fontsize=12)

        # Title below the plot (like in thesis figure)
        #fig.text(0.5, 0.02, title, ha='center', fontsize=10)

        plt.tight_layout()

        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
        print(f"Saved: {filename}")

    # Create the three separate plots
    create_kcore_plot(df_baseline, '(a) Baseline',
                      baseline_output_path,
                      show_ylabel=True, show_legend=False)

    create_kcore_plot(df_reverse, '(b) Reverse network',
                      reverse_output_path,
                      show_ylabel=False, show_legend=False)

    create_kcore_plot(df_filtered, '(c) Filtered network',
                      filtered_output_path,
                      show_ylabel=False, show_legend=True)

    print("\nAll three plots created successfully!")


