"""
Plotting Utilities Module

Provides visualization functions for network analysis, statistical distributions,
and article data including heatmaps, histograms, box plots, and scatter plots.
"""

import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import norm
import math
from scipy.stats import poisson


def plot_betweenness_network(g, centrality):
    """
    Visualize network with node size proportional to betweenness centrality.
    
    Creates spring layout visualization with node colors indicating community
    structure and node sizes showing betweenness centrality values.
    
    Parameters:
    -----------
    g : nx.Graph
        NetworkX graph object to visualize
    centrality : dict
        Mapping of node IDs to betweenness centrality values
    """
    fig, ax = plt.subplots(figsize=(20, 15))
    pos = nx.spring_layout(g, seed=4572321)
    node_color = range(0, len(g.nodes()))
    node_size = [v * 200000 for v in centrality.values()]
    nx.draw_networkx(
        g,
        pos=pos,
        with_labels=False,
        node_color=node_color,
        node_size=node_size,
        edge_color="gainsboro",
        alpha=0.4,
    )

    font = {"color": "k", "fontweight": "bold", "fontsize": 20}
    ax.set_title("Gene functional association network (C. elegans)", font)
    font["color"] = "r"

    ax.text(
        0.80,
        0.10,
        "node color = community structure",
        horizontalalignment="center",
        transform=ax.transAxes,
        fontdict=font,
    )
    ax.text(
        0.80,
        0.06,
        "node size = betweenness centrality",
        horizontalalignment="center",
        transform=ax.transAxes,
        fontdict=font,
    )

    ax.margins(0.1, 0.05)
    fig.tight_layout()
    plt.axis("off")
    plt.show()


def plot_centrality_against_degree(metric, degree):
    """
    Create scatter plot comparing centrality metric against node degree.
    
    Parameters:
    -----------
    metric : dict
        Mapping of nodes to centrality metric values
    degree : dict
        Mapping of nodes to degree values
    """
    plt.scatter(list(metric.values()), list(degree.values()))
    plt.xlim(-0.00005, 0.0002)
    plt.xticks(rotation=45)
    plt.show()


def plot_hist(values, x_label, y_label, title, bins=10):
    """
    Create histogram visualization.
    
    Parameters:
    -----------
    values : array-like
        Data values to plot
    x_label : str
        Label for x-axis
    y_label : str
        Label for y-axis
    title : str
        Plot title
    bins : int, optional
        Number of histogram bins (default: 10)
    """
    plt.hist(values, bins=bins)
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.show()


def set_table_attributes(table):
    """
    Apply consistent formatting attributes to matplotlib table.
    
    Sets column width, font size, scaling, and alignment for table display.
    
    Parameters:
    -----------
    table : matplotlib.table.Table
        Table object to format
    """
    table.auto_set_column_width(col=1)
    table.auto_set_font_size(False)
    table.set_fontsize(14)

    table.scale(1, 2.5)
    for cell in table._cells:
        if cell[1] == 1:
            continue
        table._cells[cell]._text.set_horizontalalignment("left")


def plot_metrics(data, path, file):
    """
    Create 2x4 subplot figure with histograms and summary statistics tables.
    
    Generates comprehensive metric visualization with paired histograms and
    data tables. Saves output to PNG file in specified directory.
    
    Parameters:
    -----------
    data : dict
        Dictionary with 'title' key and indexed keys (row, col) for subplots.
        Each metric contains 'title', 'hist_data' dict, and 'table_data'
    path : str
        Base directory path for output
    file : str
        Filename to extract base name for output PNG
    """
    fig, ax = plt.subplots(2, 4, figsize=(40, 20))
    fig.suptitle(data["title"], fontsize=40)
    data.pop("title")
    fig.tight_layout(pad=8, w_pad=4, h_pad=8)

    for key in data.keys():
        ax[key[0], key[1]].hist(list(data[key]["hist_data"].values()))
        ax[key[0], key[1]].set_title(data[key]["title"], fontsize=40)
        ax[key[0], key[1]].tick_params(axis='y', labelsize=20)
        ax[key[0], key[1]].tick_params(axis='x', labelsize=20, rotation=45)
        ax[key[0], key[1] + 1].axis("off")
        ax[key[0], key[1] + 1].axis("tight")
        tab = ax[key[0], key[1] + 1].table(cellText=data[key]["table_data"], loc="center")
        set_table_attributes(tab)

    file_name = file.split(".")[0]
    plt.savefig(path + "hists/" + file_name + ".png")
    plt.clf()
    plt.cla()
    plt.close(fig)


def plot_heatmap(heatmap_values, title, empty_entries=False):
    """
    Create heatmap visualization with optional NaN handling.
    
    Displays 2D matrix as heatmap using viridis colormap. Can optionally
    mask NaN values to show only populated cells.
    
    Parameters:
    -----------
    heatmap_values : array-like
        2D array/matrix of values
    title : str
        Plot title
    empty_entries : bool, optional
        If True, mask NaN values; if False, include all values (default: False)
    """
    if empty_entries:
        df = pd.DataFrame(heatmap_values)
        df = df.astype(float)
        mask = df.isnull()

        cmap = sns.color_palette("viridis", as_cmap=True)

        plt.figure(figsize=(12, 10))
        sns.heatmap(df, mask=mask, cmap=cmap, cbar=True, linewidths=0.5, square=True, )
        plt.title(title, fontsize=16, pad=20)
        plt.subplots_adjust(top=0.82)
        plt.tight_layout()
        plt.show()
        return

    plt.figure(figsize=(12, 10))
    ax = sns.heatmap(heatmap_values, square=True, linewidth=0.1)
    plt.title(title, fontsize=16, pad=20)
    plt.subplots_adjust(top=0.82)
    plt.tight_layout()
    plt.show()


def plot_boxplot(data, title):
    """
    Create side-by-side box plots with and without outliers.
    
    Generates two subplots: one showing all data including outliers,
    one showing box plot with outliers hidden for comparison.
    
    Parameters:
    -----------
    data : array-like
        Data values to plot
    title : str
        Main plot title
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    sns.boxplot(data=data, ax=ax1, orient='h')
    ax1.set_title('Boxplot with Outliers')

    sns.boxplot(data=data, ax=ax2, showfliers=False, orient='h')
    ax2.set_title('Boxplot without Outliers')

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_barchart(values, counts, title, x_label, y_label, vertical=False):
    """
    Create bar chart visualization (horizontal or vertical orientation).
    
    Parameters:
    -----------
    values : array-like
        Category/value labels for bars
    counts : array-like
        Heights of bars
    title : str
        Plot title
    x_label : str
        X-axis label
    y_label : str
        Y-axis label
    vertical : bool, optional
        If True, create horizontal bar chart; if False, create vertical (default: False)
    """
    if vertical:
        plt.figure(figsize=(12, 18))
        plt.barh(values, counts)
    else:
        plt.figure(figsize=(18, 12))
        plt.bar(values, counts)
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()


def plot_scatterplot(x, y, x_label, y_label, title):
    """
    Create scatter plot visualization.
    
    Parameters:
    -----------
    x : array-like
        X-axis data values
    y : array-like
        Y-axis data values
    x_label : str
        X-axis label
    y_label : str
        Y-axis label
    title : str
        Plot title
    """
    plt.scatter(x, y)
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.tight_layout()
    plt.show()


def plot_normal_dist(item_list, poission=False, none_group=False):
    """
    Create subplots comparing normal/Poisson distributions for multiple items.
    
    Generates grid of distribution plots (max 3 columns) comparing trustworthy
    vs untrustworthy groups, optionally including an "unscored" group.
    
    Parameters:
    -----------
    item_list : list
        List of items to plot, each containing distribution parameters
    poission : bool, optional
        If True, use Poisson distribution; if False, use normal (default: False)
    none_group : bool, optional
        If True, include third distribution group (unscored) (default: False)
    """
    n = len(item_list)
    if n == 0:
       print("Nothing to plot.")
       return

    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))

    if rows == 1 and cols == 1:
       axes = [axes]
    else:
       axes = axes.flatten()

    for i, item in enumerate(item_list):
       plot_dist_axis(item, axes[i], poission, none_group)

    for j in range(n, len(axes)):
       axes[j].axis('off')

    fig.suptitle("Comparing distributions between Trustworthy and Untrustworthy groups", fontsize=15)
    plt.tight_layout()
    plt.show()


def plot_dist_axis(item, axes, poission, none_group):
    """
    Plot single distribution comparison on given axes.
    
    Compares probability distributions (normal or Poisson) for trustworthy
    vs untrustworthy data, optionally including unscored group.
    
    Parameters:
    -----------
    item : list/tuple
        Contains [name, mu_t, std_t, mu_u, std_u, ...] and optionally [mu_none, std_none]
    axes : matplotlib.axes.Axes
        Axes object to plot on
    poission : bool
        If True, plot Poisson distribution; if False, plot normal distribution
    none_group : bool
        If True, include unscored group in plot
    """
    k = 4
    mu_t = round(item[1], 4)
    std_t = round(item[2], 4)
    mu_u = round(item[3], 4)
    std_u = round(item[4], 4)
    mu_none = 0
    std_none = 1

    if none_group:
        mu_none = round(item[5], 4)
        std_none = round(item[6], 4)

    xmin1 = min(mu_t - k * std_t, mu_u - k * std_u)
    xmax1 = max(mu_t + k * std_t, mu_u + k * std_u)
    
    if poission and len(item) == 7:
        pmf_t = poisson.pmf(item[5], mu_t)
        pmf_u = poisson.pmf(item[6], mu_u)
        plt.stem(item[5], pmf_t, basefmt=" ", label="Trustworthy T")
        plt.stem(item[6], pmf_u, basefmt=" ", label="Trustworthy T")
    else:
        x1 = np.linspace(xmin1, xmax1, 1000)
        p_t1 = norm.pdf(x1, mu_t, std_t)
        p_u1 = norm.pdf(x1, mu_u, std_u)
        p_none = None
        if none_group:
            p_none = norm.pdf(x1, mu_none, std_none)

        axes.plot(x1, p_t1, color='r', linewidth=2, label='Trustworthy T')
        axes.plot(x1, p_u1, color='b', linewidth=2, label='Untrustworthy U')
        if none_group:
            axes.plot(x1, p_none, color='g', linewidth=2, label='None N')
            axes.fill_between(x1, p_none, color='g', alpha=0.2)

        axes.fill_between(x1, p_t1, color='r', alpha=0.2)
        axes.fill_between(x1, p_u1, color='b', alpha=0.2)

    axes.set_xlim(xmin1, xmax1)
    axes.set_title(item[0])
    if none_group:
        axes.set_xlabel(f"[T] μ: {mu_t}, σ: {std_t} \n [U] μ: {mu_u}, σ: {std_u} \n [N] μ: {mu_none}, σ: {std_none}", fontsize=14)
    else:
        axes.set_xlabel(f"[T] μ: {mu_t}, σ: {std_t} \n [U] μ: {mu_u}, σ: {std_u}", fontsize=14)
    axes.legend()
    axes.grid(True)
