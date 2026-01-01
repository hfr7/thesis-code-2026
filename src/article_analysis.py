"""
Article Analysis Module

This module provides comprehensive analysis functions for trustworthiness evaluation,
bot activity analysis, statistical testing, and visualization of article data.
"""

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
import random
from database import Database
from plotting_utilities import plot_scatterplot, plot_boxplot, plot_hist, plot_normal_dist
import scipy.stats as stats
from scipy.stats import norm
import seaborn as sns
import os
from collections import defaultdict

COLORS = sns.color_palette('pastel')
TRUST = "Trustworthy"
UNTRUST = "Untrustworthy"
UNSCORED = "Unscored"

COLORS = {
    TRUST: COLORS[0],
    UNTRUST: COLORS[2],
    UNSCORED: COLORS[1],
}


def analyze_trustworthiness(file):
    """
    Analyze trustworthiness scores against the number of reference domains.
    
    Creates visualizations including scatterplots, logarithmic scatterplots,
    and 2D histograms for both trustworthy and untrustworthy articles.
    
    Parameters:
    -----------
    file : str
        Path to the CSV file containing article data
    """
    df = pd.read_csv(file)
    scores = df[["number_references_rep_score", "avg_reputation_score"]].dropna()

    for col, x_label in [("number_references_rep_score", "NUmber domains")  ]:
        no_null = df[[col, "avg_reputation_score"]].dropna()
        x = no_null[col]
        y = no_null["avg_reputation_score"]

        plt.figure(figsize=(10, 15))

        plt.subplot(3, 1, 1)
        plt.scatter(x, y)
        plt.suptitle('Trustworthiness score against ' + x_label)
        plt.title('Scatterplot')
        plt.ylabel('Trustworthiness score')
        plt.xlabel(x_label)

        plt.subplot(3, 1, 2)
        plt.scatter(np.log1p(x), y)
        plt.ylabel('Trustworthiness score')
        plt.title('Logarithmic scatterplot')
        plt.xlabel(f"log({x_label})")


        plt.subplot(3, 1, 3)
        plt.hist2d(np.log1p(x), y, bins=20, cmap='viridis')
        plt.colorbar(label='Counts per bin')
        plt.title('2D Histogram Heatmap for datapoint density')
        plt.ylabel('Trustworthiness score')
        plt.xlabel(f"log({x_label})")

        plt.tight_layout()
        plt.show()



    trustworthy_data = df[df["avg_reputation_score"] >= 0.6]
    untrustworthy_data = df[df["avg_reputation_score"] < 0.6]
    for data in [trustworthy_data, untrustworthy_data]:
        for col, x_label in [("bot_count", "Bot count") , ("anon_count", "Anonymous count"), ("user_count", "User count"), ("number_references_rep_score", "Domain count") ]:
            no_null = data[[col, "avg_reputation_score"]].dropna()

            x = np.log1p(no_null[col])
            y = np.log(no_null["avg_reputation_score"])

            plt.figure(figsize=(10, 15))

            plt.subplot(3, 1, 1)
            plt.scatter(x, y)
            plt.suptitle('Trustworthiness score against ' + x_label)
            plt.title('Scatterplot')
            plt.ylabel('Trustworthiness score')
            plt.xlabel(x_label)

            plt.subplot(3, 1, 2)
            plt.scatter(x, y)
            plt.ylabel('Trustworthiness score')
            plt.title('Logarithmic scatterplot')
            plt.xlabel(f"log({x_label})")


            plt.subplot(3, 1, 3)
            plt.hist2d(x, y, bins=20, cmap='viridis')
            plt.colorbar(label='Counts per bin')
            plt.title('2D Histogram Heatmap for datapoint density')
            plt.ylabel('Trustworthiness score')
            plt.xlabel(f"log({x_label})")

            plt.tight_layout()
            plt.show()
    print(f"[Trust] Mean reputation score: {trustworthy_data['number_references_rep_score'].mean()}")
    print(f"[Non-T] Mean reputation score: {untrustworthy_data['number_references_rep_score'].mean()}")


def analyse_specific_bot_count(file_path):
    """
    Analyze the relationship between the number of reference domains and 
    average reputation score using correlation tests.
    
    Creates scatterplots and 2D histograms with Pearson and Spearman
    correlation analysis.
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file containing article descriptor data
    """
    df = pd.read_csv(file_path)

    df = df[df["num_editors"] >= 0 & (df["number_references_rep_score"] >= 0)].dropna()

    x = np.log1p(df["number_references_rep_score"])
    y = (df["avg_reputation_score"])
    plt.figure(figsize=(15, 8))

    plt.subplot(1, 2, 1)
    plt.scatter(x, y)
    plt.ylabel('Number of found TW domains')
    plt.title('Relation of found domains and article length')
    plt.xlabel(f"log(Article length)")

    plt.subplot(1, 2, 2)
    plt.hist2d(x, y, bins=20, cmap='viridis')
    plt.colorbar(label='Counts per bin')
    plt.title('2D Histogram Heatmap for datapoint density')
    plt.ylabel('Number of found TW domains')
    plt.xlabel(f"log(Article length)")
    plt.tight_layout()
    plt.show()

    rho, p = pearsonr(x, y)
    print(f"[Per] roh{rho}, p{p}")
    rho, p = spearmanr(x, y)
    print(f"[Spe] roh{rho}, p{p}")


def show_article_length_plots(df):
    """
    Visualize article length and revision statistics with various plot types.
    
    Generates boxplots, scatterplots, and 2D histograms showing relationships
    between article length, revision count, and trustworthiness scores.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing article data with columns for article_length,
        total_revisions, and avg_reputation_score
    """
    plot_boxplot(df[df["article_length"] >= 0]["article_length"],  "Distribution of article length")
    plot_boxplot(df[df["total_revisions"] >= 0]["total_revisions"],  "Distribution of revision count")

    df = df[df["article_length"] >= 0]
    x = np.log1p(df["article_length"])
    y = np.log1p(df["total_revisions"])
    plt.figure(figsize=(15, 8))

    plt.subplot(1, 2, 1)
    plt.scatter(x, y)
    plt.ylabel('log(Total revisions)')
    plt.title('Logarithmic scatterplot: article length against total revisions')
    plt.xlabel(f"log(Article length)")

    plt.subplot(1, 2, 2)
    plt.hist2d(x, y, bins=20, cmap='viridis')
    plt.colorbar(label='Counts per bin')
    plt.title('2D Histogram Heatmap for datapoint density')
    plt.ylabel('log(Total revisions)')
    plt.xlabel(f"log(Article length)")
    plt.tight_layout()
    plt.show()

    plot_scatterplot(x, df["avg_reputation_score"], "Article length", "Trustworthiness score", "Article length against trustworthiness score")
    df = df[df["avg_reputation_score"] >= 0]
    x = np.log1p(df["total_revisions"])
    y = df["avg_reputation_score"]
    plt.figure(figsize=(15, 8))

    plt.subplot(1, 2, 1)
    plt.scatter(x, y)
    plt.ylabel('Trustworthiness score')
    plt.title('Logarithmic scatterplot: article length against trustworthiness score')
    plt.xlabel(f"log(Article length)")

    plt.subplot(1, 2, 2)
    plt.hist2d(x, y, bins=20, cmap='viridis')
    plt.colorbar(label='Counts per bin')
    plt.title('2D Histogram Heatmap for datapoint density')
    plt.ylabel('Trustworthiness score')
    plt.xlabel(f"log(Article length)")
    plt.tight_layout()
    plt.show()

    r, p_value = pearsonr(df["article_length"], df["total_revisions"])
    print(f"corr: {r}, p_val {p_value}")


def show_bot_relation_to_revisions():
    """
    Retrieve and visualize the relationship between bot activity and revision counts.
    
    Generates histograms and scatterplots showing bot relation metrics
    against total revisions using data from the database.
    """
    data = Database().get_columns_of_article_descriptor(["avg_reputation_score", "absolute_bot_relation", "total_revisions", "unique_bot_relation"])

    # Plots for unique bot count against revision count. unique bot count divided by unique editor count in total (human + bots)

    df = pd.DataFrame(data, columns=["avg_reputation_score", "absolute_bot_relation", "total_revisions", "unique_bot_relation"])

    plot_hist(df["unique_bot_relation"], "Unique Bot relation to human editors", "Count", "")


def show_trustworthiness_distribution(df):
    """
    Create visualizations of the trustworthiness score distribution.
    
    Generates histograms and normal distribution plots for trustworthiness
    scores in the dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing trustworthiness data with avg_reputation_score column
    """
    plot_hist(df["avg_reputation_score"].dropna(), "Distribution of trustworthiness score", "Count", "")
    plot_normal_dist(df["avg_reputation_score"].dropna(), "Distribution of trustworthiness score")


def show_revision_distribution_by_trustworthiness(df):
    """
    Analyze revision count distribution across trustworthiness categories.
    
    Creates separate visualizations for trustworthy vs untrustworthy articles,
    showing revision patterns and correlations.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with trustworthiness classification and revision data
    """
    trustworthy_data = df[df["avg_reputation_score"] >= 0.6]["total_revisions"].dropna()
    untrustworthy_data = df[df["avg_reputation_score"] < 0.6]["total_revisions"].dropna()

    plot_hist(trustworthy_data, "Distribution of revisions - Trustworthy articles", "Count", "")
    plot_hist(untrustworthy_data, "Distribution of revisions - Untrustworthy articles", "Count", "")


def show_editor_distribution(df):
    """
    Visualize the distribution of editor counts across articles.
    
    Creates histograms showing the frequency distribution of editor participation
    in articles.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing editor count data
    """
    editor_counts = df["num_editors"].dropna()
    plot_hist(editor_counts, "Distribution of editor count", "Count", "")


def show_bot_and_anon_distribution(df):
    """
    Analyze distribution of bot and anonymous editor participation.
    
    Creates visualizations for bot count and anonymous count distributions
    across articles.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with bot and anonymous editor data
    """
    plot_hist(df["bot_count"].dropna(), "Distribution of bot count", "Count", "")
    plot_hist(df["anon_count"].dropna(), "Distribution of anonymous count", "Count", "")


def show_reference_domain_distribution(df):
    """
    Visualize the distribution of reference domains in articles.
    
    Creates histograms showing how the number of referenced domains is
    distributed across articles.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing reference domain count data
    """
    plot_hist(df["number_references_rep_score"].dropna(), "Distribution of reference domain count", "Count", "")


def show_trustworthiness_vs_article_features(df):
    """
    Analyze relationship between trustworthiness and various article features.
    
    Creates scatterplots and correlation visualizations between trustworthiness
    scores and features like article length, revisions, bot activity, etc.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with trustworthiness and article feature data
    """
    features = ["article_length", "total_revisions", "num_editors", "bot_count"]
    
    for feature in features:
        valid_data = df[[feature, "avg_reputation_score"]].dropna()
        if len(valid_data) > 0:
            plot_scatterplot(np.log1p(valid_data[feature]), valid_data["avg_reputation_score"],
                           feature, "Trustworthiness score",
                           f"Trustworthiness score vs {feature}")


def show_bot_type_distribution(df):
    """
    Visualize counts of different bot types across articles.
    
    Creates histograms for various bot types including ClueBot NG, AnonieBot,
    CitationBot, and others.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing columns for different bot types
    """
    bot_types = ["cluebotng_count", "anomiebot_count", "sinebot_count", 
                 "sdzerobot_count", "citationbot_count"]
    
    for bot_type in bot_types:
        if bot_type in df.columns:
            plot_hist(df[bot_type].dropna(), f"Distribution of {bot_type}", "Count", "")


def show_editor_type_breakdown(df):
    """
    Analyze the breakdown of editor types (human, bot, anonymous).
    
    Creates visualizations showing the proportion and distribution of different
    editor types across articles.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with editor type data
    """
    relations = ["absolute_bot_relation", "absolute_anon_relation", "unique_bot_relation"]
    
    for relation in relations:
        if relation in df.columns:
            plot_hist(df[relation].dropna(), f"Distribution of {relation}", "Count", "")


def correlation_analysis(df, columns):
    """
    Compute and display correlation matrix for specified columns.
    
    Calculates both Pearson and Spearman correlations and displays results
    as a heatmap visualization.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing the data
    columns : list
        List of column names to analyze
    """
    valid_data = df[columns].dropna()
    
    pearson_corr = valid_data.corr(method='pearson')
    spearman_corr = valid_data.corr(method='spearman')
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    sns.heatmap(pearson_corr, annot=True, fmt='.2f', cmap='coolwarm', 
                ax=axes[0], cbar_kws={'label': 'Correlation'})
    axes[0].set_title('Pearson Correlation')
    
    sns.heatmap(spearman_corr, annot=True, fmt='.2f', cmap='coolwarm',
                ax=axes[1], cbar_kws={'label': 'Correlation'})
    axes[1].set_title('Spearman Correlation')
    
    plt.tight_layout()
    plt.show()


def statistical_test_trustworthy_vs_untrustworthy(df, column_to_test):
    """
    Perform Mann-Whitney U test between trustworthy and untrustworthy articles.
    
    Compares distributions of a specified column between trustworthy and
    untrustworthy articles using non-parametric statistics.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with trustworthiness classification
    column_to_test : str
        Name of the column to test
    """
    trustworthy = df[df["avg_reputation_score"] >= 0.6][column_to_test].dropna()
    untrustworthy = df[df["avg_reputation_score"] < 0.6][column_to_test].dropna()
    
    stat, p_value = stats.mannwhitneyu(trustworthy, untrustworthy, alternative="two-sided")
    
    print(f"\nMann-Whitney U test for {column_to_test}:")
    print(f"  U-statistic: {stat:,.0f}")
    print(f"  p-value: {p_value:.2e}")
    print(f"  Significant at α=0.05: {'Yes' if p_value < 0.05 else 'No'}")
    
    n1, n2 = len(trustworthy), len(untrustworthy)
    r = 1 - (2 * stat) / (n1 * n2)
    print(f"  Effect size (rank-biserial r): {r:.3f}")


def create_trustworthiness_categories(df, threshold=0.6):
    """
    Categorize articles into trustworthiness classes.
    
    Assigns articles to 'Trustworthy', 'Untrustworthy', or 'Unscored' categories
    based on their reputation scores.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with avg_reputation_score column
    threshold : float, optional
        Score threshold for trustworthy classification (default: 0.6)
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with added 'class' column
    """
    def categorize(score):
        if pd.isna(score):
            return UNSCORED
        elif score >= threshold:
            return TRUST
        else:
            return UNTRUST
    
    df['class'] = df['avg_reputation_score'].apply(categorize)
    return df


def plot_trustworthiness_by_class(df, output_dir="./output"):
    """
    Generate comprehensive analysis of bot activity by trustworthiness class.
    
    Creates summary statistics, boxplots, and statistical tests comparing
    bot revisions and diversity across trustworthiness categories.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing article data with trustworthiness classification
    output_dir : str, optional
        Directory path to save output plots (default: "./output")
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with aggregated statistics by article and class
    """
    article_bot_stats = df.groupby(['title', 'class']).agg({
        "cluebotng_count": "sum",
        "cluebot3_count": "sum",
        "anomiebot_count": "sum",
        "sinebot_count": "sum",
        "sdzerobot_count": "sum",
        "citationbot_count": "sum",
        "xlinkbot_count": "sum",
    }).reset_index()

    article_bot_stats["total_bot_revisions"] = (
        article_bot_stats["cluebotng_count"] +
        article_bot_stats["cluebot3_count"] +
        article_bot_stats["anomiebot_count"] +
        article_bot_stats["sinebot_count"] +
        article_bot_stats["sdzerobot_count"] +
        article_bot_stats["citationbot_count"] +
        article_bot_stats["xlinkbot_count"]
    )

    article_bot_stats = article_bot_stats.set_index('title').join(
        df.set_index('title')[['unique_bots']],
        how='left'
    )

    article_bot_stats = article_bot_stats.rename(columns={
        "count": "total_bot_revisions",
        "bot_name": "unique_bots"
    })

    # Print summary statistics
    print("\nSummary Statistics by Class:")
    print("-" * 60)

    summary = article_bot_stats.groupby("class").agg({
        "total_bot_revisions": ["mean", "median", "std", "count"],
        "unique_bots": ["mean", "median", "std"]
    }).round(2)

    print(summary.to_string())

    # Create violin plots
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Define class order and palette (case-insensitive)
    class_order_lower = ["trustworthy", "untrustworthy", "unscored"]
    colors_lower = {"trustworthy": "#1a9850", "untrustworthy": "#fee08b", "unscored": "#4575b4"}
    # Map actual class names to colors
    actual_classes = article_bot_stats["class"].unique()
    palette = {}
    existing_classes = []

    for target in class_order_lower:
        for cls in actual_classes:
            if cls.lower() == target:
                palette[cls] = colors_lower[target]
                existing_classes.append(cls)
                break


    # Additional: Box plots for clearer median/IQR comparison
    # Plot 1: Bot Revisions
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.boxplot(
        data=article_bot_stats.reset_index(),
        x="class",
        y="total_bot_revisions",
        order=existing_classes,
        palette=palette,
        ax=ax,
        showfliers=False
    )
    ax.set_xlabel(None)
    ax.set_ylabel("Total Bot Revisions per Article", fontsize=16)
    #ax.set_title("Bot Revisions per Article (Box Plot, outliers hidden)")
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=14)
    plt.tight_layout()
    output_path = os.path.join(output_dir, "analysis7_bot_revisions_boxplot.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Bot revisions box plot saved to: {output_path}")
    plt.show()

    # Plot 2: Bot Diversity
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.boxplot(
        data=article_bot_stats.reset_index(),
        x="class",
        y="unique_bots",
        order=existing_classes,
        palette=palette,
        ax=ax,
        showfliers=False
    )
    ax.set_xlabel(None)
    ax.set_ylabel("Unique Bots per Article", fontsize=16)
    #ax.set_title("Bot Diversity per Article (Box Plot, outliers hidden)")
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=14)
    plt.tight_layout()
    output_path = os.path.join(output_dir, "analysis7_bot_diversity_boxplot.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Bot diversity box plot saved to: {output_path}")

    plt.show()

    # Statistical comparison (Mann-Whitney U test)
    print("\n" + "-" * 60)
    print("Statistical Tests (Mann-Whitney U):")
    print("-" * 60)

    try:

        classes_present = article_bot_stats["class"].unique()
        classes_lower = {c.lower(): c for c in classes_present}

        if "trustworthy" in classes_lower and "untrustworthy" in classes_lower:
            trust_cls = classes_lower["trustworthy"]
            untrust_cls = classes_lower["untrustworthy"]

            trust_revisions = article_bot_stats[article_bot_stats["class"] == trust_cls]["total_bot_revisions"]
            untrust_revisions = article_bot_stats[article_bot_stats["class"] == untrust_cls]["total_bot_revisions"]

            stat, p_value = stats.mannwhitneyu(trust_revisions, untrust_revisions, alternative="two-sided")
            print(f"\nTrustworthy vs Untrustworthy (total revisions):")
            print(f"  U-statistic: {stat:,.0f}")
            print(f"  p-value: {p_value:.2e}")
            print(f"  Significant at α=0.05: {'Yes' if p_value < 0.05 else 'No'}")

            # Effect size (rank-biserial correlation)
            n1, n2 = len(trust_revisions), len(untrust_revisions)
            r = 1 - (2 * stat) / (n1 * n2)
            print(f"  Effect size (rank-biserial r): {r:.3f}")

    except ImportError:
        print("  scipy not installed - skipping statistical tests")
        print("  Install with: pip install scipy")

    return article_bot_stats


def show_bot_relation_to_anon_relation(df):
    """
    Analyze the relationship between bot and anonymous editor activity.
    
    Creates scatterplots and 2D histograms showing the correlation between
    bot relation and anonymous relation across articles.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing absolute_bot_relation and absolute_anon_relation columns
    """
    df = df[df["absolute_bot_relation"] >= 0 & (df["absolute_anon_relation"] >= 0)]
    x = df["absolute_bot_relation"]
    y = df["absolute_anon_relation"]
    plt.figure(figsize=(15, 8))

    plt.subplot(1, 2, 1)
    plt.scatter(x, y)
    plt.ylabel('Anonymous relation')
    plt.title('Relation of anonymous and bot revisions')
    plt.xlabel(f"Bot relation")

    plt.subplot(1, 2, 2)
    plt.hist2d(x, y, bins=20, cmap='viridis')
    plt.colorbar(label='Counts per bin')
    plt.title('2D Histogram Heatmap for datapoint density')
    plt.ylabel('Anonymous relation')
    plt.xlabel(f"Bot relation")
    plt.tight_layout()
    plt.show()

    rho, p = pearsonr(x, y)
    print(f"[Per] roh{rho}, p{p}")
    rho, p = spearmanr(x, y)
    print(f"[Spe] roh{rho}, p{p}")


def show_scatterplot(x, y, x_label, y_label, title, take_y_log=False, no_log=False):
    """
    Create comprehensive scatterplots with optional logarithmic transformations.
    
    Generates 2-3 subplots showing relationships between variables with
    correlation analysis using Pearson and Spearman methods.
    
    Parameters:
    -----------
    x : array-like
        X-axis data values
    y : array-like
        Y-axis data values
    x_label : str
        Label for x-axis
    y_label : str
        Label for y-axis
    title : str
        Main plot title
    take_y_log : bool, optional
        If True, apply logarithmic transformation to y-axis (default: False)
    no_log : bool, optional
        If True, skip logarithmic x-axis transformation (default: False)
    """
    x_log = np.log1p(x)
    plt.figure(figsize=(15, 6))

    if no_log:
        plt.subplot(1, 2, 1)
    else:
        plt.subplot(1, 3, 1)
    plt.scatter(x, y)
    plt.suptitle(title)
    plt.ylabel(y_label)
    plt.xlabel(x_label)

    if take_y_log:
        y_log = np.log1p(y)
        plt.subplot(1, 3, 2)
        plt.scatter(x_log, y_log)
        plt.ylabel(f"log({y_label})")
        plt.xlabel(f"log({x_label})")

        plt.subplot(1, 3, 3)
        plt.hist2d(x_log, y_log, bins=20, cmap='viridis')
        plt.ylabel(f"log({y_label})")
        plt.xlabel(f"log({x_label})")

    elif no_log:
        plt.subplot(1, 2, 2)
        plt.hist2d(x, y, bins=20, cmap='viridis')
        plt.ylabel(y_label)
        plt.xlabel(x_label)
    else:
        plt.subplot(1, 3, 2)
        plt.scatter(x_log, y)
        plt.ylabel(y_label)
        plt.xlabel(f"log({x_label})")

        plt.subplot(1, 3, 3)
        plt.hist2d(x_log, y, bins=20, cmap='viridis')
        plt.ylabel(y_label)
        plt.xlabel(f"log({x_label})")

    plt.tight_layout()
    plt.show()
    r, p_value = pearsonr(x, y)
    print(f"[Per] corr: {round(r, 5)}, p_val {p_value}")
    r, p_value = spearmanr(x, y)
    print(f"[Spe] corr: {round(r, 5)}, p_val {p_value}")


def perform_t_test(group_A, group_B):
    """
    Perform comprehensive statistical testing between two groups.
    
    Conducts Levene's test for variance equality, Student's t-test or Welch's t-test,
    Mann-Whitney U test, and calculates Cohen's d effect size.
    
    Parameters:
    -----------
    group_A : array-like
        First group data values
    group_B : array-like
        Second group data values
    """
    print("===== Group A vs Group B Statistical Comparison =====\n")
    print(f"Group A: {len(group_A)}")
    print(f"Group B: {len(group_B)}")
    # Step 1: Check if variances are equal using Levene's Test
    print("Step 1: Testing equality of variances using Levene's Test...")
    stat, p_levene = stats.levene(group_A, group_B)
    print(f"Levene's Test statistic: {stat:.4f}")
    print(f"Levene's Test p-value: {p_levene:.4f}")

    if p_levene < 0.05:
        print("❌ Result: Variances are significantly different (p < 0.05)")
        print("   ➤ Proceeding with Welch's t-test (no assumption of equal variance)\n")
        equal_var = False
    else:
        print("✅ Result: No significant difference in variances (p ≥ 0.05)")
        print("   ➤ Proceeding with Student's t-test (assumes equal variance)\n")
        equal_var = True

    # Step 2: Perform appropriate t-test (Student or Welch)
    print("Step 2: Performing t-test on group means...")
    t_stat, p_ttest = stats.ttest_ind(group_A, group_B, equal_var=equal_var)
    print(f"T-test statistic: {t_stat:.4f}")
    print(f"T-test p-value:   {p_ttest:.4f}")

    if p_ttest < 0.05:
        print("✅ Result: Statistically significant difference between group means (p < 0.05)\n")
    else:
        print("❌ Result: No statistically significant difference in means (p ≥ 0.05)\n")

    # Step 3: Perform non-parametric Mann–Whitney U test (useful if data isn't normally distributed)
    print("Step 3: Performing Mann–Whitney U test (non-parametric test for median difference)...")
    u_stat, p_mwu = stats.mannwhitneyu(group_A, group_B, alternative='two-sided')
    print(f"Mann–Whitney U statistic: {u_stat}")
    print(f"Mann–Whitney U p-value:   {p_mwu:.4f}")

    if p_mwu < 0.05:
        print("✅ Result: Groups differ significantly in distribution (p < 0.05)\n")
    else:
        print("❌ Result: No significant difference in distribution between groups (p ≥ 0.05)\n")

    # Step 4: Calculate Cohen's d (standardized effect size)
    print("Step 4: Calculating effect size using Cohen's d...")

    def cohens_d(a, b):
        mean_diff = np.mean(a) - np.mean(b)
        pooled_std = np.sqrt(((np.std(a, ddof=1) ** 2) + (np.std(b, ddof=1) ** 2)) / 2)
        return mean_diff / pooled_std

    d = cohens_d(group_A, group_B)
    print(f"Cohen's d: {d:.4f}")

    # Interpret Cohen's d
    if abs(d) < 0.2:
        size = "very small"
    elif abs(d) < 0.5:
        size = "small"
    elif abs(d) < 0.8:
        size = "medium"
    else:
        size = "large"

    print(f"Effect size interpretation: {size.capitalize()} effect\n")

    print("===== End of Analysis =====")


def analyse_network_with_tw_scored_graph(path_to_graph):
    """
    Analyze a network graph with trustworthiness scores via assortativity testing.
    
    Loads node scores from edges, calculates numeric assortativity coefficient,
    and performs permutation testing to assess significance.
    
    Parameters:
    -----------
    path_to_graph : str
        Path to CSV file containing network edges with source, target, and score columns
    """
    # Load edges with scores
    df = pd.read_csv(path_to_graph)

    # Create the graph from source and target
    G = nx.from_pandas_edgelist(df, source='source', target='target')
    node_scores = defaultdict(list)
    # Extract node scores from the two columns and merge them

    # Collect all source scores
    for node, score in zip(df['source'], df['source_score']):
        if pd.notna(score):
            node_scores[node].append(score)
        else:
            t = 2

    # Collect all target scores
    for node, score in zip(df['target'], df['target_score']):
        if pd.notna(score):
            node_scores[node].append(score)
        else:
            t = 2

    # Average scores per node (in case node appears multiple times with different scores)
    avg_node_scores = {node: sum(scores) / len(scores) for node, scores in node_scores.items()}

    # Assign scores as node attributes (nodes without score will have no attribute)
    nx.set_node_attributes(G, avg_node_scores, 'score')

    # Create a DataFrame of all nodes and their scores (None if missing)
    nodes_df = pd.DataFrame({
        'node_id': list(G.nodes),
        'score': [G.nodes[n].get('score', None) for n in G.nodes]
    })

    # -- Example of 1) descriptive stats on scores
    print(nodes_df['score'].describe())
    print(f"Missing scores: {nodes_df['score'].isna().sum()} out of {len(nodes_df)} nodes")

    nodes_df['score'].dropna().hist(bins=10)
    plt.title("Score Distribution")
    plt.xlabel("Score")
    plt.ylabel("Count")
    plt.show()

    observed = nx.numeric_assortativity_coefficient(G, 'score')
    print(f"Observed assortativity: {observed:.4f}")

    # Run permutation test
    num_permutations = 1000
    shuffled_values = []

    # Get list of nodes and scores
    nodes = list(G.nodes)
    original_scores = [G.nodes[n].get('score') for n in nodes]

    # Filter nodes that have score (to avoid None)
    valid_node_score_pairs = [(n, s) for n, s in zip(nodes, original_scores) if s is not None]
    valid_nodes = [n for n, s in valid_node_score_pairs]
    valid_scores = [s for n, s in valid_node_score_pairs]

    for _ in range(num_permutations):
        shuffled_scores = random.sample(valid_scores, len(valid_scores))
        # Assign shuffled scores
        for node, score in zip(valid_nodes, shuffled_scores):
            G.nodes[node]['score'] = score

        coeff = nx.numeric_assortativity_coefficient(G, 'score')
        shuffled_values.append(coeff)

    # Restore original scores
    for node, score in zip(valid_nodes, valid_scores):
        G.nodes[node]['score'] = score

    # Compute p-value (two-sided)
    more_extreme = sum(abs(x) >= abs(observed) for x in shuffled_values)
    p_value = more_extreme / num_permutations
    print(f"P-value: {p_value:.4f}")


def calculate_t_tests(output_dir="./data"):
    """
    Calculate and save t-tests comparing trustworthy vs untrustworthy articles
    across different revision count ranges.
    
    Creates CSV files with mean/std statistics and t-test results.
    
    Parameters:
    -----------
    output_dir : str, optional
        Directory path to save results (default: "./data")
    """
    revisions_values = [(0,1231), (1231, 3896), (3896, 15246), (15246, 36268), (36268, 1000000)]
    db = Database()
    columns = ["absolute_bot_relation", "absolute_anon_relation", "number_references_rep_score", "total_revisions"]
    data = []
    indexes = []
    t_tests = []
    for lower_rev, upper in revisions_values:
        high = db.get_articles_by_tw_and_total_revisions(0.6, 1.1, lower_rev, upper)
        lower = db.get_articles_by_tw_and_total_revisions(0.0, 0.6, lower_rev, upper)

        df_high =  pd.DataFrame(high, columns=columns).dropna()
        df_low = pd.DataFrame(lower, columns=columns).dropna()

        means_high = df_high.mean(axis=0)
        std_high = df_high.std(axis=0)

        means_low = df_low.mean(axis=0)
        std_low = df_low.std(axis=0)
        curr_row_val = [[f"{lower_rev}_{upper}_high"],
                        [f"{lower_rev}_{upper}_low"]]

        for idx, col in enumerate(columns):
            alter = "two-sided"
            if idx == 0:
                alter = "less"
            elif idx == 1:
                alter = "greater"

            t = stats.ttest_ind(df_high[col], df_low[col], equal_var=False, alternative=alter)
            curr_row_val[0].extend([round(means_high[col], 4), round(std_high[col], 4)])
            curr_row_val[1].extend([round(means_low[col], 4), round(std_low[col], 4)])
            t_tests.append([f"{lower_rev}_{upper}", col, round(t.statistic, 4), round(t.pvalue, 4)])

        data.extend(curr_row_val)

    data = pd.DataFrame(data, columns=["group", "absolute_bot_relation_mean", "absolute_bot_relation_std", "absolute_anon_relation_mean", "absolute_anon_relation_std", "number_references_rep_score_mean", "number_references_rep_score_std", "total_revisions_mean", "total_revisions_std"])
    data.to_csv(os.path.join(output_dir, "mean_std_results_article_length_specifc.csv"))

    t_tests = pd.DataFrame(t_tests, columns=["group", "column", "statistic", "pvalue"])
    t_tests.to_csv(os.path.join(output_dir, "t_tests_article_length_specifc.csv"))


def calculate_normal_dists_of_trustworthy_groups():
    """
    Calculate and visualize normal distributions of various bot types for
    trustworthy vs untrustworthy articles.
    
    Also analyzes distributions for general article metrics like references,
    revisions, and article length.
    """
    db = Database()
    bots = ["Citation bot",
            "InternetArchiveBot",
            "Monkbot",
            "GreenC bot",
            "AnomieBOT",
            "Addbot",
            "Yobot",
            "ClueBot NG",
            "OAbot",
            "SmackBot",
            "JJMC89 bot III",
            "KolbertBot",
            "Bender the Bot",
            "ShortDescBot",
            "WikiCleanerBot",
            "EmausBot",
            "FrescoBot",
            "BG19bot",
            "BattyBot",
            "KasparBot",
            "RussBot",
            "RjwilmsiBot",
            "CommonsDelinker",
            "Luckas-bot",
            "Tom.Bot",
            "ZéroBot",
            "Lightbot",
            "PrimeBOT",
            "Helpful Pixie Bot",
            "Eubot",
            "SporkBot",
            "Xqbot",
            "Magic links bot"
            "Alaibot",
            "JCW-CleanerBot",
            "ClueBot",
            "Thijs!bot",
            "Cyberbot II",
            "TuHan-Bot",
            "Dexbot"]
    idx = 0
    plotting_data = []

    for bot in bots:
        if idx == 20:
            break

        print(bot)
        trustworthy = db.get_trustworthy_articles_by_bot(bot)
        untrustworthy = db.get_untrustworthy_articles_by_bot(bot)

        item_t = random.choice(trustworthy)
        trustworthy.remove(item_t)
        item_u = random.choice(untrustworthy)
        untrustworthy.remove(item_u)

        trustworthy_bots = list(map(lambda x: x[0], trustworthy))
        untrustworthy_bots = list(map(lambda x: x[0], untrustworthy))
        mu_t, std_t = norm.fit(trustworthy_bots)
        mu_u, std_u = norm.fit(untrustworthy_bots)
        is_sig = is_mean_significant(mu_t, std_t, mu_u, std_u, len(trustworthy_bots), len(untrustworthy_bots))

        if not is_sig:
            continue
        plotting_data.append([bot + " count", mu_t, std_t, mu_u, std_u, trustworthy_bots, untrustworthy_bots])
        calc_group(item_t[0], item_u[0], mu_t, std_t, mu_u, std_u)
        idx+=1
        print()

    plots_per_image = 6
    end_idx = plots_per_image
    start_idx = 0
    for i in range(3):
        plot_normal_dist(plotting_data[start_idx:end_idx])
        end_idx += plots_per_image
        start_idx += plots_per_image

    columns = ["total_references", "num_distinct_reference_domains", "bot_count", "anon_count", "user_count", "total_revisions", "article_length"]
    t, u = db.get_trustworthiness_groups()
    plotting_data = []
    for i, col in enumerate(columns):
        t_col = [item[i] for item in t]
        if None in t_col:
            while None in t_col:
                t_col.remove(None)

        u_col = [item[i] for item in u]
        if None in u_col:
            while None in u_col:
                u_col.remove(None)

        mu_t, std_t = norm.fit(t_col)
        mu_u, std_u = norm.fit(u_col)
        plotting_data.append([col, mu_t, std_t, mu_u, std_u, t_col, u_col])

    plot_normal_dist(plotting_data)


def is_mean_significant(mean_a, mean_b, std_a, std_b, n_a, n_b):
    """
    Perform Welch's t-test to determine if difference between means is significant.
    
    Parameters:
    -----------
    mean_a : float
        Mean of first group
    mean_b : float
        Mean of second group
    std_a : float
        Standard deviation of first group
    std_b : float
        Standard deviation of second group
    n_a : int
        Sample size of first group
    n_b : int
        Sample size of second group
        
    Returns:
    --------
    bool
        True if difference is significant at α=0.05, False otherwise
    """
    # Calculate t-statistic and degrees of freedom (Welch's t-test)
    t_stat = (mean_a - mean_b) / np.sqrt((std_a ** 2 / n_a) + (std_b ** 2 / n_b))

    # Degrees of freedom (Welch–Satterthwaite equation)
    df_num = (std_a ** 2 / n_a + std_b ** 2 / n_b) ** 2
    df_den = ((std_a ** 2 / n_a) ** 2 / (n_a - 1)) + ((std_b ** 2 / n_b) ** 2 / (n_b - 1))
    df = df_num / df_den

    # Two-tailed p-value
    p_value = 2 * stats.t.sf(np.abs(t_stat), df)
    print(f"{n_a} - {n_b}")
    print(f"t-statistic: {t_stat:.4f}")
    print(f"Degrees of freedom: {df:.2f}")
    print(f"p-value: {p_value:.4f}")
    return p_value < 0.05


def calc_group(item_t, item_u, mu_t, std_t, mu_u, std_u):
    """
    Classify test items into groups based on normal distribution probabilities.
    
    Compares item probabilities under two group distributions and assigns
    items to the group with higher probability.
    
    Parameters:
    -----------
    item_t : float
        Item from trustworthy group to classify
    item_u : float
        Item from untrustworthy group to classify
    mu_t : float
        Mean of trustworthy distribution
    std_t : float
        Standard deviation of trustworthy distribution
    mu_u : float
        Mean of untrustworthy distribution
    std_u : float
        Standard deviation of untrustworthy distribution
    """
    print(f"t-{item_t}")
    print(f"u-{item_u}")
    p_tt = norm.pdf(item_t, mu_t, std_t)
    p_tu = norm.pdf(item_t, mu_u, std_u)
    assigned_group = 'A' if p_tt > p_tu else 'B'
    print("Test trustworthy group")
    print(f"Probability under Group A: {p_tt:.5f}")
    print(f"Probability under Group B: {p_tu:.5f}")
    print(f"Assigned to Group: {assigned_group}")

    p_ut = norm.pdf(item_u, mu_t, std_t)
    p_uu = norm.pdf(item_u, mu_u, std_u)
    assigned_group = 'A' if p_ut > p_uu else 'B'
    print()
    print("Test untrustworthy group")
    print(f"Probability under Group A: {p_ut:.5f}")
    print(f"Probability under Group B: {p_uu:.5f}")
    print(f"Assigned to Group: {assigned_group}")


def check_trustworthiness_cluster():
    """
    Analyze trustworthiness scores for articles in identified clusters.
    
    Performs Mann-Whitney U test comparing reference domain counts between
    cluster and non-cluster articles, and calculates Cohen's d effect size.
    """
    db = Database()
    cluster, other = db.get_trustworthiness_cluster()
    num_refs_cluster, num_refs_other = [item[2] for item in cluster], [item[2] for item in other]
    stat, p_value = stats.mannwhitneyu(num_refs_cluster, num_refs_other)
    print(p_value)
    df = pd.DataFrame(cluster + other, columns=["id", "title", "avg_reputation_score", "number_references_rep_score", "anon_count", "bot_count", "user_count"])
    df["is_cluster"] =  (df['avg_reputation_score'] >= 0.35) & (df['avg_reputation_score'] <= 0.45)
    sns.kdeplot(data=df[df['is_cluster'] == False], x='number_references_rep_score', label='Not Cluster', common_norm=False)
    sns.kdeplot(data=df[df['is_cluster'] == True], x='number_references_rep_score', label='Cluster', common_norm=False, color='red')
    plt.legend()
    plt.title("Density Plot of Prop2 for Cluster vs. Non-Cluster")
    plt.show()

    sns.histplot(data=df, x='number_references_rep_score', hue='is_cluster', stat='density', common_norm=False, bins=50)
    plt.yscale('log')
    plt.xlabel("Domain count")
    plt.title("Histogram of domain count used for average trustworthiness score \n(Log scale)")
    plt.show()

    def cohen_d(x, y):
        nx = len(x)
        ny = len(y)
        pooled_std = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
        return (np.mean(x) - np.mean(y)) / pooled_std

    d = cohen_d(num_refs_cluster, num_refs_other)
    print(f"Cohen's d: {d:.2f}")


def analysis_of_domain_occurrences(file_to_imputed_domains):
    """
    Analyze domain occurrences in cluster vs non-cluster articles.
    
    Retrieves domain occurrence statistics from the database and generates
    preliminary analysis for cluster article identification.
    """
    db = Database()
    domain_occ = db.get_domain_occurrences()
    df = pd.DataFrame(domain_occ, columns=["domain", "cluster_article_count", "non_cluster_article_count", "score"])
    df["is_cluster"] = df['cluster_article_count'] > 0

    # Histogram of distribution of the scores itself
    #sns.histplot(df, x="score", stat="density")
    #sns.kdeplot(df, x="score", color='#FF7F0E', linewidth=2)
    #plt.xlabel("Trustworthy score")
    #plt.title("Histogram of trustworthy score based on domain occurrences")
    #plt.show()

    # bar plot of top 10 cluster articles in comparison to the non cluster articles in log scale
    #plot_cluster_barplot(df)

    # scatter plot to show which data I used for cluster and non-cluster
    #all_data = db.get_articles_with_average_reference_reputation_score()
    #all_data = pd.DataFrame(all_data, columns=["title", "avg_reputation_score", "anon_count", "bot_count", "user_count", "number_references_rep_score", "total_editor_count"])
    #all_data["is_cluster"] =  (all_data['avg_reputation_score'] >= 0.35) & (all_data['avg_reputation_score'] <= 0.45)
    #all_data["total_editor_count"] = np.log1p(all_data["total_editor_count"])
    #sns.scatterplot(all_data, x="total_editor_count", y="avg_reputation_score", hue="is_cluster", style="is_cluster")
    #plt.xlabel("Total count of editors in log scale")
    #plt.ylabel("Average trustworthiness score")
    #plt.title("Scatterplot of total editor count against trustworthiness score")
    #plt.tight_layout()
    #plt.show()

    df_list = pd.read_csv(file_to_imputed_domains, header=0)
    sns.histplot(df_list, x="PC1", stat="density")
    sns.kdeplot(df_list, x="PC1", color='#FF7F0E', linewidth=2)
    plt.xlabel("PC1 score")
    plt.title("Histogram of all domains in Jana's list")
    plt.show()


def plot_cluster_barplot(df):
    """
    Create bar plot comparing cluster vs non-cluster articles for top domains.
    
    Generates a grouped bar chart showing top 10 domains with their cluster
    and non-cluster article counts in logarithmic scale.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing domain, cluster_article_count, and non_cluster_article_count columns
    """
    # Step 1: Get top 10 domains by cluster_count
    top_domains = df.groupby('domain')['cluster_article_count'].sum().nlargest(10).index
    df_top = df[df['domain'].isin(top_domains)]

    # Optional: Sort df_top by cluster_count to control x-axis order
    domain_order = df_top.groupby('domain')['cluster_article_count'].sum().sort_values(ascending=False).index

    # Step 2: Reshape data to long format
    df_melted = df_top.melt(
        id_vars=['domain'],
        value_vars=['cluster_article_count', 'non_cluster_article_count'],
        var_name='cluster_status',
        value_name='count'
    )

    # Optional: Clean up cluster_status labels
    df_melted['cluster_status'] = df_melted['cluster_status'].map({
        'cluster_article_count': 'Cluster',
        'non_cluster_article_count': 'Non-Cluster'
    })

    # Step 3: Take log(count + 1) to avoid log(0)
    df_melted['log_count'] = np.log1p(df_melted['count'])  # log(count + 1)

    # Step 3: Plot with seaborn
    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=df_melted,
        x='domain',
        y='log_count',
        hue='cluster_status',
        order=domain_order  # Ensure x-axis matches top cluster domains
    )
    plt.xlabel("Top domains")
    plt.ylabel("Log(count)")
    plt.title("Top 10 Domains of cluster counts in log scale")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def check_cluster_articles_in_communities(communities_dir):
    """
    Analyze presence of cluster articles in identified network communities.
    
    Scans community files and counts how many contain articles from the
    trustworthiness cluster.
    
    Parameters:
    -----------
    communities_dir : str
        Path to directory containing community CSV files
    """
    db = Database()
    cluster, non = db.get_trustworthiness_cluster()

    count = dict()
    cluster_ids = set([item[0] for item in cluster])

    all_files = os.listdir(communities_dir)
    for file in all_files:
        if not file.endswith(".csv"):
            continue

        com = int(file.split("_")[1].split(".")[0])
        df = pd.read_csv(os.path.join(communities_dir, file))
        contains =  df['source'].isin(cluster_ids).any() or df['target'].isin(cluster_ids).any()
        if contains:
            if com not in count:
                count[com] = 0

            count[com] += 1

    t = 2


def calculate_metrics_of_groups(file_to_article_descriptor):
    """
    Calculate and visualize metrics comparing trustworthy, untrustworthy, and unscored articles.
    
    Analyzes distributions of total revisions, references, and article length
    across trustworthiness groups using normal distribution fitting.
    """
    df = pd.read_csv(file_to_article_descriptor, header=0)

    none = df[df["avg_reputation_score"].isna()]
    high = df[df["avg_reputation_score"] >= 0.6]
    low  = df[df["avg_reputation_score"] <  0.6]

    item_list = []
    columns = ["total_revisions", "total_references", "article_length"]
    for col in columns:

        low = low.dropna(subset=[col])
        high = high.dropna(subset=[col])
        none = none.dropna(subset=[col])
        mu_l, std_l = norm.fit(low[col])
        mu_h, std_h = norm.fit(high[col])
        mu_n, std_n = norm.fit(none[col])
        #[bot + " count", mu_t, std_t, mu_u, std_u,
        item_list.append([col, mu_h, std_h, mu_l, std_l, mu_n, std_n])
    plot_normal_dist(item_list, none_group=True)


def analysis_normalized_categories(df, output_dir="./output"):
    """
    Create a grouped bar chart showing bot category distribution normalized within each class.
    
    Fixes the issue where raw counts are dominated by the majority class by
    calculating percentages within each trustworthiness category.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing 'class', 'category', and 'count' columns
    output_dir : str, optional
        Directory path to save the figure (default: "./output")
        
    Returns:
    --------
    pd.DataFrame
        Pivot table with normalized category percentages by class
    """

    print("\n" + "="*60)
    print("ANALYSIS 1: Normalized Bot Category Comparison")
    print("="*60)

    # Aggregate: sum of bot revisions by class and category
    category_by_class = df.groupby(["class", "category"])["count"].sum().reset_index()

    # Calculate total revisions per class
    class_totals = category_by_class.groupby("class")["count"].sum()

    # Calculate percentage within each class
    category_by_class["percentage"] = category_by_class.apply(
        lambda row: (row["count"] / class_totals[row["class"]]) * 100,
        axis=1
    )

    # Pivot for easier plotting
    pivot_df = category_by_class.pivot(
        index="category",
        columns="class",
        values="percentage"
    ).fillna(0)

    # Sort categories by total percentage across all classes
    pivot_df["total"] = pivot_df.sum(axis=1)
    pivot_df = pivot_df.sort_values("total", ascending=False).drop("total", axis=1)

    # Print summary table
    print("\nCategory Distribution (% within each class):")
    print("-" * 60)
    print(pivot_df.round(2).to_string())

    # Create grouped bar chart
    fig, ax = plt.subplots(figsize=(14, 8))

    x = np.arange(len(pivot_df.index))
    width = 0.25

    # Define class order and colors (case-insensitive matching)
    class_order_lower = ["trustworthy", "untrustworthy", "unscored"]
    colors_lower = {"trustworthy": "#1a9850", "untrustworthy": "#fee08b", "unscored": "#4575b4"}
    # Map actual column names to colors (handle any capitalization)
    actual_columns = list(pivot_df.columns)
    column_to_color = {}
    ordered_columns = []

    for target in class_order_lower:
        for col in actual_columns:
            if col.lower() == target:
                column_to_color[col] = colors_lower[target]
                ordered_columns.append(col)
                break

    # Plot bars for each class
    for i, cls in enumerate(ordered_columns):
        ax.bar(
            x + i * width,
            pivot_df[cls],
            width,
            label=cls,
            color=column_to_color[cls],
            edgecolor="white",
            linewidth=0.5
        )

    ax.set_xlabel("Bot Category", fontsize=16)
    ax.set_ylabel("Percentage of Bot Revisions (%)", fontsize=16)
    #ax.set_title("Bot Category Distribution by Article Class\n(Normalized within each class)", fontsize=14)
    ax.set_xticks(x + width)
    ax.set_xticklabels(pivot_df.index, rotation=45, ha="right", fontsize=16)
    ax.legend(fontsize=16)
    ax.grid(axis="y", alpha=0.3)

    plt.yticks(fontsize=16)
    plt.tight_layout()

    # Save plot
    output_path = os.path.join(output_dir,"analysis1_normalized_categories.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to: {output_path}")

    plt.show()

    # Return data for further analysis
    return pivot_df


def analysis_bot_intensity(df, output_dir="./output"):
    """
    Compare bot revision intensity per article across classes.
    
    Analyzes metrics including total bot revisions per article and number of
    unique bots, with distribution comparison via box plots and statistical tests.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing bot activity data with 'title', bot count columns, and 'class'
    output_dir : str, optional
        Directory path to save output plots (default: "./output")
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with aggregated statistics by article and class
    """

    print("\n" + "="*60)
    print("ANALYSIS 7: Per-Article Bot Intensity")
    print("="*60)

    # Aggregate bot activity per article
    article_bot_stats = df.groupby("title").agg({
        "count": "sum",           # Total bot revisions
        "bot_name": "nunique",    # Number of unique bots
        "class": "first"          # Article class
    }).rename(columns={
        "count": "total_bot_revisions",
        "bot_name": "unique_bots"
    })



    """
    Plot correlation heatmap between all variables for each trustworthiness group.
    
    Generates three separate heatmaps (Trustworthy, Untrustworthy, Unscored)
    showing Spearman correlations between specified variables.

    Parameters:
    -----------
    save_path : str, optional
        Path to save the figure
    df : pd.DataFrame
        DataFrame containing the data
    group_col : str
        Name of column containing trustworthiness classification
    bot_col : str
        Name of bot proportion column
    user_col : str
        Name of user proportion column
    anon_col : str
        Name of anonymous proportion column
    article_len_col : str
        Name of article length column

    Returns:
    --------
    plt.Figure
        The matplotlib figure object
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    vars_to_corr = [article_len_col, bot_col, anon_col, user_col]
    var_labels = ['Article Length', 'Bot', 'Anonymous', 'User']

    for ax, group in zip(axes, ['Trustworthy', 'Untrustworthy', 'Unscored']):
        data = df[df[group_col] == group][vars_to_corr]

        # Calculate Spearman correlations
        corr_matrix = data.corr(method='spearman')

        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
                    cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                    xticklabels=var_labels, yticklabels=var_labels,
                    ax=ax, square=True)

        ax.set_title(f'{group}')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)

    return fig


def plot_binned_trends(save_path, df, group_col, bot_col, user_col, anon_col, article_len_col):
    """
    Plot binned/aggregated trend lines showing mean values by length decile.
    
    This is the RECOMMENDED visualization for thesis - cleaner than scatter plots.
    Creates three subplots for bot, anonymous, and user proportions across
    article length deciles.

    Parameters:
    -----------
    save_path : str, optional
        Path to save the figure
    df : pd.DataFrame
        DataFrame containing the data with 'length_decile' column
    group_col : str
        Name of column containing trustworthiness classification
    bot_col : str
        Name of bot proportion column
    user_col : str
        Name of user proportion column
    anon_col : str
        Name of anonymous proportion column
    article_len_col : str
        Name of article length column

    Returns:
    --------
    plt.Figure
        The matplotlib figure object
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    relations = [
        (bot_col, 'Bot Proportion', 'Bot Relation'),
        (anon_col, 'Anonymous Proportion', 'Anonymous Relation'),
        (user_col, 'User Proportion', 'User Relation')
    ]

    for ax, (col, ylabel, title) in zip(axes, relations):
        for group in ['Trustworthy', 'Untrustworthy', 'Unscored']:

            group_data = df[df[group_col] == group]

            # Calculate mean and std by decile
            agg = group_data.groupby('length_decile').agg({
                col: ['mean', 'std', 'count'],
                article_len_col: 'mean'
            }).reset_index()

            agg.columns = ['decile', 'mean', 'std', 'count', 'length_mean']
            agg['se'] = agg['std'] / np.sqrt(agg['count'])

            # Plot with confidence band
            ax.plot(agg['length_mean'], agg['mean'],
                    marker='o', label=group, color=COLORS.get(group, '#333'),
                    linewidth=2, markersize=6)
            ax.fill_between(agg['length_mean'],
                            agg['mean'] - 1.96 * agg['se'],
                            agg['mean'] + 1.96 * agg['se'],
                            alpha=0.2, color=COLORS.get(group, '#333'))

        ax.set_xlabel('Article Length (mean per decile)')
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.set_xscale('log')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)

    return fig
