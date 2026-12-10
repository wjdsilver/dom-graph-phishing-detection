import os
import pickle
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import networkx as nx

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import mannwhitneyu
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path("D:/paper/website")

# Real validation dataset
REAL_PHISH_DIR = BASE_DIR / "pkl" / "validation" / "Phish"
REAL_BENIGN_DIR = BASE_DIR / "pkl" / "validation" / "NotPhish"

# LLM-generated phishing
LLM_BASE_DIR = BASE_DIR / "pkl" / "llm_phish"

LLM_DIRS = {
    "Claude-Haiku": LLM_BASE_DIR / "claude-haiku-4-5",
    "Claude-Sonnet": LLM_BASE_DIR / "claude-sonnet-4-6",
    "Gemini-Flash": LLM_BASE_DIR / "gemini-3-flash-preview",
    "Gemini-Flash-Lite": LLM_BASE_DIR / "gemini-3.1-flash-lite-preview",
    "GPT-Mini": LLM_BASE_DIR / "gpt-5.4-mini",
    "GPT-Nano": LLM_BASE_DIR / "gpt-5.4-nano",
}

RESULT_DIR = BASE_DIR / "results" / "real_vs_llm"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# WL settings
WL_DEPTHS = [1, 2, 3]

# For top feature comparison
TOP_K = 100



# ============================================================
# GRAPH LOADING
# ============================================================

def load_graph(path):
    """
    Load a NetworkX graph from pickle.
    """
    with open(path, "rb") as f:
        graph = pickle.load(f)

    return graph


def iter_graphs(directory):
    """
    Streaming graph loader.
    Prevents loading all graphs into memory simultaneously.
    """
    directory = Path(directory)

    if not directory.exists():
        print(f"[WARNING] Directory does not exist: {directory}")
        return

    files = sorted(directory.rglob("*.pkl"))

    for path in files:
        try:
            graph = load_graph(path)
            yield path, graph
        except Exception as e:
            print(f"[ERROR] Failed to load {path}")
            print(f"        {e}")


# ============================================================
# NODE LABEL
# ============================================================

def get_node_label(graph, node):
    """
    Extract node label.

    Existing project convention:
        graph.nodes[node]["label"]

    If missing, fallback to node identifier.
    """
    data = graph.nodes[node]

    label = data.get("label")

    if label is None:
        return str(node)

    return str(label)


# ============================================================
# DOM STRUCTURAL STATISTICS
# ============================================================

def calculate_dom_statistics(graph):
    """
    Calculate global DOM structural statistics.

    Features:
        node_count
        max_depth
        avg_branching_factor
        leaf_ratio
        html_tag_ratio
        custom_tag_ratio
        unique_tag_count
        form_count
        input_count
    """

    node_count = graph.number_of_nodes()

    if node_count == 0:
        return {
            "node_count": 0,
            "max_depth": 0,
            "avg_branching_factor": 0,
            "leaf_ratio": 0,
            "html_tag_ratio": 0,
            "custom_tag_ratio": 0,
            "unique_tag_count": 0,
            "form_count": 0,
            "input_count": 0,
        }

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    labels = [
        get_node_label(graph, node)
        for node in graph.nodes()
    ]

    label_counter = Counter(labels)

    # --------------------------------------------------------
    # Tag-level extraction
    #
    # If labels contain semantic suffixes, the first token is
    # treated as the base HTML tag.
    #
    # Example:
    #   input_password -> input
    #   form_login     -> form
    #   div            -> div
    # --------------------------------------------------------

    base_tags = []

    for label in labels:
        base_tag = label.split("_")[0].lower()
        base_tags.append(base_tag)

    base_tag_counter = Counter(base_tags)

    # --------------------------------------------------------
    # Basic tag statistics
    # --------------------------------------------------------

    form_count = base_tag_counter.get("form", 0)
    input_count = base_tag_counter.get("input", 0)

    unique_tag_count = len(set(base_tags))

    # --------------------------------------------------------
    # HTML tag ratio
    #
    # Standard HTML tags used for a simple structural measure.
    # --------------------------------------------------------

    standard_html_tags = {
        "html", "head", "body",
        "title", "meta", "link", "style",
        "script", "noscript",
        "div", "span", "p",
        "a", "img",
        "ul", "ol", "li",
        "nav", "header", "main",
        "section", "article", "aside",
        "footer",
        "form", "input", "button",
        "label", "select", "option",
        "textarea",
        "table", "thead", "tbody",
        "tr", "td", "th",
        "h1", "h2", "h3", "h4", "h5", "h6",
        "br", "hr",
    }

    html_tag_count = sum(
        1 for tag in base_tags
        if tag in standard_html_tags
    )

    html_tag_ratio = html_tag_count / node_count

    custom_tag_count = node_count - html_tag_count
    custom_tag_ratio = custom_tag_count / node_count

    # --------------------------------------------------------
    # Leaf ratio
    # --------------------------------------------------------

    leaf_count = 0

    for node in graph.nodes():

        if graph.is_directed():
            child_count = graph.out_degree(node)
        else:
            child_count = graph.degree(node)

        if child_count == 0:
            leaf_count += 1

    leaf_ratio = leaf_count / node_count

    # --------------------------------------------------------
    # Average branching factor
    #
    # For DOM tree, outgoing degree = number of children.
    # Exclude leaves from denominator.
    # --------------------------------------------------------

    branching_values = []

    for node in graph.nodes():

        if graph.is_directed():
            degree = graph.out_degree(node)
        else:
            degree = graph.degree(node)

        if degree > 0:
            branching_values.append(degree)

    if branching_values:
        avg_branching_factor = float(
            np.mean(branching_values)
        )
    else:
        avg_branching_factor = 0.0

    # --------------------------------------------------------
    # Maximum depth
    #
    # We calculate shortest distance from root nodes.
    # --------------------------------------------------------

    max_depth = calculate_max_depth(graph)

    return {
        "node_count": node_count,
        "max_depth": max_depth,
        "avg_branching_factor": avg_branching_factor,
        "leaf_ratio": leaf_ratio,
        "html_tag_ratio": html_tag_ratio,
        "custom_tag_ratio": custom_tag_ratio,
        "unique_tag_count": unique_tag_count,
        "form_count": form_count,
        "input_count": input_count,
    }


def calculate_max_depth(graph):
    """
    Calculate maximum DOM depth.

    For directed graphs:
        root = node with in_degree == 0

    For undirected graphs:
        use degree-based fallback.
    """

    if graph.number_of_nodes() == 0:
        return 0

    if graph.is_directed():

        roots = [
            node
            for node in graph.nodes()
            if graph.in_degree(node) == 0
        ]

    else:

        roots = [
            node
            for node in graph.nodes()
            if graph.degree(node) <= 1
        ]

    if not roots:
        roots = [next(iter(graph.nodes()))]

    max_depth = 0

    for root in roots:

        try:
            lengths = nx.single_source_shortest_path_length(
                graph,
                root
            )

            if lengths:
                max_depth = max(
                    max_depth,
                    max(lengths.values())
                )

        except Exception:
            continue

    return max_depth


# ============================================================
# WL SUBTREE EXTRACTION
# ============================================================

def stable_hash(text):
    """
    Stable MD5 hash.

    Python's built-in hash() is randomized between processes,
    so MD5 is used for reproducibility.
    """

    return hashlib.md5(
        text.encode("utf-8")
    ).hexdigest()


def get_children(graph, node):
    """
    Get child nodes.

    For directed DOM graphs:
        successors = children

    For undirected graphs:
        neighbors are used as fallback.
    """

    if graph.is_directed():
        return list(graph.successors(node))

    return list(graph.neighbors(node))


def wl_features(G, h=3, max_neigh=None):
    """
    Extract cumulative WL subtree features.

    This follows the original experimental definition:
        - Directed DOM graph: use successors (children) only
        - max_neigh=None: use all children
        - MD5 hash with "_" delimiter
        - cumulative features:
              h=1 -> h0 + h1
              h=2 -> h0 + h1 + h2
              h=3 -> h0 + h1 + h2 + h3
    """
    labels = {n: get_node_label(G, n) for n in G.nodes()}
    features = Counter(labels.values())

    for _ in range(h):
        new_labels = {}

        for node in G.nodes():
            neigh = []

            if isinstance(G, nx.DiGraph):
                neigh += [labels[n] for n in G.successors(node)]
            else:
                neigh += [labels[n] for n in G.neighbors(node)]

            neigh.sort()

            if max_neigh is not None:
                neigh = neigh[:max_neigh]

            combined = labels[node] + "_" + "_".join(neigh)
            new_label = hashlib.md5(
                combined.encode("utf-8")
            ).hexdigest()

            new_labels[node] = new_label

        labels = new_labels
        features.update(labels.values())

    return features


# ============================================================
# STREAMING WL EXTRACTION FOR A DATASET
# ============================================================

def extract_dataset_wl(directory, max_depth=3):
    """
    Extract aggregate WL feature counts from a directory.

    Also returns:
        number of graphs
        total node count
    """

    total_counter = {
        f"h{h}": Counter()
        for h in range(1, max_depth + 1)
    }

    graph_count = 0
    total_nodes = 0

    for path, graph in iter_graphs(directory):

        graph_count += 1
        total_nodes += graph.number_of_nodes()

        # Extract each WL depth using the same definition
        # as the original experimental code:
        # h=1 -> h0+h1, h=2 -> h0+h1+h2, h=3 -> h0+h1+h2+h3
        for h in range(1, max_depth + 1):

            features = wl_features(
                graph,
                h=h,
                max_neigh=None
            )

            total_counter[f"h{h}"].update(features)

    return (
        total_counter,
        graph_count,
        total_nodes
    )


# ============================================================
# DOM STATISTICS DATASET
# ============================================================

def build_dom_statistics_dataset(name, directory):

    rows = []

    print(f"\n[DOM] {name}")
    print(f"Path: {directory}")

    for path, graph in iter_graphs(directory):

        stats = calculate_dom_statistics(graph)

        stats["group"] = name
        stats["file"] = path.name

        rows.append(stats)

    print(f"Loaded graphs: {len(rows)}")

    return rows


# ============================================================
# WL FEATURE UTILITIES
# ============================================================



def jaccard_similarity(counter_a, counter_b, top_k=100):
    """
    Jaccard similarity of top-K WL features.
    """

    top_a = {
        x[0]
        for x in counter_a.most_common(top_k)
    }

    top_b = {
        x[0]
        for x in counter_b.most_common(top_k)
    }

    union = top_a | top_b
    intersection = top_a & top_b

    if not union:
        return 0.0

    return len(intersection) / len(union)


def cosine_similarity_counter(counter_a, counter_b):
    """
    Cosine similarity between two WL frequency vectors.
    """

    keys = set(counter_a.keys()) | set(counter_b.keys())

    if not keys:
        return 0.0

    vec_a = np.array(
        [counter_a.get(k, 0) for k in keys],
        dtype=float
    )

    vec_b = np.array(
        [counter_b.get(k, 0) for k in keys],
        dtype=float
    )

    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(
        np.dot(vec_a, vec_b)
        / (norm_a * norm_b)
    )


# ============================================================
# WL OVERLAP ANALYSIS
# ============================================================

def run_wl_overlap_analysis():

    print("\n" + "=" * 70)
    print("WL STRUCTURAL OVERLAP ANALYSIS")
    print("=" * 70)

    print("\n[1] Extracting Real Phishing WL features...")

    real_wl = {}

    for h in WL_DEPTHS:

        counters, graph_count, total_nodes = (
            extract_dataset_wl(
                REAL_PHISH_DIR,
                max_depth=h
            )
        )

        real_wl[h] = counters[f"h{h}"]

        print(
            f"Real Phish | h={h} | "
            f"graphs={graph_count:,} | "
            f"nodes={total_nodes:,} | "
            f"features={len(real_wl[h]):,}"
        )

    # --------------------------------------------------------
    # LLM datasets
    # --------------------------------------------------------

    all_results = []
    top_feature_rows = []

    for model_name, directory in LLM_DIRS.items():

        print("\n" + "-" * 70)
        print(f"MODEL: {model_name}")
        print("-" * 70)

        llm_wl = {}

        for h in WL_DEPTHS:

            counters, graph_count, total_nodes = (
                extract_dataset_wl(
                    directory,
                    max_depth=h
                )
            )

            llm_wl[h] = counters[f"h{h}"]

            print(
                f"{model_name} | h={h} | "
                f"graphs={graph_count:,} | "
                f"nodes={total_nodes:,} | "
                f"features={len(llm_wl[h]):,}"
            )

        # ----------------------------------------------------
        # Compare each WL depth
        # ----------------------------------------------------

        for h in WL_DEPTHS:

            real_counter = real_wl[h]
            llm_counter = llm_wl[h]

            jaccard = jaccard_similarity(
                real_counter,
                llm_counter,
                top_k=TOP_K
            )

            cosine = cosine_similarity_counter(
                real_counter,
                llm_counter
            )

            # Top-K intersection
            real_top = {
                x[0]
                for x in real_counter.most_common(TOP_K)
            }

            llm_top = {
                x[0]
                for x in llm_counter.most_common(TOP_K)
            }

            intersection = len(
                real_top & llm_top
            )

            all_results.append({
                "model": model_name,
                "wl_depth": h,
                "real_unique_features": len(real_counter),
                "llm_unique_features": len(llm_counter),
                "real_total_features": sum(real_counter.values()),
                "llm_total_features": sum(llm_counter.values()),
                "top_k": TOP_K,
                "top_k_overlap_count": intersection,
                "top_k_jaccard": jaccard,
                "cosine_similarity": cosine,
            })

            # ------------------------------------------------
            # Save top features
            # ------------------------------------------------

            real_top_features = (
                real_counter.most_common(TOP_K)
            )

            llm_top_features = (
                llm_counter.most_common(TOP_K)
            )

            real_feature_dict = dict(
                real_top_features
            )

            llm_feature_dict = dict(
                llm_top_features
            )

            common_features = (
                set(real_feature_dict)
                & set(llm_feature_dict)
            )

            for feature in common_features:

                top_feature_rows.append({
                    "model": model_name,
                    "wl_depth": h,
                    "feature": feature,
                    "real_count": real_feature_dict[feature],
                    "llm_count": llm_feature_dict[feature],
                    "real_rank": (
                        list(real_feature_dict.keys())
                        .index(feature) + 1
                    ),
                    "llm_rank": (
                        list(llm_feature_dict.keys())
                        .index(feature) + 1
                    ),
                })

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    result_df = pd.DataFrame(all_results)

    result_path = (
        RESULT_DIR
        / "wl_overlap_summary.csv"
    )

    result_df.to_csv(
        result_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSaved:")
    print(result_path)

    top_df = pd.DataFrame(top_feature_rows)

    top_path = (
        RESULT_DIR
        / "wl_top_features_real_vs_llm.csv"
    )

    top_df.to_csv(
        top_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(top_path)

    return result_df, top_df


# ============================================================
# DOM STATISTICAL ANALYSIS
# ============================================================

def run_dom_analysis():

    print("\n" + "=" * 70)
    print("DOM STRUCTURAL STATISTICS ANALYSIS")
    print("=" * 70)

    all_rows = []

    # Real phishing
    all_rows.extend(
        build_dom_statistics_dataset(
            "Real Phish",
            REAL_PHISH_DIR
        )
    )

    # Real benign
    all_rows.extend(
        build_dom_statistics_dataset(
            "Real Benign",
            REAL_BENIGN_DIR
        )
    )

    # LLM
    for model_name, directory in LLM_DIRS.items():

        all_rows.extend(
            build_dom_statistics_dataset(
                model_name,
                directory
            )
        )

    df = pd.DataFrame(all_rows)

    output_path = (
        RESULT_DIR
        / "dom_statistics.csv"
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSaved:")
    print(output_path)

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    numeric_columns = [
        "node_count",
        "max_depth",
        "avg_branching_factor",
        "leaf_ratio",
        "html_tag_ratio",
        "custom_tag_ratio",
        "unique_tag_count",
        "form_count",
        "input_count",
    ]

    summary = (
        df.groupby("group")[numeric_columns]
        .agg(["mean", "median", "std"])
    )

    summary_path = (
        RESULT_DIR
        / "dom_statistics_summary.csv"
    )

    summary.to_csv(
        summary_path,
        encoding="utf-8-sig"
    )

    print(summary_path)

    return df, summary


# ============================================================
# MANN-WHITNEY TEST
# ============================================================

def run_statistical_tests(df):

    print("\n" + "=" * 70)
    print("REAL PHISH vs LLM STATISTICAL TESTS")
    print("=" * 70)

    features = [
        "node_count",
        "max_depth",
        "avg_branching_factor",
        "leaf_ratio",
        "html_tag_ratio",
        "unique_tag_count",
        "form_count",
        "input_count",
    ]

    results = []

    real = df[
        df["group"] == "Real Phish"
    ]

    for model_name in LLM_DIRS.keys():

        llm = df[
            df["group"] == model_name
        ]

        for feature in features:

            x = real[feature].dropna()
            y = llm[feature].dropna()

            try:

                statistic, p_value = mannwhitneyu(
                    x,
                    y,
                    alternative="two-sided"
                )

            except Exception:

                statistic = np.nan
                p_value = np.nan

            results.append({
                "model": model_name,
                "feature": feature,
                "real_median": x.median(),
                "llm_median": y.median(),
                "real_mean": x.mean(),
                "llm_mean": y.mean(),
                "U_statistic": statistic,
                "p_value": p_value,
            })

    result_df = pd.DataFrame(results)

    path = (
        RESULT_DIR
        / "dom_statistics_mannwhitney.csv"
    )

    result_df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSaved:")
    print(path)

    return result_df


# ============================================================
# DOM BOXPLOT
# ============================================================

def plot_dom_statistics(df):

    features = [
        "node_count",
        "max_depth",
        "avg_branching_factor",
        "leaf_ratio",
    ]

    plot_df = df[
        df["group"].isin(
            ["Real Phish"] + list(LLM_DIRS.keys())
        )
    ].copy()

    for feature in features:

        plt.figure(figsize=(12, 6))

        sns.boxplot(
            data=plot_df,
            x="group",
            y=feature
        )

        plt.xticks(
            rotation=30,
            ha="right"
        )

        plt.title(
            f"Real Phishing vs LLM-generated Phishing: {feature}"
        )

        plt.tight_layout()

        path = (
            RESULT_DIR
            / f"dom_{feature}_boxplot.png"
        )

        plt.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved: {path}")


# ============================================================
# WL HEATMAP
# ============================================================

def plot_wl_heatmaps(result_df):

    for metric in [
        "top_k_jaccard",
        "cosine_similarity"
    ]:

        pivot = result_df.pivot(
            index="model",
            columns="wl_depth",
            values=metric
        )

        plt.figure(figsize=(8, 5))

        sns.heatmap(
            pivot,
            annot=True,
            fmt=".3f",
            cmap="YlGnBu",
            vmin=0,
            vmax=1
        )

        plt.xlabel("WL depth")
        plt.ylabel("LLM model")

        plt.title(
            f"Real Phish vs LLM Phish - {metric}"
        )

        plt.tight_layout()

        filename = (
            "wl_jaccard_heatmap.png"
            if metric == "top_k_jaccard"
            else "wl_cosine_heatmap.png"
        )

        path = RESULT_DIR / filename

        plt.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved: {path}")


# ============================================================
# TOP FEATURE OVERLAP
# ============================================================

def plot_top_feature_overlap(result_df):

    plot_df = result_df[
        result_df["wl_depth"] == 2
    ].copy()

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=plot_df,
        x="model",
        y="top_k_jaccard"
    )

    plt.ylim(0, 1)

    plt.xticks(
        rotation=30,
        ha="right"
    )

    plt.ylabel(
        f"Jaccard Similarity (Top-{TOP_K} WL features)"
    )

    plt.xlabel("LLM model")

    plt.title(
        "Overlap of Dominant WL Subtree Features\n"
        "between Real and LLM-generated Phishing"
    )

    plt.tight_layout()

    path = (
        RESULT_DIR
        / "wl_top_feature_overlap.png"
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {path}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("REAL vs LLM STRUCTURAL ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. DOM statistics
    # --------------------------------------------------------

    dom_df, dom_summary = run_dom_analysis()

    # --------------------------------------------------------
    # 2. Statistical significance
    # --------------------------------------------------------

    run_statistical_tests(dom_df)

    # --------------------------------------------------------
    # 3. DOM plots
    # --------------------------------------------------------

    plot_dom_statistics(dom_df)

    # --------------------------------------------------------
    # 4. WL structural overlap
    # --------------------------------------------------------

    wl_result_df, wl_top_df = (
        run_wl_overlap_analysis()
    )

    # --------------------------------------------------------
    # 5. WL plots
    # --------------------------------------------------------

    plot_wl_heatmaps(wl_result_df)

    plot_top_feature_overlap(
        wl_result_df
    )

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)

    print(f"\nResults saved to:")
    print(RESULT_DIR)