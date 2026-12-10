import os
import sys
import pickle
import hashlib
from collections import Counter

import networkx as nx
import pandas as pd
from tqdm import tqdm

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    recall_score
)


# -----------------------------
# HTML TAG
# -----------------------------
HTML_TAGS = {
    "html","head","body",
    "div","span","section","article","nav","header","footer","main",
    "p","a",
    "form","input","button","label","textarea","select","option",
    "img","iframe","script","link",
    "table","tr","td","th",
    "ul","li"
}


# -----------------------------
# graph load (with path)
# -----------------------------
def load_graphs_with_paths(path):
    graphs, labels, paths = [], [], []

    for label in ["Phish", "NotPhish"]:
        label_path = os.path.join(path, label)

        for file in os.listdir(label_path):
            if not file.endswith(".pkl"):
                continue

            full_path = os.path.join(label_path, file)

            with open(full_path, "rb") as f:
                G = pickle.load(f)

            if G.number_of_nodes() > 10000:
                continue

            graphs.append(G)
            labels.append(1 if label == "Phish" else 0)
            paths.append(full_path)

    return graphs, labels, paths


# -----------------------------
# LLM load (recursive)
# -----------------------------
def load_llm_graphs_recursive(root_path):
    graphs = []

    for root, _, files in os.walk(root_path):
        for file in files:
            if file.endswith(".pkl"):
                full_path = os.path.join(root, file)

                with open(full_path, "rb") as f:
                    G = pickle.load(f)

                if G.number_of_nodes() > 10000:
                    continue

                graphs.append(G)

    labels = [1] * len(graphs)
    return graphs, labels


# -----------------------------
# label
# -----------------------------
def get_node_label(G, n):
    data = G.nodes[n]

    for key in ["label","tag","name"]:
        if key in data:
            return str(data[key]).lower().strip()

    return "unk"


# -----------------------------
# semantic label
# -----------------------------
def extract_semantic_label_set(graphs, min_freq=5):
    counter = Counter()

    for G in graphs:
        for n in G.nodes():
            label = get_node_label(G, n)
            if label not in HTML_TAGS:
                counter[label] += 1

    semantic = {k for k,v in counter.items() if v >= min_freq}
    return semantic


# -----------------------------
# WL
# -----------------------------
def wl_features(G, h=2):

    labels = {
        n: get_node_label(G, n)
        for n in G.nodes()
    }

    # h=0 tag feature
    features = Counter()

    for v in labels.values():
        features[f"h0::{v}"] += 1

    for _ in range(h):
        new_labels = {}

        for node in G.nodes():
            neigh = [labels[n] for n in G.successors(node)] if isinstance(G, nx.DiGraph) else [labels[n] for n in G.neighbors(node)]
            neigh.sort()

            s = labels[node] + "_" + "_".join(neigh[:5])
            new_labels[node] = hashlib.md5(s.encode()).hexdigest()

        labels = new_labels
        for v in labels.values():
            features[f"h{_+1}::{v}"] += 1

    return features


def tag_features(G):
    total = G.number_of_nodes()
    f = Counter()

    for n in G.nodes():
        label = get_node_label(G,n)
        if label in HTML_TAGS:
            f[label]+=1

    for k in f:
        f[k]/=total

    return f


def semantic_features(G, semantic_set):
    total = G.number_of_nodes()
    f = Counter()

    for n in G.nodes():
        label = get_node_label(G,n)
        if label in semantic_set:
            f[label]+=1

    for k in f:
        f[k]/=total

    return f

# -----------------------------
# DOM statistical features
# -----------------------------
def find_root(G):
    if isinstance(G, nx.DiGraph):
        roots = [n for n in G.nodes() if G.in_degree(n) == 0]
        if len(roots) > 0:
            return roots[0]

    nodes = list(G.nodes())
    return nodes[0] if len(nodes) > 0 else None


def compute_max_depth(G):
    root = find_root(G)

    if root is None:
        return 0

    try:
        lengths = nx.single_source_shortest_path_length(G, root)
        return max(lengths.values()) if len(lengths) > 0 else 0
    except:
        return 0


def dom_stat_features(G):
    num_nodes = G.number_of_nodes()

    if num_nodes == 0:
        return {
            "node_count": 0,
            "max_depth": 0,
            "avg_branching_factor": 0,
            "leaf_ratio": 0
        }

    max_depth = compute_max_depth(G)

    if isinstance(G, nx.DiGraph):
        degrees = [G.out_degree(n) for n in G.nodes()]
    else:
        degrees = [G.degree(n) for n in G.nodes()]

    internal_nodes = [d for d in degrees if d > 0]
    leaf_nodes = sum(1 for d in degrees if d == 0)

    avg_branching_factor = (
        sum(internal_nodes) / len(internal_nodes)
        if len(internal_nodes) > 0 else 0
    )

    leaf_ratio = leaf_nodes / num_nodes

    return {
        "node_count": num_nodes,
        "max_depth": max_depth,
        "avg_branching_factor": avg_branching_factor,
        "leaf_ratio": leaf_ratio
    }
# -----------------------------
# feature matrix
# -----------------------------
def build_matrix(graphs, mode, vocab=None, semantic_set=None):
    feats = []

    for G in tqdm(graphs):
        if mode=="wl":
            f = wl_features(G)

        elif mode=="tag":
            f = tag_features(G)

        elif mode=="semantic":
            f = semantic_features(G, semantic_set)

        elif mode=="domstat":
            f = dom_stat_features(G)

        feats.append(f)
    if mode == "domstat":
        df = pd.DataFrame(feats)
        return df, list(df.columns)
    if vocab is None:
        counter = Counter()
        for f in feats:
            counter.update(f)
        vocab = [k for k,_ in counter.most_common(3000)]

    X = []
    for f in feats:
        X.append([f.get(v,0) for v in vocab])

    return pd.DataFrame(X, columns=vocab), vocab


# -----------------------------
# False Positive 분석
# -----------------------------
def analyze_fp(graphs, labels, clf, X, paths):
    pred = clf.predict(X)

    print("\n==== FALSE POSITIVE ANALYSIS ====")

    for i in range(len(labels)):
        if labels[i]==0 and pred[i]==1:

            G = graphs[i]

            input_cnt = sum(1 for n in G.nodes() if "input" in get_node_label(G,n))
            form_cnt = sum(1 for n in G.nodes() if "form" in get_node_label(G,n))
            iframe_cnt = sum(1 for n in G.nodes() if "iframe" in get_node_label(G,n))
            script_cnt = sum(1 for n in G.nodes() if "script_external" in get_node_label(G,n))

            print("\n--- FP ---")
            print(paths[i])
            print("nodes:", G.number_of_nodes())
            print("input:", input_cnt, "form:", form_cnt, "iframe:", iframe_cnt, "script:", script_cnt)


# ============================
# MAIN
# ============================

train_path = "D:/paper/website/pkl/training"
val_path   = "D:/paper/website/pkl/validation"
llm_path   = "D:/paper/website/pkl/llm_phish/claude-haiku-4-5"

print("Loading real data...")
train_g, train_y, _ = load_graphs_with_paths(train_path)
val_g, val_y, val_paths = load_graphs_with_paths(val_path)

print("Loading LLM...")
llm_g, llm_y = load_llm_graphs_recursive(llm_path)

print("LLM samples:", len(llm_g))


# semantic
semantic_set = extract_semantic_label_set(train_g)


# -----------------------------
# TAG
# -----------------------------
X_train_tag, vocab_tag = build_matrix(train_g, "tag")
X_val_tag, _ = build_matrix(val_g, "tag", vocab_tag)

clf_tag = RandomForestClassifier(n_estimators=200, random_state=42)
clf_tag.fit(X_train_tag, train_y)

print("\nTAG VALID")
pred_tag = clf_tag.predict(X_val_tag)
print(classification_report(val_y, pred_tag, digits=4))
print(f"TAG Accuracy: {accuracy_score(val_y, pred_tag):.4f}")

X_llm_tag, _ = build_matrix(llm_g, "tag", vocab_tag)
print(f"TAG LLM Recall: {recall_score(llm_y, clf_tag.predict(X_llm_tag)):.4f}")


# -----------------------------
# SEMANTIC
# -----------------------------
X_train_sem, vocab_sem = build_matrix(train_g, "semantic", semantic_set=semantic_set)
X_val_sem, _ = build_matrix(val_g, "semantic", vocab_sem, semantic_set)

clf_sem = RandomForestClassifier(n_estimators=200)
clf_sem.fit(X_train_sem, train_y)

print("\nSEMANTIC VALID")
pred_sem = clf_sem.predict(X_val_sem)
print(classification_report(val_y, pred_sem, digits=4))
print(f"SEMANTIC Accuracy: {accuracy_score(val_y, pred_sem):.4f}")

X_llm_sem, _ = build_matrix(llm_g, "semantic", vocab_sem, semantic_set)
print(f"SEMANTIC LLM Recall: {recall_score(llm_y, clf_sem.predict(X_llm_sem)):.4f}")

# -----------------------------
# DOM STATISTICS
# -----------------------------
X_train_dom, vocab_dom = build_matrix(train_g, "domstat")
X_val_dom, _ = build_matrix(val_g, "domstat", vocab_dom)

clf_dom = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

clf_dom.fit(X_train_dom, train_y)

print("\nDOM STAT VALID")

pred_dom = clf_dom.predict(X_val_dom)

print(classification_report(val_y, pred_dom, digits=4))
print(f"DOM Accuracy: {accuracy_score(val_y, pred_dom):.4f}")

X_llm_dom, _ = build_matrix(llm_g, "domstat", vocab_dom)

print(
    f"DOM LLM Recall: "
    f"{recall_score(llm_y, clf_dom.predict(X_llm_dom)):.4f}"
)


# -----------------------------
# WL (핵심)
# -----------------------------
X_train_wl, vocab_wl = build_matrix(train_g, "wl")
X_val_wl, _ = build_matrix(val_g, "wl", vocab_wl)

clf_wl = RandomForestClassifier(n_estimators=200,
    random_state=42)
clf_wl.fit(X_train_wl, train_y)

print("\nWL VALID")
pred_val = clf_wl.predict(X_val_wl)
print(classification_report(val_y, pred_val, digits=4))
print(f"WL Accuracy: {accuracy_score(val_y, pred_val):.4f}")
print("Confusion Matrix:")
print(confusion_matrix(val_y, pred_val))

X_llm_wl, _ = build_matrix(llm_g, "wl", vocab_wl)
print(f"WL LLM Recall: {recall_score(llm_y, clf_wl.predict(X_llm_wl)):.4f}")
# -----------------------------
# FEATURE IMPORTANCE SUMMARY
# -----------------------------
importances = clf_wl.feature_importances_

tag_importance = 0
subtree_importance = 0

for feat, imp in zip(vocab_wl, importances):

    if feat.startswith("h0::"):
        tag_importance += imp
    else:
        subtree_importance += imp

total_importance = tag_importance + subtree_importance

print("\n==== FEATURE IMPORTANCE SUMMARY ====")

print(
    "Tag-only importance (h=0):",
    round(tag_importance, 4)
)

print(
    "Subtree importance (h>=1):",
    round(subtree_importance, 4)
)

print(
    "Subtree share:",
    round(subtree_importance / total_importance * 100, 2),
    "%"
)

# -----------------------------
# FALSE POSITIVE 분석
# -----------------------------
analyze_fp(val_g, val_y, clf_wl, X_val_wl, val_paths)


print("\nDONE")
sys.exit()