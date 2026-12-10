#tag+segmantic
import os
import sys
import pickle
import hashlib
from collections import Counter

import networkx as nx
import pandas as pd
from tqdm import tqdm

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix


# -----------------------------
# HTML 표준 tag 집합
# -----------------------------
HTML_TAGS = {
    "html", "head", "body",

    # layout
    "div", "span", "section", "article", "nav",
    "header", "footer", "main",

    # text
    "p", "a",

    # form
    "form", "input", "button", "label",
    "textarea", "select", "option",

    # media
    "img", "iframe", "script", "link",

    # table
    "table", "tr", "td", "th",

    # misc
    "ul", "li"
}


# -----------------------------
# 그래프 로드
# -----------------------------
def load_graphs(path):
    graphs = []
    labels = []

    for label in ["Phish", "NotPhish"]:
        label_path = os.path.join(path, label)

        for file in os.listdir(label_path):
            if not file.endswith(".pkl"):
                continue

            with open(os.path.join(label_path, file), "rb") as f:
                G = pickle.load(f)

            # 너무 큰 DOM 제거 (메모리 보호)
            if G.number_of_nodes() > 10000:
                continue

            graphs.append(G)
            labels.append(1 if label == "Phish" else 0)

    return graphs, labels


# -----------------------------
# node label 읽기
# -----------------------------
def get_node_label(G, n):
    data = G.nodes[n]

    if "label" in data:
        return str(data["label"]).strip().lower()
    elif "tag" in data:
        return str(data["tag"]).strip().lower()
    elif "name" in data:
        return str(data["name"]).strip().lower()
    else:
        return "unk"


# -----------------------------
# semantic label 자동 추출
# HTML 표준 tag가 아니면 semantic/custom label 후보로 간주
# -----------------------------
def extract_semantic_label_set(graphs, min_freq=5):
    counter = Counter()

    for G in tqdm(graphs, desc="Extracting semantic label candidates"):
        for n in G.nodes():
            label = get_node_label(G, n)
            if label not in HTML_TAGS:
                counter[label] += 1

    semantic_label_set = set()

    for label, freq in counter.items():
        if freq >= min_freq:
            semantic_label_set.add(label)

    return semantic_label_set, counter


# -----------------------------
# WL subtree feature
# -----------------------------
def wl_features(G, h=3, max_neigh=None):
    labels = {n: get_node_label(G, n) for n in G.nodes()}
    features = Counter(labels.values())

    for _ in range(h):
        new_labels = {}

        for node in G.nodes():
            neigh = []

            if isinstance(G, nx.DiGraph):
                #neigh += [labels[n] for n in G.predecessors(node)]
                neigh += [labels[n] for n in G.successors(node)]
            else:
                neigh += [labels[n] for n in G.neighbors(node)]

            neigh.sort()
            neigh = neigh[:max_neigh]

            combined = labels[node] + "_" + "_".join(neigh)
            new_label = hashlib.md5(combined.encode()).hexdigest()

            new_labels[node] = new_label

        labels = new_labels
        features.update(labels.values())

    return features


# -----------------------------
# Tag count baseline
# semantic/custom label 제외
# -----------------------------
#def tag_count_features(G):
    features = Counter()

    for n in G.nodes():
        label = get_node_label(G, n)

        if label in HTML_TAGS:
            features[label] += 1 / G.number_of_nodes()

    return features


# -----------------------------
# Semantic label count baseline
# semantic/custom label만 사용
# -----------------------------
#def semantic_count_features(G):
    features = Counter()

    for n in G.nodes():
        label = get_node_label(G, n)

        if label not in HTML_TAGS:
            features[label] += 1

    return features
# -----------------------------
# Tag count baseline
# semantic/custom label 제외
# -----------------------------
def tag_count_features(G):
    features = Counter()
    total = G.number_of_nodes()
    if total == 0:
        return features
    
    for n in G.nodes():
        label = get_node_label(G, n)
        if label in HTML_TAGS:
            features[label] += 1

    # raw count → 비율로 정규화
    for k in features:
        features[k] = features[k] / total   # ← 추가
    
    return features


# -----------------------------
# Semantic label count baseline
# semantic/custom label만 사용
# -----------------------------
def semantic_count_features(G, semantic_label_set):
    features = Counter()
    total = G.number_of_nodes()
    if total == 0:
        return features
    
    for n in G.nodes():
        label = get_node_label(G, n)
        if label in semantic_label_set:
            features[label] += 1

    # raw count → 비율로 정규화
    for k in features:
        features[k] = features[k] / total   # ← 추가
    
    return features

# -----------------------------
# DOM statistical baseline
# -----------------------------
def find_root(G):
    if isinstance(G, nx.DiGraph):
        roots = [n for n in G.nodes() if G.in_degree(n) == 0]
        if len(roots) > 0:
            return roots[0]

    nodes = list(G.nodes())
    if len(nodes) == 0:
        return None

    return nodes[0]


def compute_max_depth(G):
    root = find_root(G)

    if root is None:
        return 0

    try:
        lengths = nx.single_source_shortest_path_length(G, root)
        if len(lengths) == 0:
            return 0
        return max(lengths.values())
    except Exception:
        return 0


def dom_stat_features(G):
    num_nodes = G.number_of_nodes()

    if num_nodes == 0:
        return {
            "node_count": 0,
            "max_depth": 0,
            "avg_branching_factor": 0.0,
            "leaf_ratio": 0.0
        }

    max_depth = compute_max_depth(G)

    if isinstance(G, nx.DiGraph):
        out_degrees = [G.out_degree(n) for n in G.nodes()]
    else:
        out_degrees = [G.degree(n) for n in G.nodes()]

    internal_nodes = [d for d in out_degrees if d > 0]
    leaf_count = sum(1 for d in out_degrees if d == 0)

    avg_branching_factor = (
        sum(internal_nodes) / len(internal_nodes)
        if len(internal_nodes) > 0 else 0.0
    )

    leaf_ratio = leaf_count / num_nodes

    return {
        "node_count": num_nodes,
        "max_depth": max_depth,
        "avg_branching_factor": avg_branching_factor,
        "leaf_ratio": leaf_ratio
    }


# -----------------------------
# feature matrix 생성
# mode:
#   "wl"
#   "tag"
#   "semantic"
#   "domstat"
# -----------------------------
def build_feature_matrix(
    graphs,
    mode="wl",
    vocab=None,
    top_k=3000,
    h=3,
    max_neigh=None,
    semantic_label_set=None
):
    all_features = []

    if mode == "wl":
        desc = f"Extracting WL features (h={h})"
    elif mode == "tag":
        desc = "Extracting Tag Count features"
    elif mode == "semantic":
        desc = "Extracting Semantic Count features"
    elif mode == "domstat":
        desc = "Extracting DOM Statistical features"
    else:
        raise ValueError("Unknown mode")

    for G in tqdm(graphs, desc=desc):
        if mode == "wl":
            f = wl_features(G, h=h, max_neigh=max_neigh)
        elif mode == "tag":
            f = tag_count_features(G)
        elif mode == "semantic":
            f = semantic_count_features(G, semantic_label_set)
        elif mode == "domstat":
            f = dom_stat_features(G)

        all_features.append(f)

    if mode == "domstat":
        df = pd.DataFrame(all_features)
        return df, list(df.columns)

    if vocab is None:
        feature_count = Counter()

        for f in all_features:
            feature_count.update(f)

        vocab = [f for f, _ in feature_count.most_common(top_k)]

    rows = []

    for f in all_features:
        row = []

        for v in vocab:
            row.append(f.get(v, 0))

        rows.append(row)

    df = pd.DataFrame(rows, columns=vocab)

    return df, vocab


# -----------------------------
# 평가 함수
# -----------------------------
def run_experiment(name, X_train, y_train, X_val, y_val):
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)
    print("Train feature dim:", X_train.shape)
    print("Val feature dim:", X_val.shape)

    clf = RandomForestClassifier(
        n_estimators=200,
        n_jobs=1,
        random_state=42
    )

    clf.fit(X_train, y_train)
    pred = clf.predict(X_val)

    acc = accuracy_score(y_val, pred)

    print("Accuracy:", round(acc, 4))
    print(classification_report(y_val, pred, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(y_val, pred))

    return acc


# -----------------------------
# 실행
# -----------------------------
train_path = "D:/paper/website/pkl/training"
val_path = "D:/paper/website/pkl/validation"

print("Loading graphs...")

train_graphs, train_labels = load_graphs(train_path)
val_graphs, val_labels = load_graphs(val_path)

print("Train graphs:", len(train_graphs))
print("Val graphs:", len(val_graphs))
print("Train Phish:", sum(train_labels))
print("Train NotPhish:", len(train_labels) - sum(train_labels))
print("Val Phish:", sum(val_labels))
print("Val NotPhish:", len(val_labels) - sum(val_labels))

# -----------------------------
# semantic label 자동 추출
# train에서만 추출
# -----------------------------
semantic_label_set, semantic_counter = extract_semantic_label_set(
    train_graphs,
    min_freq=5 #200
)

#print("\n# Semantic label candidates:", len(semantic_label_set))
#print("Top 30 semantic labels:")
#for label, cnt in semantic_counter.most_common(30):
#    print(label, cnt)

# -----------------------------
# 1) Tag Count baseline
# -----------------------------
X_train_tag, vocab_tag = build_feature_matrix(
    train_graphs,
    mode="tag",
    vocab=None,
    top_k=3000,
    #semantic_label_set=semantic_label_set
)

X_val_tag, _ = build_feature_matrix(
    val_graphs,
    mode="tag",
    vocab=vocab_tag,
    top_k=3000,
    #semantic_label_set=semantic_label_set
)

run_experiment(
    "Baseline 1: Tag Count",
    X_train_tag, train_labels,
    X_val_tag, val_labels
)

# -----------------------------
# 2) Semantic Label Count baseline
# -----------------------------
X_train_sem, vocab_sem = build_feature_matrix(
    train_graphs,
    mode="semantic",
    vocab=None,
    top_k=3000,
    semantic_label_set=semantic_label_set
)

X_val_sem, _ = build_feature_matrix(
    val_graphs,
    mode="semantic",
    vocab=vocab_sem,
    top_k=3000,
    semantic_label_set=semantic_label_set
)

run_experiment(
    "Baseline 2: Semantic Label Count",
    X_train_sem, train_labels,
    X_val_sem, val_labels
)

# -----------------------------
# 3) DOM Statistical baseline
# -----------------------------
X_train_stat, vocab_stat = build_feature_matrix(
    train_graphs,
    mode="domstat"
)

X_val_stat, _ = build_feature_matrix(
    val_graphs,
    mode="domstat",
    vocab=vocab_stat
)

run_experiment(
    "Baseline 3: DOM Statistical Features",
    X_train_stat, train_labels,
    X_val_stat, val_labels
)

# -----------------------------
# 4) WL h=1
# -----------------------------
X_train_wl1, vocab_wl1 = build_feature_matrix(
    train_graphs,
    mode="wl",
    vocab=None,
    top_k=3000,
    h=1,
    max_neigh=5
)

X_val_wl1, _ = build_feature_matrix(
    val_graphs,
    mode="wl",
    vocab=vocab_wl1,
    top_k=3000,
    h=1,
    max_neigh=5
)

run_experiment(
    "Proposed: WL Subtree (h=1)",
    X_train_wl1, train_labels,
    X_val_wl1, val_labels
)

# -----------------------------
# 5) WL h=2
# -----------------------------
X_train_wl2, vocab_wl2 = build_feature_matrix(
    train_graphs,
    mode="wl",
    vocab=None,
    top_k=3000,
    h=2,
    max_neigh=5
)

X_val_wl2, _ = build_feature_matrix(
    val_graphs,
    mode="wl",
    vocab=vocab_wl2,
    top_k=3000,
    h=2,
    max_neigh=5
)

run_experiment(
    "Proposed: WL Subtree (h=2)",
    X_train_wl2, train_labels,
    X_val_wl2, val_labels
)

# -----------------------------
# 6) WL h=3
# -----------------------------
X_train_wl3, vocab_wl3 = build_feature_matrix(
    train_graphs,
    mode="wl",
    vocab=None,
    top_k=3000,
    h=3,
    max_neigh=5
)

X_val_wl3, _ = build_feature_matrix(
    val_graphs,
    mode="wl",
    vocab=vocab_wl3,
    top_k=3000,
    h=3,
    max_neigh=5
)

run_experiment(
    "Proposed: WL Subtree (h=3)",
    X_train_wl3, train_labels,
    X_val_wl3, val_labels
)

print("\nProgram finished")
sys.exit()