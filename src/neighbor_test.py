import os
import pickle
import hashlib
from collections import Counter

import networkx as nx
import pandas as pd
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


HTML_TAGS = {
    "html", "head", "body",
    "div", "span", "section", "article", "nav",
    "header", "footer", "main",
    "p", "a",
    "form", "input", "button", "label",
    "textarea", "select", "option",
    "img", "iframe", "script", "link",
    "table", "tr", "td", "th",
    "ul", "li"
}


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
            if G.number_of_nodes() > 10000:
                continue
            graphs.append(G)
            labels.append(1 if label == "Phish" else 0)
    return graphs, labels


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


def wl_features(G, h=3, max_neigh=None):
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
            new_label = hashlib.md5(combined.encode()).hexdigest()
            new_labels[node] = new_label
        labels = new_labels
        features.update(labels.values())

    return features


def build_feature_matrix(graphs, h=3, max_neigh=None, vocab=None, top_k=3000):
    all_features = []
    for G in tqdm(graphs, desc=f"WL h={h} max_neigh={max_neigh}", leave=False):
        f = wl_features(G, h=h, max_neigh=max_neigh)
        all_features.append(f)

    if vocab is None:
        feature_count = Counter()
        for f in all_features:
            feature_count.update(f)
        vocab = [f for f, _ in feature_count.most_common(top_k)]

    rows = []
    for f in all_features:
        rows.append([f.get(v, 0) for v in vocab])

    return pd.DataFrame(rows, columns=vocab), vocab


# -----------------------------
# 실행
# -----------------------------
train_path = "D:/paper/website/pkl/training"
val_path = "D:/paper/website/pkl/validation"

print("Loading graphs...")
train_graphs, train_labels = load_graphs(train_path)
val_graphs, val_labels = load_graphs(val_path)
print(f"Train: {len(train_graphs)}, Val: {len(val_graphs)}")

# 테스트할 파라미터
max_neigh_list = [5, 10, 20, 50, None]
h_list = [2, 3]  # h=1은 빠르게, h=2,3 위주로
top_k = 3000

results = []

for h in h_list:
    for max_n in max_neigh_list:
        X_train, vocab = build_feature_matrix(
            train_graphs, h=h, max_neigh=max_n, top_k=top_k
        )
        X_val, _ = build_feature_matrix(
            val_graphs, h=h, max_neigh=max_n, vocab=vocab, top_k=top_k
        )

        clf = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=42)
        clf.fit(X_train, train_labels)
        pred = clf.predict(X_val)
        acc = accuracy_score(val_labels, pred)

        results.append({
            "h": h,
            "max_neigh": str(max_n),
            "accuracy": round(acc, 4)
        })

        print(f"h={h} | max_neigh={str(max_n):>4} | acc={round(acc, 4)}")

# 결과 정리
print("\n" + "="*40)
print("최종 결과 요약")
print("="*40)
df_result = pd.DataFrame(results)
print(df_result.to_string(index=False))

# h별 최적 max_neigh
print("\n[h별 최적 max_neigh]")
for h in h_list:
    best = df_result[df_result["h"] == h].sort_values("accuracy", ascending=False).iloc[0]
    print(f"h={h} → max_neigh={best['max_neigh']}, acc={best['accuracy']}")