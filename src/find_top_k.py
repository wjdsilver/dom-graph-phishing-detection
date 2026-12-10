import os
import pickle
import hashlib
from collections import Counter

import networkx as nx
from tqdm import tqdm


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
    return graphs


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


# -----------------------------
# 실행
# -----------------------------
train_path = "D:/paper/website/pkl/training"

print("Loading graphs...")
train_graphs = load_graphs(train_path)
print(f"Train graphs: {len(train_graphs)}")

# h별 패턴 수 및 커버리지 분석
for h in [1, 2, 3]:
    print(f"\n{'='*60}")
    print(f"h={h} 분석 중...")
    print(f"{'='*60}")

    total_counter = Counter()

    for G in tqdm(train_graphs, desc=f"WL h={h}"):
        f = wl_features(G, h=h, max_neigh=None)
        total_counter.update(f)

    print(f"총 unique 패턴 수: {len(total_counter):,}")

    # 빈도 분포
    freqs = sorted(total_counter.values(), reverse=True)
    for k in [1000, 3000, 5000, 8000, 10000, 15000]:
        if len(freqs) >= k:
            print(f"  {k}등 빈도: {freqs[k-1]:,}")
        else:
            print(f"  {k}등: 패턴 수 부족 (전체 {len(freqs):,}개)")

    # 누적 커버리지
    print(f"\n[누적 커버리지]")
    total_count = sum(total_counter.values())
    cumsum = 0
    for i, (pattern, freq) in enumerate(total_counter.most_common()):
        cumsum += freq
        coverage = cumsum / total_count
        if i+1 in [100,300,500, 1000, 3000, 5000, 8000, 10000, 15000,20000]:
            print(f"  top_{i+1}: {coverage:.1%} 커버")
        if coverage >= 0.999:
            print(f"  → 99.9% 커버에 필요한 top_k: {i+1:,}")
            break

print("\n분석 완료")