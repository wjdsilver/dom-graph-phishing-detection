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
from sklearn.metrics import recall_score, precision_score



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

    # ---------------------------------
    # 설명
    # ---------------------------------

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


    # ---------------------------------
    # DOM Stat
    # ---------------------------------

    if mode == "domstat":

        all_features = []

        for G in tqdm(graphs, desc=desc):

            f = dom_stat_features(G)

            all_features.append(f)

        df = pd.DataFrame(
            all_features,
            dtype="float32"
        )

        del all_features

        import gc
        gc.collect()

        return df, list(df.columns)


    # ---------------------------------
    # vocabulary 생성
    # ---------------------------------

    if vocab is None:

        feature_count = Counter()

        for G in tqdm(
            graphs,
            desc=f"Building vocabulary ({mode})"
        ):

            if mode == "wl":

                f = wl_features(
                    G,
                    h=h,
                    max_neigh=max_neigh
                )

            elif mode == "tag":

                f = tag_count_features(G)

            elif mode == "semantic":

                f = semantic_count_features(
                    G,
                    semantic_label_set
                )

            feature_count.update(f)

            # 바로 삭제
            del f

        vocab = [
            f
            for f, _
            in feature_count.most_common(top_k)
        ]

        del feature_count

        import gc
        gc.collect()


    # ---------------------------------
    # feature matrix 생성
    # ---------------------------------

    rows = []

    for G in tqdm(
        graphs,
        desc=desc
    ):

        if mode == "wl":

            f = wl_features(
                G,
                h=h,
                max_neigh=max_neigh
            )

        elif mode == "tag":

            f = tag_count_features(G)

        elif mode == "semantic":

            f = semantic_count_features(
                G,
                semantic_label_set
            )


        row = [
            f.get(v, 0)
            for v in vocab
        ]

        rows.append(row)

        del f


    # ---------------------------------
    # DataFrame
    # ---------------------------------

    df = pd.DataFrame(
        rows,
        columns=vocab,
        dtype="float32"
    )

    del rows

    import gc
    gc.collect()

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
# =========================
# LLM 평가
# =========================

from sklearn.metrics import precision_score, recall_score

def load_llm_graphs(path):
    graphs = []
    filenames = []

    print("LLM path:", path)

    for root, dirs, files in os.walk(path):

        for file in files:

            if not file.lower().endswith(".pkl"):
                continue

            full_path = os.path.join(root, file)

            try:
                with open(full_path, "rb") as f:
                    G = pickle.load(f)

                # 너무 큰 그래프 제외
                if G.number_of_nodes() > 10000:
                    continue

                graphs.append(G)

                filenames.append(
                    os.path.relpath(full_path, path)
                )

            except Exception as e:
                print("Error:", full_path, e)

    print(f"Loaded graphs: {len(graphs)}")

    # LLM 데이터는 모두 Phish
    labels = [1] * len(graphs)

    return graphs, labels, filenames


# =========================
# 방법별 설정
# =========================

methods = {
    "Tag": {
        "mode": "tag",
        "vocab": vocab_tag,
        "h": None,
        "max_neigh": None
    },

    "Semantic": {
        "mode": "semantic",
        "vocab": vocab_sem,
        "h": None,
        "max_neigh": None
    },

    "DOM Stat": {
        "mode": "domstat",
        "vocab": vocab_stat,
        "h": None,
        "max_neigh": None
    },

    "WL h=1": {
        "mode": "wl",
        "vocab": vocab_wl1,
        "h": 1,
        "max_neigh": 5
    },

    "WL h=2": {
        "mode": "wl",
        "vocab": vocab_wl2,
        "h": 2,
        "max_neigh": 5
    },

    "WL h=3": {
        "mode": "wl",
        "vocab": vocab_wl3,
        "h": 3,
        "max_neigh": 5
    }
}


# =========================
# 각 방법별 classifier 학습
# =========================

classifiers = {}

print("\n" + "=" * 60)
print("Training classifiers for LLM evaluation")
print("=" * 60)

for method_name, config in methods.items():

    print(f"\nTraining: {method_name}")

    clf = RandomForestClassifier(
        n_estimators=200,
        n_jobs=1,
        random_state=42
    )

    # 이미 위에서 만든 training feature 사용
    if method_name == "Tag":
        X_train = X_train_tag

    elif method_name == "Semantic":
        X_train = X_train_sem

    elif method_name == "DOM Stat":
        X_train = X_train_stat

    elif method_name == "WL h=1":
        X_train = X_train_wl1

    elif method_name == "WL h=2":
        X_train = X_train_wl2

    elif method_name == "WL h=3":
        X_train = X_train_wl3

    clf.fit(X_train, train_labels)

    classifiers[method_name] = clf

    print(f"{method_name} training completed.")


# =========================
# Real NotPhish 준비
# =========================

real_notphish = [
    g for g, l in zip(val_graphs, val_labels)
    if l == 0
]

print("\nReal NotPhish samples:", len(real_notphish))


# =========================
# LLM 모델별 × 방법별 평가
# =========================

llm_root = "D:/paper/website/pkl/llm_phish"

print("\n" + "=" * 60)
print("Model-wise LLM Evaluation")
print("=" * 60)

results = []


for model_name in sorted(os.listdir(llm_root)):

    model_path = os.path.join(
        llm_root,
        model_name
    )

    # 폴더가 아니면 무시
    if not os.path.isdir(model_path):
        continue

    print("\n" + "=" * 60)
    print(f"LLM Model: {model_name}")
    print("=" * 60)

    # 해당 모델의 모든 pkl 로드
    llm_graphs, llm_labels, llm_filenames = load_llm_graphs(
        model_path
    )

    if len(llm_graphs) == 0:
        print("No LLM samples found.")
        continue

    print("LLM samples:", len(llm_graphs))


    # ==========================================
    # 6개 방법 각각 평가
    # ==========================================

    for method_name, config in methods.items():

        print("\n" + "-" * 50)
        print(f"Method: {method_name}")
        print("-" * 50)

        mode = config["mode"]
        vocab = config["vocab"]
        h = config["h"]
        max_neigh = config["max_neigh"]


        # =========================
        # LLM feature
        # =========================

        if mode == "domstat":

            X_llm, _ = build_feature_matrix(
                llm_graphs,
                mode="domstat"
            )

        elif mode == "semantic":

            X_llm, _ = build_feature_matrix(
                llm_graphs,
                mode="semantic",
                vocab=vocab,
                top_k=3000,
                semantic_label_set=semantic_label_set
            )

        elif mode == "tag":

            X_llm, _ = build_feature_matrix(
                llm_graphs,
                mode="tag",
                vocab=vocab,
                top_k=3000
            )

        elif mode == "wl":

            X_llm, _ = build_feature_matrix(
                llm_graphs,
                mode="wl",
                vocab=vocab,
                top_k=3000,
                h=h,
                max_neigh=max_neigh
            )


        y_llm = [1] * len(X_llm)


        # =========================
        # Real NotPhish feature
        # =========================

        if mode == "domstat":

            X_real, _ = build_feature_matrix(
                real_notphish,
                mode="domstat"
            )

        elif mode == "semantic":

            X_real, _ = build_feature_matrix(
                real_notphish,
                mode="semantic",
                vocab=vocab,
                top_k=3000,
                semantic_label_set=semantic_label_set
            )

        elif mode == "tag":

            X_real, _ = build_feature_matrix(
                real_notphish,
                mode="tag",
                vocab=vocab,
                top_k=3000
            )

        elif mode == "wl":

            X_real, _ = build_feature_matrix(
                real_notphish,
                mode="wl",
                vocab=vocab,
                top_k=3000,
                h=h,
                max_neigh=max_neigh
            )


        y_real = [0] * len(X_real)


        # =========================
        # LLM Phish + Real NotPhish
        # =========================

        X_test = pd.concat(
            [
                X_llm,
                X_real
            ],
            ignore_index=True
        )

        y_test = y_llm + y_real


        # =========================
        # 예측
        # =========================

        clf = classifiers[method_name]

        pred = clf.predict(X_test)


        # =========================
        # 성능 계산
        # =========================

        accuracy = accuracy_score(
            y_test,
            pred
        )

        precision = precision_score(
            y_test,
            pred,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            pred,
            zero_division=0
        )

        f1 = 2 * precision * recall / (
            precision + recall
        ) if (precision + recall) > 0 else 0


        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")


        # =========================
        # 결과 저장
        # =========================

        results.append({
            "model": model_name,
            "method": method_name,
            "llm_samples": len(llm_graphs),
            "real_notphish_samples": len(real_notphish),
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        })


# =========================
# 결과 CSV 저장
# =========================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "llm_all_methods_comparison.csv",
    index=False
)


# =========================
# 최종 결과
# =========================

print("\n" + "=" * 60)
print("Final LLM Results")
print("=" * 60)

print(results_df)


print(
    "\nSaved: llm_all_methods_comparison.csv"
)

print("\nProgram finished")
sys.exit()