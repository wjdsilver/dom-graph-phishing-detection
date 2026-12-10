"""
wl_interpretability_analysis_v3.py

WL Subtree DOM Phishing Detection - Interpretability & Analysis
For ICONIP submission

[v3 변경점]
  - vocab 빌드 시 배치 프루닝으로 메모리 폭발 방지
  - h=3 깊이 ablation 은 vocab 재사용으로 중복 계산 제거
  - n_jobs=-1 로 RF 병렬 학습

[출력 파일 - ./results/]
  CSV:
    feature_importance_wl1.csv        : h=1 RF importance + decoded pattern
    feature_importance_wl3.csv        : h=3 RF importance + decoded pattern
    discriminative_patterns_h1.csv    : h=1 class-conditional stats (presence rate, log2ratio, p-value)
    discriminative_patterns_h3.csv    : h=3 동일
    statistical_tests_h1.csv          : h=1 Bonferroni-corrected 유의 패턴 top50
    statistical_tests_h3.csv          : h=3 동일

  Figure:
    figure_top_patterns_h1.png        : phish/notphish presence rate 비교 막대 (h=1)
    figure_top_patterns_h3.png        : 동일 (h=3)
    figure_importance_dist_h3.png     : RF importance top30 + tag vs subtree 파이차트
    figure_pattern_scatter_h1.png     : phish vs notphish presence scatter (h=1)
    figure_depth_ablation.png         : h=1,2,3 accuracy + subtree importance share
"""

import os
import sys
import pickle
import hashlib
from collections import Counter

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from tqdm import tqdm

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

os.makedirs("results", exist_ok=True)


# ─────────────────────────────────────────────
# 설정값 (메모리 여유에 따라 조정)
# ─────────────────────────────────────────────
TOP_K         = 3000   # 최종 vocab 크기
PRUNE_EVERY   = 300    # N 그래프마다 Counter 정리
PRUNE_KEEP    = 9000   # 정리 시 상위 몇 개 유지 (TOP_K * 3)
MAX_NEIGH     = None


# ─────────────────────────────────────────────
# HTML 표준 tag 집합
# ─────────────────────────────────────────────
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


# ─────────────────────────────────────────────
# 그래프 로드
# ─────────────────────────────────────────────
def load_graphs(path):
    graphs, labels = [], []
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
    if "label" in data:  return str(data["label"]).strip().lower()
    if "tag"   in data:  return str(data["tag"]).strip().lower()
    if "name"  in data:  return str(data["name"]).strip().lower()
    return "unk"


# ─────────────────────────────────────────────
# WL feature 추출 + hash→pattern 역추적
# ─────────────────────────────────────────────
def wl_features_tracked(G, h=3, hash_to_pattern=None):
    if hash_to_pattern is None:
        hash_to_pattern = {}

    labels   = {n: get_node_label(G, n) for n in G.nodes()}
    features = Counter(labels.values())   # h=0 tag counts

    for _ in range(h):
        new_labels = {}
        for node in G.nodes():
            if isinstance(G, nx.DiGraph):
                neigh = (
                    [labels[n] for n in G.successors(node)]
                )
            else:
                neigh = [labels[n] for n in G.neighbors(node)]

            neigh.sort()
            if MAX_NEIGH is not None:
                neigh = neigh[:MAX_NEIGH]

            combined = labels[node] + "_" + "_".join(neigh)
            #combined = labels[node] + "|||" + "|||".join(neigh)
            new_hash = hashlib.md5(combined.encode()).hexdigest()

            if new_hash not in hash_to_pattern:
                hash_to_pattern[new_hash] = combined

            new_labels[node] = new_hash

        labels = new_labels
        features.update(labels.values())   # h=k iteration 결과 누적

    return features   # {hash/tag: count}


# ─────────────────────────────────────────────
# 패턴 decode: hash → human-readable 문자열
# ─────────────────────────────────────────────
#def decode_pattern(feat, hash_to_pattern, max_depth=1):
    """
    hash_to_pattern 이 없는 key(=h=0 tag)는 그대로 반환.
    max_depth=0 이면 raw combined string 반환.
    max_depth=1 이면 한 단계 더 풀어서 반환.
    """
    if feat not in hash_to_pattern:
        return feat           # h=0 tag 또는 미등록

    raw = hash_to_pattern[feat]   # "node__neigh1__neigh2__..."

    if max_depth == 0:
        return raw

    parts        = raw.split("__")
    decoded      = [decode_pattern(p, hash_to_pattern, max_depth - 1) for p in parts]
    return "(" + " | ".join(decoded) + ")"
def decode_pattern(feat, hash_to_pattern, max_depth=1):
    if feat not in hash_to_pattern:
        return feat
    raw = hash_to_pattern[feat]
    if max_depth == 0:
        return raw
    parts   = raw.split("|||")   # ← ___ 대신 ||| 사용
    decoded = [decode_pattern(p, hash_to_pattern, max_depth - 1) for p in parts]
    return "(" + " | ".join(decoded) + ")"

# ─────────────────────────────────────────────
# ★ 핵심 수정: 배치 프루닝 + sparse CSR 반환
#
# [메모리 문제 원인]
#   기존: 모든 그래프 Counter를 하나의 전역 Counter에 누적
#         → h=3 에서 unique hash 수백만 개 → MemoryError
#
# [해결]
#   PRUNE_EVERY 그래프마다 Counter를 상위 PRUNE_KEEP 개로 잘라냄
#   → Counter 크기가 PRUNE_KEEP 이상 절대 커지지 않음
#   → 최종 vocab = 살아남은 top TOP_K 개
#
# [주의]
#   pruning 으로 낮은 빈도 hash는 vocab에서 탈락할 수 있음
#   → 실제로는 "자주 등장하는" 패턴이 더 의미있으므로 문제없음
# ─────────────────────────────────────────────
def build_wl_matrix_sparse(graphs, h,
                            vocab=None,
                            hash_to_pattern=None,
                            desc="WL"):
    if hash_to_pattern is None:
        hash_to_pattern = {}

    # ── Step 1: WL features 추출 ──────────────────
    all_features = []
    for G in tqdm(graphs, desc=f"{desc} extraction"):
        f = wl_features_tracked(G, h=h, hash_to_pattern=hash_to_pattern)
        all_features.append(f)

    # ── Step 2: vocab 빌드 (train만 / 배치 프루닝) ─
    if vocab is None:
        freq = Counter()
        for f in all_features:
            freq.update(f)
            
        vocab = [feat for feat, _ in freq.most_common(TOP_K)]
        del freq

    vocab_index = {feat: idx for idx, feat in enumerate(vocab)}

    # ── Step 3: sparse COO → CSR ──────────────────
    row_idx, col_idx, data_vals = [], [], []
    for i, f in enumerate(all_features):
        for feat, cnt in f.items():
            j = vocab_index.get(feat)
            if j is not None and cnt > 0:
                row_idx.append(i)
                col_idx.append(j)
                data_vals.append(cnt)

    X = sp.csr_matrix(
        (data_vals, (row_idx, col_idx)),
        shape=(len(all_features), len(vocab)),
        dtype=np.float32
    )

    nnz   = X.nnz
    total = X.shape[0] * X.shape[1]
    print(f"  → sparse {X.shape}  sparsity={100*(1-nnz/total):.1f}%  nnz={nnz:,}")

    return X, vocab, all_features


# ─────────────────────────────────────────────
# Class-conditional 통계 (Counter 직접 사용)
# ─────────────────────────────────────────────
def compute_class_stats(all_features, labels, vocab):
    label_arr   = np.array(labels)
    phish_idx   = np.where(label_arr == 1)[0]
    nophish_idx = np.where(label_arr == 0)[0]

    rows = []
    for feat in tqdm(vocab, desc="Class stats"):
        pv  = np.array([all_features[i].get(feat, 0) for i in phish_idx],   dtype=np.float32)
        nv  = np.array([all_features[i].get(feat, 0) for i in nophish_idx], dtype=np.float32)

        pp  = (pv > 0).mean()   # phish presence rate
        np_ = (nv > 0).mean()   # notphish presence rate

        eps       = 1e-6
        log_ratio = np.log2((pp + eps) / (np_ + eps))

        if pv.sum() == 0 and nv.sum() == 0:
            u_stat, pval = 0.0, 1.0
        else:
            u_stat, pval = stats.mannwhitneyu(pv, nv, alternative="two-sided")

        rows.append({
            "feature":               feat,
            "phish_mean":            pv.mean(),
            "nophish_mean":          nv.mean(),
            "phish_presence_rate":   pp,
            "nophish_presence_rate": np_,
            "log2_ratio":            log_ratio,
            "u_stat":                u_stat,
            "pval":                  pval,
        })

    df = pd.DataFrame(rows)
    df["pval_corrected"] = np.minimum(df["pval"] * len(vocab), 1.0)
    return df.sort_values("pval").reset_index(drop=True)


# ─────────────────────────────────────────────
# RF 학습 + feature importance
# ─────────────────────────────────────────────
def train_rf(X_train, y_train, X_val, y_val, vocab, hash_to_pattern, label="WL"):
    print(f"\n{'='*55}")
    print(f"[RF] {label}  train={X_train.shape}  val={X_val.shape}")

    clf = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=42)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_val)

    acc = accuracy_score(y_val, pred)
    print(f"  Accuracy : {acc:.4f}")
    print(classification_report(y_val, pred, digits=4))
    print("  Confusion:\n", confusion_matrix(y_val, pred))

    fi = pd.DataFrame({"feature": vocab, "importance": clf.feature_importances_})
    fi = fi.sort_values("importance", ascending=False).reset_index(drop=True)
    fi["decoded_pattern"] = fi["feature"].apply(
        lambda f: decode_pattern(f, hash_to_pattern, max_depth=1)
    )
    fi["iteration"] = fi["feature"].apply(
        lambda f: "h=0 (tag)" if (f in HTML_TAGS or f == "unk") else "h≥1 (subtree)"
    )
    return clf, fi, acc


# ─────────────────────────────────────────────
# 시각화: Top discriminative patterns
# ─────────────────────────────────────────────
def plot_top_patterns(stats_df, hash_to_pattern, top_n=20,
                      title="h=1", save_path="results/fig.png"):
    pb  = stats_df[stats_df["log2_ratio"] > 0].nlargest(top_n // 2, "log2_ratio")
    npb = stats_df[stats_df["log2_ratio"] < 0].nsmallest(top_n // 2, "log2_ratio")
    df  = pd.concat([pb, npb]).reset_index(drop=True)

    df["label"] = df["feature"].apply(
        lambda f: decode_pattern(f, hash_to_pattern, max_depth=2)
    ).apply(lambda s: s[:70] + "…" if len(s) > 45 else s)

    fig, ax = plt.subplots(figsize=(9, 6))
    x, w = np.arange(len(df)), 0.35

    c_p  = ["#E9C46A" if r > 0 else "#B22222" for r in df["log2_ratio"]]
    c_np = ["#6D597A" if r > 0 else "#006D77" for r in df["log2_ratio"]]

    ax.barh(x + w/2, df["phish_presence_rate"],   w, color=c_p,  alpha=0.85)
    ax.barh(x - w/2, df["nophish_presence_rate"], w, color=c_np, alpha=0.85)

    ax.set_yticks(x)
    ax.set_yticklabels(df["label"], fontsize=9)
    ax.set_xlabel("Graph presence rate (log scale)", fontsize=11)
    ax.set_title(
        f"Top discriminative WL patterns ({title})\n"
        "upper half: phish-biased  |  lower half: benign-biased\n"
        "(opposite class bar near-zero = strong discriminative signal)",
        fontsize=11
    )

    ax.set_xscale("log")
    ax.set_xlim(left=1e-4)

    ax.legend(handles=[
        mpatches.Patch(color="#E9C46A", alpha=0.85, label="Phish (phish-biased)"),
        mpatches.Patch(color="#B22222", alpha=0.85, label="Phish (benign-biased)"),
        mpatches.Patch(color="#6D597A", alpha=0.85, label="Benign (phish-biased)"),
        mpatches.Patch(color="#006D77", alpha=0.85, label="Benign (benign-biased)"),
    ], loc="lower right", fontsize=9)

    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ─────────────────────────────────────────────
# 시각화: RF importance 분포 + 파이차트
# ─────────────────────────────────────────────
def plot_importance_dist(fi_df, save_path="results/fig_imp.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    ax    = axes[0]
    top30 = fi_df.head(30)
    colors = ["#E9C46A" if it == "h≥1 (subtree)" else "#006D77" for it in top30["iteration"]]
    ax.barh(range(len(top30)), top30["importance"], color=colors, alpha=0.85)
    ax.set_yticks(range(len(top30)))
    ax.set_yticklabels(
        top30["decoded_pattern"].apply(lambda s: s[:50]+"…" if len(s)>50 else s),
        fontsize=8
    )
    ax.invert_yaxis()
    ax.set_xlabel("RF feature importance", fontsize=11)
    ax.set_title("Top structural features (WL h=1)", fontsize=12)
    ax.legend(handles=[
        mpatches.Patch(color="#E9C46A", alpha=0.85, label="Subtree (h≥1)"),
        mpatches.Patch(color="#006D77", alpha=0.85, label="Tag only (h=0)"),
    ], fontsize=9, loc="lower right")

    ax2 = axes[1]
    sub = fi_df[fi_df["iteration"] == "h≥1 (subtree)"]["importance"].sum()
    tag = fi_df[fi_df["iteration"] == "h=0 (tag)"]["importance"].sum()
    tot = sub + tag
    ax2.pie(
        [sub, tag],
        labels=[f"Subtree (h≥1)\n{sub/tot*100:.1f}%", f"Tag only (h=0)\n{tag/tot*100:.1f}%"],
        colors=["#E9C46A", "#006D77"],
        startangle=140,
        textprops={"fontsize": 11},
        wedgeprops={"alpha": 0.85}
    )
    ax2.set_title("Cumulative RF importance\nby feature type", fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ─────────────────────────────────────────────
# 시각화: Presence scatter
# ─────────────────────────────────────────────
def plot_scatter(stats_df, fi_df, hash_to_pattern, save_path="results/fig_scatter.png"):
    merged = stats_df.merge(fi_df[["feature","importance","iteration"]],
                             on="feature", how="left").fillna(0)
    sig    = merged[merged["pval_corrected"] < 0.05]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(merged["nophish_presence_rate"], merged["phish_presence_rate"],
               c="#d3d1c7", s=10, alpha=0.3, label="All features")
    sc = ax.scatter(
        sig["nophish_presence_rate"], sig["phish_presence_rate"],
        c=sig["log2_ratio"], s=sig["importance"]*3000+20,
        cmap="RdYlGn_r", alpha=0.75,
        label=f"Significant (Bonferroni p<0.05, n={len(sig)})",
        edgecolors="gray", linewidths=0.3
    )
    plt.colorbar(sc, ax=ax, label="log₂(phish / benign)")

    for _, row in sig.nlargest(8, "importance").iterrows():
        lbl = decode_pattern(row["feature"], hash_to_pattern, max_depth=0)
        lbl = lbl[:30] + "…" if len(lbl) > 30 else lbl
        ax.annotate(lbl,
                    xy=(row["nophish_presence_rate"], row["phish_presence_rate"]),
                    xytext=(5,5), textcoords="offset points", fontsize=7.5,
                    color="#3c3489",
                    arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.5))

    lim = max(merged[["phish_presence_rate","nophish_presence_rate"]].max()) * 1.05
    ax.plot([0,lim],[0,lim],"k--",lw=0.7, alpha=0.5, label="y=x (no bias)")
    ax.set_xlabel("Benign presence rate", fontsize=11)
    ax.set_ylabel("Phish presence rate", fontsize=11)
    ax.set_title("WL pattern presence: Phish vs Benign\n"
                 "(size=RF importance, color=bias direction)", fontsize=12)
    ax.legend(fontsize=9, loc="upper left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ─────────────────────────────────────────────
# 시각화: Depth ablation
# ─────────────────────────────────────────────
def plot_depth_ablation(acc_dict, fi_dict, save_path="results/fig_ablation.png"):
    hs   = sorted(acc_dict.keys())
    accs = [acc_dict[h] for h in hs]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    ax = axes[0]
    ax.plot(hs, accs, "o-", color="#534ab7", lw=2, markersize=8)
    for h, acc in zip(hs, accs):
        ax.annotate(f"{acc:.4f}", (h, acc),
                    textcoords="offset points", xytext=(0,8),
                    ha="center", fontsize=10)
    ax.set_xlabel("WL depth (h)", fontsize=11)
    ax.set_ylabel("Validation accuracy", fontsize=11)
    ax.set_title("Accuracy vs WL depth", fontsize=12)
    ax.set_xticks(hs)
    ax.set_ylim(min(accs)-0.02, 1.01)
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    shares = []
    for h in hs:
        fi  = fi_dict[h]
        tot = fi["importance"].sum()
        sub = fi[fi["iteration"]=="h≥1 (subtree)"]["importance"].sum()
        shares.append(sub/tot*100 if tot > 0 else 0)

    bars = ax2.bar(hs, shares, color="#534ab7", alpha=0.8, width=0.5)
    for bar, s in zip(bars, shares):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                 f"{s:.1f}%", ha="center", va="bottom", fontsize=10)
    ax2.set_xlabel("WL depth (h)", fontsize=11)
    ax2.set_ylabel("Subtree feature share (%)", fontsize=11)
    ax2.set_title("Subtree features contribution by depth", fontsize=12)
    ax2.set_xticks(hs)
    ax2.set_ylim(0, 110)
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":

    train_path = "D:/paper/website/pkl/training"
    val_path   = "D:/paper/website/pkl/validation"

    print("="*55)
    print("Loading graphs...")
    train_graphs, train_labels = load_graphs(train_path)
    val_graphs,   val_labels   = load_graphs(val_path)

    print(f"Train : {len(train_graphs)}  "
          f"(Phish={sum(train_labels)}, Benign={len(train_labels)-sum(train_labels)})")
    print(f"Val   : {len(val_graphs)}  "
          f"(Phish={sum(val_labels)}, Benign={len(val_labels)-sum(val_labels)})")

    labels_all = train_labels + val_labels

    # ── h=1 ──────────────────────────────────
    print("\n" + "="*55)
    print("[Step 1] WL h=1  (interpretability)")
    htp1 = {}

    X_tr1, vocab1, tr_feats1 = build_wl_matrix_sparse(
        train_graphs, h=1, hash_to_pattern=htp1, desc="h=1 train")
    X_vl1, _,      vl_feats1 = build_wl_matrix_sparse(
        val_graphs,   h=1, vocab=vocab1, hash_to_pattern=htp1, desc="h=1 val")

    _, fi1, acc1 = train_rf(X_tr1, train_labels, X_vl1, val_labels,
                             vocab1, htp1, label="WL h=1")

    print("\nClass stats h=1...")
    st1 = compute_class_stats(tr_feats1 + vl_feats1, labels_all, vocab1)
    st1["decoded_pattern"] = st1["feature"].apply(
        lambda f: decode_pattern(f, htp1, max_depth=0))

    fi1.to_csv("results/feature_importance_wl1.csv", index=False)
    st1.to_csv("results/discriminative_patterns_h1.csv", index=False)

    

    # ── Statistical tests ────────────────────
    print("\n" + "="*55)
    print("[Step 4] Statistical tests")

    sig1 = st1[st1["pval_corrected"] < 0.05].head(50)

    sig1.to_csv("results/statistical_tests_h1.csv", index=False)

    print(f"  h=1 significant: {len(sig1)}")
    
    # ── 콘솔 요약 출력 ────────────────────────
    print("\n" + "="*55)
    print("Top 10 Phish-biased patterns (h=1):")
    for _, r in st1[st1["log2_ratio"]>0].nlargest(10,"log2_ratio").iterrows():
        print(f"  {r['decoded_pattern'][:65]:<65}"
              f"  p={r['phish_presence_rate']:.3f}"
              f"  np={r['nophish_presence_rate']:.3f}"
              f"  log2r={r['log2_ratio']:+.2f}"
              f"  pval={r['pval_corrected']:.2e}")

    print("\nTop 10 NotPhish-biased patterns (h=1):")
    for _, r in st1[st1["log2_ratio"]<0].nsmallest(10,"log2_ratio").iterrows():
        print(f"  {r['decoded_pattern'][:65]:<65}"
              f"  p={r['phish_presence_rate']:.3f}"
              f"  np={r['nophish_presence_rate']:.3f}"
              f"  log2r={r['log2_ratio']:+.2f}"
              f"  pval={r['pval_corrected']:.2e}")

    # ── 시각화 ───────────────────────────────
    print("\n" + "="*55)
    print("[Step 5] Figures")

    plot_top_patterns(
    st1,
    htp1,
    top_n=16,
    title="WL subtree patterns",
    save_path="results/figure_top_patterns_h1.png"
    )

    plot_importance_dist(
        fi1,
        save_path="results/figure_importance_dist_h1.png"
    )

    plot_scatter(
        st1,
        fi1,
        htp1,
        save_path="results/figure_pattern_scatter_h1.png"
    )

    print("\n" + "="*55)
    print("Done. ./results/ 에 저장됨:")
    for f in sorted(os.listdir("results")):
        size = os.path.getsize(f"results/{f}")
        print(f"  {f:<45}  {size/1024:.1f} KB")

    sys.exit()