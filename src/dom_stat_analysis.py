"""
dom_stat_analysis.py  (v2 - streaming load, MemoryError 해결)

[변경점]
  - load_graphs() 로 전체 그래프를 메모리에 올리지 않음
  - iter_graphs() 제너레이터로 한 그래프씩 읽고 피처 추출 후 즉시 버림
  - DOM stat DataFrame 생성 후 그래프 객체는 메모리에 남지 않음

[출력 - ./results/]
  domstat_summary.csv
  figure_domstat_violin.png
  figure_domstat_violin_extra.png
  figure_domstat_scatter.png
  figure_baseline_compare.png
"""

import os
import sys
import pickle

import networkx as nx
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from tqdm import tqdm

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score

os.makedirs("results", exist_ok=True)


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
# ★ 핵심 수정: 제너레이터 기반 로드
#
# 기존: load_graphs() → 모든 그래프를 리스트에 저장 → MemoryError
# 수정: iter_graphs() → 하나씩 yield → 피처 추출 후 그래프 객체 소멸
# ─────────────────────────────────────────────
def iter_graphs(path):
    """
    path 아래 Phish/, NotPhish/ 폴더에서
    pkl 파일을 하나씩 읽어 (G, label) 을 yield.
    그래프 객체를 리스트에 쌓지 않으므로 메모리 사용량이 일정하게 유지됨.
    """
    for label_str in ["Phish", "NotPhish"]:
        label_val  = 1 if label_str == "Phish" else 0
        label_path = os.path.join(path, label_str)

        for file in sorted(os.listdir(label_path)):
            if not file.endswith(".pkl"):
                continue
            try:
                with open(os.path.join(label_path, file), "rb") as f:
                    G = pickle.load(f)
                if G.number_of_nodes() > 10000:
                    del G
                    continue
                yield G, label_val
                del G   # 피처 추출 후 즉시 해제
            except Exception as e:
                print(f"  [skip] {file}: {e}")
                continue


def count_graphs(path):
    """전체 그래프 수만 빠르게 세기 (tqdm 진행바용)"""
    total = 0
    for label_str in ["Phish", "NotPhish"]:
        label_path = os.path.join(path, label_str)
        for file in os.listdir(label_path):
            if file.endswith(".pkl"):
                total += 1
    return total


# ─────────────────────────────────────────────
# node label 읽기
# ─────────────────────────────────────────────
def get_node_label(G, n):
    data = G.nodes[n]
    if "label" in data:  return str(data["label"]).strip().lower()
    if "tag"   in data:  return str(data["tag"]).strip().lower()
    if "name"  in data:  return str(data["name"]).strip().lower()
    return "unk"


# ─────────────────────────────────────────────
# DOM 통계 지표 (베이스 코드 4개 + 추가 5개)
# ─────────────────────────────────────────────
def find_root(G):
    if isinstance(G, nx.DiGraph):
        roots = [n for n in G.nodes() if G.in_degree(n) == 0]
        if roots:
            return roots[0]
    nodes = list(G.nodes())
    return nodes[0] if nodes else None


def compute_max_depth(G):
    root = find_root(G)
    if root is None:
        return 0
    try:
        lengths = nx.single_source_shortest_path_length(G, root)
        return max(lengths.values()) if lengths else 0
    except Exception:
        return 0


def dom_stat_features(G):
    num_nodes = G.number_of_nodes()
    if num_nodes == 0:
        return {k: 0.0 for k in [
            "node_count","max_depth","avg_branching_factor","leaf_ratio",
            "html_tag_ratio","custom_tag_ratio","unique_tag_count",
            "form_count","input_count"
        ]}

    # ── 베이스 코드 4개 ──────────────────────────
    max_depth = compute_max_depth(G)

    if isinstance(G, nx.DiGraph):
        out_degrees = [G.out_degree(n) for n in G.nodes()]
    else:
        out_degrees = [G.degree(n) for n in G.nodes()]

    internal = [d for d in out_degrees if d > 0]
    leaf_count = sum(1 for d in out_degrees if d == 0)

    avg_branching_factor = sum(internal) / len(internal) if internal else 0.0
    leaf_ratio = leaf_count / num_nodes

    # ── 추가 5개 ─────────────────────────────────
    all_labels = [get_node_label(G, n) for n in G.nodes()]

    html_count   = sum(1 for l in all_labels if l in HTML_TAGS)
    custom_count = sum(1 for l in all_labels if l not in HTML_TAGS)

    return {
        "node_count":           num_nodes,
        "max_depth":            max_depth,
        "avg_branching_factor": avg_branching_factor,
        "leaf_ratio":           leaf_ratio,
        "html_tag_ratio":       html_count   / num_nodes,
        "custom_tag_ratio":     custom_count / num_nodes,
        "unique_tag_count":     len(set(all_labels)),
        "form_count":           sum(1 for l in all_labels if l == "form"),
        "input_count":          sum(1 for l in all_labels if l.startswith("input")),
    }


# ─────────────────────────────────────────────
# ★ 핵심: 스트리밍 방식으로 DataFrame 생성
#    그래프 객체를 리스트에 쌓지 않음
# ─────────────────────────────────────────────
def build_domstat_df(path, split_name="train"):
    total = count_graphs(path)
    rows  = []

    for G, label in tqdm(iter_graphs(path), total=total,
                         desc=f"DOM stat ({split_name})"):
        feat = dom_stat_features(G)
        feat["label"] = label
        feat["split"] = split_name
        rows.append(feat)
        # G는 이 시점에서 참조 없어지므로 GC가 수거

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# 통계 검정 + 요약 테이블
# ─────────────────────────────────────────────
FEATURES = [
    "node_count","max_depth","avg_branching_factor","leaf_ratio",
    "html_tag_ratio","custom_tag_ratio","unique_tag_count",
    "form_count","input_count",
]

FEATURE_LABELS = {
    "node_count":           "Node count",
    "max_depth":            "Max depth",
    "avg_branching_factor": "Avg branching factor",
    "leaf_ratio":           "Leaf ratio",
    "html_tag_ratio":       "HTML tag ratio",
    "custom_tag_ratio":     "Custom tag ratio",
    "unique_tag_count":     "Unique tag count",
    "form_count":           "Form count",
    "input_count":          "Input count",
}


def compute_summary(df):
    phish   = df[df["label"] == 1]
    nophish = df[df["label"] == 0]
    rows = []
    for feat in FEATURES:
        pv = phish[feat].values
        nv = nophish[feat].values
        u_stat, pval = stats.mannwhitneyu(pv, nv, alternative="two-sided")
        n1, n2 = len(pv), len(nv)
        r = 1 - (2 * u_stat) / (n1 * n2)   # rank-biserial effect size
        rows.append({
            "feature":        FEATURE_LABELS[feat],
            "phish_mean":     pv.mean(),
            "phish_std":      pv.std(),
            "phish_median":   np.median(pv),
            "nophish_mean":   nv.mean(),
            "nophish_std":    nv.std(),
            "nophish_median": np.median(nv),
            "u_stat":         u_stat,
            "pval":           pval,
            "effect_r":       r,
        })
    df_s = pd.DataFrame(rows)
    df_s["pval_corrected"] = np.minimum(df_s["pval"] * len(FEATURES), 1.0)
    return df_s


# ─────────────────────────────────────────────
# RF 분류
# ─────────────────────────────────────────────
def run_rf(name, X_train, y_train, X_val, y_val):
    print(f"\n{'='*55}")
    print(name)
    print(f"  Train: {X_train.shape}  Val: {X_val.shape}")
    clf = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=42)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_val)

    acc    = accuracy_score(y_val, pred)
    recall = recall_score(y_val, pred)        # 피싱 기준 recall
    f1     = f1_score(y_val, pred)            # 피싱 기준 f1

    print(f"  Accuracy: {acc:.4f}  Recall(Phish): {recall:.4f}  F1(Phish): {f1:.4f}")
    print(classification_report(y_val, pred, digits=4))
    print("  Confusion matrix:\n", confusion_matrix(y_val, pred))
    return acc, recall, f1   # ← 세 개 반환


# ─────────────────────────────────────────────
# 시각화 1: Violin (핵심 4개 지표)
# ─────────────────────────────────────────────
def plot_violin(df_all, save_path="results/figure_domstat_violin.png"):
    core = ["node_count","max_depth","avg_branching_factor","leaf_ratio"]
    phish   = df_all[df_all["label"] == 1]
    nophish = df_all[df_all["label"] == 0]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for i, feat in enumerate(core):
        ax  = axes[i]
        pv  = phish[feat].values
        nv  = nophish[feat].values
        clip_val = np.percentile(np.concatenate([pv, nv]), 99)
        pvc = np.clip(pv, 0, clip_val)
        nvc = np.clip(nv, 0, clip_val)

        vp = ax.violinplot([pvc, nvc], positions=[1, 2],
                           showmedians=True, showextrema=False, widths=0.6)
        for body, color in zip(vp["bodies"], ["#d85a30","#1d9e75"]):
            body.set_facecolor(color); body.set_alpha(0.65); body.set_edgecolor("none")
        vp["cmedians"].set_color("black"); vp["cmedians"].set_linewidth(1.5)

        # strip (샘플링)
        np.random.seed(42)
        n_show = min(500, len(pv))
        ip = np.random.choice(len(pv), n_show, replace=False)
        in_ = np.random.choice(len(nv), n_show, replace=False)
        ax.scatter(np.random.normal(1,0.06,n_show), pvc[ip],
                   color="#d85a30", alpha=0.15, s=4, zorder=2)
        ax.scatter(np.random.normal(2,0.06,n_show), nvc[in_],
                   color="#1d9e75", alpha=0.15, s=4, zorder=2)

        # 중앙값 텍스트
        offset = max(clip_val * 0.02, 0.001)
        ax.text(1, np.median(pvc)+offset,
                f"med={np.median(pv):.1f}", ha="center", fontsize=8, color="#a03010")
        ax.text(2, np.median(nvc)+offset,
                f"med={np.median(nv):.1f}", ha="center", fontsize=8, color="#0a6e56")

        _, pval = stats.mannwhitneyu(pv, nv, alternative="two-sided")
        pc = min(pval * len(core), 1.0)
        sig = "***" if pc<0.001 else ("**" if pc<0.01 else ("*" if pc<0.05 else "ns"))
        ax.set_title(f"{FEATURE_LABELS[feat]}  (p={pc:.2e} {sig})", fontsize=11)
        ax.set_xticks([1,2]); ax.set_xticklabels(["Phish","NotPhish"], fontsize=11)
        ax.set_ylabel("Value", fontsize=10); ax.grid(True, alpha=0.25, axis="y")

    fig.legend(handles=[
        mpatches.Patch(color="#d85a30", alpha=0.7, label="Phish"),
        mpatches.Patch(color="#1d9e75", alpha=0.7, label="NotPhish"),
    ], loc="upper right", fontsize=11)
    fig.suptitle("DOM structural feature distributions: Phish vs NotPhish\n"
                 "(violin=distribution, dot=samples, line=median)", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ─────────────────────────────────────────────
# 시각화 2: Scatter (클래스 overlap 시각화)
# ─────────────────────────────────────────────
def plot_scatter(df_all, save_path="results/figure_domstat_scatter.png"):
    phish   = df_all[df_all["label"] == 1]
    nophish = df_all[df_all["label"] == 0]
    xmax = np.percentile(df_all["node_count"].values, 98)
    ymax = np.percentile(df_all["max_depth"].values,  98)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    ax.scatter(np.clip(nophish["node_count"],0,xmax),
               np.clip(nophish["max_depth"],0,ymax),
               c="#1d9e75", alpha=0.25, s=8, label="NotPhish")
    ax.scatter(np.clip(phish["node_count"],0,xmax),
               np.clip(phish["max_depth"],0,ymax),
               c="#d85a30", alpha=0.25, s=8, label="Phish")
    ax.set_xlabel("Node count (clipped 98th pct)", fontsize=11)
    ax.set_ylabel("Max depth (clipped 98th pct)", fontsize=11)
    ax.set_title("Node count vs Max depth\n(overlap → DOM stat 분리 한계)", fontsize=12)
    ax.legend(fontsize=10); ax.grid(True, alpha=0.2)

    ax2 = axes[1]
    ax2.scatter(nophish["avg_branching_factor"], nophish["leaf_ratio"],
                c="#1d9e75", alpha=0.25, s=8, label="NotPhish")
    ax2.scatter(phish["avg_branching_factor"], phish["leaf_ratio"],
                c="#d85a30", alpha=0.25, s=8, label="Phish")
    ax2.set_xlabel("Avg branching factor", fontsize=11)
    ax2.set_ylabel("Leaf ratio", fontsize=11)
    ax2.set_title("Branching factor vs Leaf ratio\n(overlap → DOM stat 분리 한계)", fontsize=12)
    ax2.legend(fontsize=10); ax2.grid(True, alpha=0.2)

    fig.suptitle("DOM statistical features: Phish vs NotPhish scatter\n"
                 "Large overlap shows why structural context (WL) is needed",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ─────────────────────────────────────────────
# 시각화 3: Baseline accuracy 비교
# ─────────────────────────────────────────────
def plot_baseline_compare(acc_dict, save_path="results/figure_baseline_compare.png"):
    baseline_names = ["Tag Count","Semantic Count","DOM Stat (4feat)","DOM Stat (9feat)"]
    names  = list(acc_dict.keys())
    values = [acc_dict[n] for n in names]
    colors = ["#888780" if n in baseline_names else "#534ab7" for n in names]

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(names, values, color=colors, alpha=0.85, width=0.55, edgecolor="white")

    for bar, val in zip(bars, values):
        if val > 0:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # baseline / proposed 구분선
    n_base = sum(1 for n in names if n in baseline_names)
    ax.axvline(x=n_base-0.5, color="black", lw=1, ls="--", alpha=0.4)
    ax.text(n_base/2 - 0.5, min(v for v in values if v>0) - 0.015,
            "← Baselines", ha="center", fontsize=10, color="#555")
    ax.text(n_base + (len(names)-n_base)/2 - 0.5,
            min(v for v in values if v>0) - 0.015,
            "WL (proposed) →", ha="center", fontsize=10, color="#534ab7")

    valid_vals = [v for v in values if v > 0]
    ax.set_ylim(max(0, min(valid_vals)-0.06), min(1.0, max(valid_vals)+0.03))
    ax.set_ylabel("Validation Accuracy", fontsize=12)
    ax.set_title("Classification accuracy by feature type\n"
                 "DOM Statistical baselines vs WL Subtree", fontsize=13)
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(True, alpha=0.25, axis="y")
    ax.legend(handles=[
        mpatches.Patch(color="#888780", alpha=0.85, label="Baseline"),
        mpatches.Patch(color="#534ab7", alpha=0.85, label="Proposed (WL)"),
    ], fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ─────────────────────────────────────────────
# 시각화 4: 추가 5개 지표 violin
# ─────────────────────────────────────────────
def plot_violin_extra(df_all, save_path="results/figure_domstat_violin_extra.png"):
    extra = ["html_tag_ratio","custom_tag_ratio","unique_tag_count","form_count","input_count"]
    phish   = df_all[df_all["label"] == 1]
    nophish = df_all[df_all["label"] == 0]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for i, feat in enumerate(extra):
        ax = axes[i]
        pv = phish[feat].values
        nv = nophish[feat].values
        clip_val = np.percentile(np.concatenate([pv, nv]), 99)
        pvc = np.clip(pv, 0, clip_val)
        nvc = np.clip(nv, 0, clip_val)

        vp = ax.violinplot([pvc, nvc], positions=[1,2],
                           showmedians=True, showextrema=False, widths=0.6)
        for body, color in zip(vp["bodies"], ["#d85a30","#1d9e75"]):
            body.set_facecolor(color); body.set_alpha(0.65); body.set_edgecolor("none")
        vp["cmedians"].set_color("black"); vp["cmedians"].set_linewidth(1.5)

        _, pval = stats.mannwhitneyu(pv, nv, alternative="two-sided")
        pc  = min(pval * len(extra), 1.0)
        sig = "***" if pc<0.001 else ("**" if pc<0.01 else ("*" if pc<0.05 else "ns"))

        offset = max(clip_val * 0.02, 0.001)
        ax.text(1, np.median(pvc)+offset,
                f"med={np.median(pv):.2f}", ha="center", fontsize=8, color="#a03010")
        ax.text(2, np.median(nvc)+offset,
                f"med={np.median(nv):.2f}", ha="center", fontsize=8, color="#0a6e56")

        ax.set_title(f"{FEATURE_LABELS[feat]}  ({sig})", fontsize=11)
        ax.set_xticks([1,2]); ax.set_xticklabels(["Phish","NotPhish"], fontsize=11)
        ax.set_ylabel("Value", fontsize=10); ax.grid(True, alpha=0.25, axis="y")

    axes[-1].set_visible(False)
    fig.legend(handles=[
        mpatches.Patch(color="#d85a30", alpha=0.7, label="Phish"),
        mpatches.Patch(color="#1d9e75", alpha=0.7, label="NotPhish"),
    ], loc="lower right", fontsize=11)
    fig.suptitle("Extended DOM features: Phish vs NotPhish", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":

    train_path = "D:/paper/website/pkl/training"
    val_path   = "D:/paper/website/pkl/validation"

    # ── Step 1: 스트리밍 방식으로 DOM stat DataFrame 생성 ──
    print("="*55)
    print("[Step 1] Extracting DOM stat features (streaming)...")
    df_train = build_domstat_df(train_path, "train")
    df_val   = build_domstat_df(val_path,   "val")
    df_all   = pd.concat([df_train, df_val], ignore_index=True)

    train_labels = df_train["label"].tolist()
    val_labels   = df_val["label"].tolist()

    print(f"\n  Train: {len(df_train)}  "
          f"(Phish={sum(train_labels)}, NotPhish={len(train_labels)-sum(train_labels)})")
    print(f"  Val  : {len(df_val)}  "
          f"(Phish={sum(val_labels)}, NotPhish={len(val_labels)-sum(val_labels)})")

    # ── Step 2: 통계 검정 ─────────────────────────
    print("\n" + "="*55)
    print("[Step 2] Statistical tests...")
    summary = compute_summary(df_all)

    print(f"\n  {'Feature':<25} {'Phish med':>10} {'NPhish med':>11} "
          f"{'effect_r':>9} {'p_corr':>12} {'sig':>5}")
    print("  " + "-"*75)
    for _, row in summary.iterrows():
        sig = ("***" if row["pval_corrected"]<0.001
               else ("**" if row["pval_corrected"]<0.01
               else ("*"  if row["pval_corrected"]<0.05 else "ns")))
        print(f"  {row['feature']:<25} "
              f"{row['phish_median']:>10.2f} "
              f"{row['nophish_median']:>11.2f} "
              f"{row['effect_r']:>9.3f} "
              f"{row['pval_corrected']:>12.3e} "
              f"{sig:>5}")

    summary.to_csv("results/domstat_summary.csv", index=False)
    print("\n  Saved: results/domstat_summary.csv")

    # ── Step 3: RF 분류 ───────────────────────────
    print("\n" + "="*55)
    print("[Step 3] RF classification...")

    X_tr4 = df_train[["node_count","max_depth","avg_branching_factor","leaf_ratio"]].values
    X_vl4 = df_val  [["node_count","max_depth","avg_branching_factor","leaf_ratio"]].values
    X_tr9 = df_train[FEATURES].values
    X_vl9 = df_val  [FEATURES].values

    acc_4, recall_4, f1_4 = run_rf("Baseline 3-A: DOM Stat 4feat",
               X_tr4, train_labels, X_vl4, val_labels)
    acc_9, recall_9, f1_9 = run_rf("Baseline 3-B: DOM Stat 9feat",
               X_tr9, train_labels, X_vl9, val_labels)

    # ── 베이스 코드 결과 입력 ─────────────────────
    # 베이스 코드(tag+semantic.py) 에서 확인한 accuracy 를 입력하세요.
    # None 으로 두면 막대가 0.0 으로 표기됩니다.
    ACC_TAG_COUNT = 0.9502   # 예: 0.9423
    ACC_SEMANTIC  = 0.9537 # 예: 0.8812
    ACC_WL_H1     = 0.9591
    ACC_WL_H2     = 0.9619
    ACC_WL_H3     = 0.9611

    RECALL_TAG_COUNT = 0.9223  # 첫번째 코드 결과에서 가져오기
    RECALL_SEMANTIC  = 0.9184
    RECALL_WL_H1     = 0.9309
    RECALL_WL_H2     = 0.9376
    RECALL_WL_H3     = 0.9367

    F1_TAG_COUNT = 0.9376
    F1_SEMANTIC  = 0.9415
    F1_WL_H1     = 0.9487
    F1_WL_H2     = 0.9522
    F1_WL_H3     = 0.9513


    acc_dict = {
        "Tag Count":        ACC_TAG_COUNT or 0.0,
        "Semantic Count":   ACC_SEMANTIC  or 0.0,
        "DOM Stat (4feat)": acc_4,
        "DOM Stat (9feat)": acc_9,
        "WL (h=1)":         ACC_WL_H1,
        "WL (h=2)":         ACC_WL_H2,
        "WL (h=3)":         ACC_WL_H3,
    }

    recall_dict = {
    "Tag Count":        RECALL_TAG_COUNT,
    "Semantic Count":   RECALL_SEMANTIC,
    "DOM Stat (4feat)": recall_4,
    "DOM Stat (9feat)": recall_9,
    "WL (h=1)":         RECALL_WL_H1,
    "WL (h=2)":         RECALL_WL_H2,
    "WL (h=3)":         RECALL_WL_H3,
    }

    f1_dict = {
        "Tag Count":        F1_TAG_COUNT,
        "Semantic Count":   F1_SEMANTIC,
        "DOM Stat (4feat)": f1_4,
        "DOM Stat (9feat)": f1_9,
        "WL (h=1)":         F1_WL_H1,
        "WL (h=2)":         F1_WL_H2,
        "WL (h=3)":         F1_WL_H3,
    }

    # 요약 출력
    print("\n" + "="*55)
    print("최종 성능 요약 (Phish 기준)")
    print(f"{'Model':<20} {'Accuracy':>10} {'Recall':>10} {'F1':>10}")
    print("-"*52)
    for name in acc_dict:
        print(f"  {name:<20} "
            f"{acc_dict[name]:>10.4f} "
            f"{recall_dict[name]:>10.4f} "
            f"{f1_dict[name]:>10.4f}")
        
    # ── Step 4: 시각화 ────────────────────────────
    print("\n" + "="*55)
    print("[Step 4] Generating figures...")

    plot_violin(df_all,       "results/figure_domstat_violin.png")
    plot_violin_extra(df_all, "results/figure_domstat_violin_extra.png")
    plot_scatter(df_all,      "results/figure_domstat_scatter.png")
    plot_baseline_compare(acc_dict, "results/figure_baseline_compare.png")

    print("\n" + "="*55)
    print("Done. ./results/:")
    for f in os.listdir("results"):
        size = os.path.getsize(f"results/{f}")
        print(f"  {f:<48}  {size/1024:.1f} KB")

    sys.exit()