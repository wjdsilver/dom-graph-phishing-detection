# -*- coding: utf-8 -*-
"""
GCN comparison experiments for DOM-based phishing detection.

Experiments:
  1) GCN-Tag      : HTML_TAGS only (other/custom labels -> OTHER_TAG)
  2) GCN-Semantic : semantic/custom labels selected from TRAIN graphs
                    using the same rule as the original code (min_freq=5).
                    Standard HTML tags -> NON_SEMANTIC; rare/unseen semantic
                    labels -> UNK_SEMANTIC.

The script keeps the original experiment's:
  - train/validation directory split (no new random split)
  - graph loading labels: Phish=1, NotPhish=0
  - exclusion of graphs with > 10,000 nodes
  - node-label extraction precedence: label -> tag -> name -> "unk"
  - semantic-label selection from TRAIN graphs only, min_freq=5
  - LLM evaluation: each LLM's phishing graphs + the same real validation
    NotPhish graphs, evaluated separately for each trained model.

Architecture:
  categorical node-label embedding -> GCNConv -> ReLU/Dropout
  -> GCNConv -> ReLU -> global_mean_pool -> MLP -> 2 classes

Important:
  - This is a GCN-based DOM-only comparison baseline inspired by the GCN
    component of the referenced paper. It does NOT reproduce that paper's
    complete multimodal CNN + Transformer + GCN model.
  - DOM edges are made bidirectional for message passing. This is a common
    graph-classification setup and differs from the original WL extraction,
    which aggregates only successor labels.
  - The validation folder is used as the final real-data evaluation set.
    Do not tune hyperparameters repeatedly against it and report it as an
    untouched test set.
"""

import os
import sys
import json
import pickle
import random
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ---------------------------------------------------------------------
# Configuration: edit these paths if needed
# ---------------------------------------------------------------------
TRAIN_PATH = r"D:/paper/website/pkl/training"
VAL_PATH = r"D:/paper/website/pkl/validation"
LLM_ROOT = r"D:/paper/website/pkl/llm_phish"

OUTPUT_DIR = r"D:/paper/website/gcn_comparison"

RANDOM_STATE = 42
MAX_NODES = 10000
SEMANTIC_MIN_FREQ = 5

BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
EMBEDDING_DIM = 64
HIDDEN_DIM = 64
DROPOUT = 0.3

# GCNConv expects message-passing edges. For DOM parent-child edges,
# add reverse edges so information can flow in both directions.
UNDIRECTED_MESSAGE_PASSING = True

# Original RF did not use class_weight. Keep unweighted CE for the
# primary comparison; change only if a separately reported experiment
# explicitly studies class-imbalance handling.
USE_CLASS_WEIGHTS = False


# ---------------------------------------------------------------------
# HTML standard tag set copied from the original experiment
# ---------------------------------------------------------------------
HTML_TAGS = {
    "html", "head", "body",
    "div", "span", "section", "article", "nav",
    "header", "footer", "main",
    "p", "a",
    "form", "input", "button", "label",
    "textarea", "select", "option",
    "img", "iframe", "script", "link",
    "table", "tr", "td", "th",
    "ul", "li",
}


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------
def set_seed(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Reproducibility can reduce performance; use deterministic ops where
    # available. Some CUDA/PyG operations may still vary by environment.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------
# Graph loading: mirrors the original code's folder/label convention
# ---------------------------------------------------------------------
def load_graphs(path, desc="Loading graphs"):
    graphs = []
    labels = []
    filenames = []

    for folder_name, class_label in [("Phish", 1), ("NotPhish", 0)]:
        label_path = os.path.join(path, folder_name)

        if not os.path.isdir(label_path):
            print(f"[WARNING] Missing class directory: {label_path}")
            continue

        # Sorting makes loading order reproducible. It does not change
        # which samples belong to train or validation folders.
        for filename in sorted(os.listdir(label_path)):
            if not filename.lower().endswith(".pkl"):
                continue

            full_path = os.path.join(label_path, filename)
            try:
                with open(full_path, "rb") as f:
                    graph = pickle.load(f)

                if not isinstance(graph, (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)):
                    print(f"[WARNING] Not a NetworkX graph, skipped: {full_path}")
                    continue

                if graph.number_of_nodes() > MAX_NODES:
                    continue

                if graph.number_of_nodes() == 0:
                    print(f"[WARNING] Empty graph, skipped: {full_path}")
                    continue

                graphs.append(graph)
                labels.append(class_label)
                filenames.append(os.path.relpath(full_path, path))

            except Exception as exc:
                print(f"[ERROR] Failed to load {full_path}: {exc}")

    print(f"\n{desc}: {len(graphs)}")
    print(f"  Phish:    {sum(labels)}")
    print(f"  NotPhish: {len(labels) - sum(labels)}")

    return graphs, labels, filenames


def load_llm_graphs(path):
    graphs = []
    filenames = []

    if not os.path.isdir(path):
        print(f"[WARNING] LLM directory does not exist: {path}")
        return graphs, [], filenames

    for root, dirs, files in os.walk(path):
        dirs.sort()
        for filename in sorted(files):
            if not filename.lower().endswith(".pkl"):
                continue

            full_path = os.path.join(root, filename)
            try:
                with open(full_path, "rb") as f:
                    graph = pickle.load(f)

                if not isinstance(graph, (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)):
                    continue
                if graph.number_of_nodes() == 0 or graph.number_of_nodes() > MAX_NODES:
                    continue

                graphs.append(graph)
                filenames.append(os.path.relpath(full_path, path))

            except Exception as exc:
                print(f"[ERROR] Failed to load LLM graph {full_path}: {exc}")

    labels = [1] * len(graphs)
    print(f"Loaded LLM phishing graphs from {path}: {len(graphs)}")
    return graphs, labels, filenames


# ---------------------------------------------------------------------
# Node label extraction: same precedence as original code
# ---------------------------------------------------------------------
def get_node_label(graph, node):
    data = graph.nodes[node]

    if "label" in data:
        return str(data["label"]).strip().lower()
    elif "tag" in data:
        return str(data["tag"]).strip().lower()
    elif "name" in data:
        return str(data["name"]).strip().lower()
    else:
        return "unk"


# ---------------------------------------------------------------------
# Semantic label set: same TRAIN-only extraction and min_freq=5 rule
# ---------------------------------------------------------------------
def extract_semantic_label_set(graphs, min_freq=SEMANTIC_MIN_FREQ):
    counter = Counter()

    for graph in graphs:
        for node in graph.nodes():
            label = get_node_label(graph, node)
            if label not in HTML_TAGS:
                counter[label] += 1

    semantic_label_set = {
        label for label, frequency in counter.items()
        if frequency >= min_freq
    }

    print(f"\nSemantic labels selected from TRAIN (min_freq={min_freq}): "
          f"{len(semantic_label_set)}")
    return semantic_label_set, counter


# ---------------------------------------------------------------------
# Build a categorical node-label vocabulary using TRAIN graphs only
# ---------------------------------------------------------------------
def build_node_vocab(graphs, mode, semantic_label_set=None):
    """
    GCN-Tag:
      - standard HTML tags retain their own category
      - non-standard/custom labels become __OTHER_TAG__

    GCN-Semantic:
      - labels selected by TRAIN-only semantic_label_set retain their category
      - standard HTML tags become __NON_SEMANTIC__
      - rare/unseen custom labels become __UNK_SEMANTIC__

    Special categories are always present.
    """
    if mode not in {"tag", "semantic"}:
        raise ValueError("mode must be 'tag' or 'semantic'")

    if mode == "tag":
        categories = set(HTML_TAGS)
        categories.add("__OTHER_TAG__")
    else:
        if semantic_label_set is None:
            raise ValueError("semantic_label_set is required for semantic mode")
        categories = set(semantic_label_set)
        categories.add("__NON_SEMANTIC__")
        categories.add("__UNK_SEMANTIC__")

    # Stable IDs: sorting ensures repeatable mappings.
    ordered_categories = sorted(categories)
    label_to_id = {label: idx for idx, label in enumerate(ordered_categories)}

    return label_to_id


def map_label_for_mode(label, mode, label_to_id):
    if mode == "tag":
        mapped = label if label in HTML_TAGS else "__OTHER_TAG__"
    elif mode == "semantic":
        if label in HTML_TAGS:
            mapped = "__NON_SEMANTIC__"
        elif label in label_to_id:
            mapped = label
        else:
            mapped = "__UNK_SEMANTIC__"
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Defensive fallback
    if mapped not in label_to_id:
        mapped = "__OTHER_TAG__" if mode == "tag" else "__UNK_SEMANTIC__"

    return mapped


# ---------------------------------------------------------------------
# Convert a NetworkX DOM graph into a PyTorch Geometric graph
# ---------------------------------------------------------------------
def nx_to_pyg(graph, graph_label, mode, label_to_id):
    nodes = list(graph.nodes())
    node_to_index = {node: idx for idx, node in enumerate(nodes)}

    node_ids = []
    for node in nodes:
        raw_label = get_node_label(graph, node)
        mapped_label = map_label_for_mode(raw_label, mode, label_to_id)
        node_ids.append(label_to_id[mapped_label])

    edge_pairs = set()

    for source, target in graph.edges():
        if source not in node_to_index or target not in node_to_index:
            continue

        src = node_to_index[source]
        dst = node_to_index[target]

        edge_pairs.add((src, dst))
        if UNDIRECTED_MESSAGE_PASSING:
            edge_pairs.add((dst, src))

    if edge_pairs:
        edge_list = sorted(edge_pairs)
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    data = Data(
        x=torch.tensor(node_ids, dtype=torch.long),
        edge_index=edge_index,
        y=torch.tensor([int(graph_label)], dtype=torch.long),
    )

    return data


def convert_dataset(graphs, labels, mode, label_to_id, desc):
    dataset = []
    for graph, label in zip(graphs, labels):
        dataset.append(nx_to_pyg(graph, label, mode, label_to_id))

    print(f"{desc}: {len(dataset)} graphs")
    return dataset


# ---------------------------------------------------------------------
# GCN graph-classification model
# ---------------------------------------------------------------------
class DOMGCN(nn.Module):
    def __init__(
        self,
        num_node_categories,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
        num_classes=2,
    ):
        super().__init__()

        self.embedding = nn.Embedding(num_node_categories, embedding_dim)

        self.conv1 = GCNConv(embedding_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        self.dropout = dropout
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, data):
        x = self.embedding(data.x)

        x = self.conv1(x, data.edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, data.edge_index)
        x = F.relu(x)

        x = global_mean_pool(x, data.batch)

        x = self.fc1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        return self.fc2(x)


# ---------------------------------------------------------------------
# Metrics and evaluation
# ---------------------------------------------------------------------
def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_labels = []
    all_predictions = []

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        predictions = logits.argmax(dim=1)

        all_labels.extend(batch.y.detach().cpu().view(-1).tolist())
        all_predictions.extend(predictions.detach().cpu().view(-1).tolist())

    return all_labels, all_predictions


def train_model(
    mode,
    train_dataset,
    val_dataset,
    num_node_categories,
    device,
    output_dir,
    epochs=EPOCHS,
):
    print("\n" + "=" * 72)
    print(f"Training GCN-{mode.capitalize()}")
    print("=" * 72)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = DOMGCN(num_node_categories=num_node_categories).to(device)

    if USE_CLASS_WEIGHTS:
        counts = Counter([int(data.y.item()) for data in train_dataset])
        weights = torch.tensor(
            [
                len(train_dataset) / (2 * max(counts.get(0, 0), 1)),
                len(train_dataset) / (2 * max(counts.get(1, 0), 1)),
            ],
            dtype=torch.float32,
            device=device,
        )
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_graphs = 0

        for batch in train_loader:
            batch = batch.to(device)

            optimizer.zero_grad()
            logits = model(batch)
            loss = criterion(logits, batch.y.view(-1))
            loss.backward()
            optimizer.step()

            batch_size = batch.num_graphs
            total_loss += loss.item() * batch_size
            total_graphs += batch_size

        train_loss = total_loss / max(total_graphs, 1)

        y_true, y_pred = predict(model, val_loader, device)
        val_metrics = calculate_metrics(y_true, y_pred)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        })

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"Loss={train_loss:.4f} | "
                f"Val Acc={val_metrics['accuracy']:.4f} | "
                f"Val Recall={val_metrics['recall']:.4f} | "
                f"Val F1={val_metrics['f1']:.4f}"
            )

    # Final epoch is evaluated to avoid selecting a checkpoint repeatedly
    # on the same validation set used for the reported comparison.
    y_true, y_pred = predict(model, val_loader, device)
    metrics = calculate_metrics(y_true, y_pred)

    print(f"\n[GCN-{mode.capitalize()}] Validation results")
    print(classification_report(
        y_true,
        y_pred,
        target_names=["NotPhish", "Phish"],
        digits=4,
        zero_division=0,
    ))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))

    model_path = os.path.join(output_dir, f"gcn_{mode}_model.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_node_categories": num_node_categories,
            "embedding_dim": EMBEDDING_DIM,
            "hidden_dim": HIDDEN_DIM,
            "dropout": DROPOUT,
            "mode": mode,
        },
        model_path,
    )

    history_path = os.path.join(output_dir, f"gcn_{mode}_training_history.csv")
    pd.DataFrame(history).to_csv(history_path, index=False, encoding="utf-8-sig")

    return model, metrics, y_true, y_pred


# ---------------------------------------------------------------------
# LLM evaluation: same design as the original RF code
# Each LLM phishing set is combined with the same real validation
# NotPhish graphs.
# ---------------------------------------------------------------------
def evaluate_llm_models(
    model,
    mode,
    label_to_id,
    llm_root,
    val_graphs,
    val_labels,
    device,
):
    real_notphish_graphs = [
        graph for graph, label in zip(val_graphs, val_labels)
        if label == 0
    ]
    real_notphish_labels = [0] * len(real_notphish_graphs)

    print(f"\nReal validation NotPhish samples: {len(real_notphish_graphs)}")

    results = []

    if not os.path.isdir(llm_root):
        print(f"[WARNING] LLM root not found; skipping LLM evaluation: {llm_root}")
        return results

    model.eval()

    for model_name in sorted(os.listdir(llm_root)):
        model_path = os.path.join(llm_root, model_name)
        if not os.path.isdir(model_path):
            continue

        print("\n" + "-" * 72)
        print(f"LLM source: {model_name}")
        print("-" * 72)

        llm_graphs, llm_labels, _ = load_llm_graphs(model_path)
        if not llm_graphs:
            continue

        combined_graphs = llm_graphs + real_notphish_graphs
        combined_labels = llm_labels + real_notphish_labels

        test_dataset = convert_dataset(
            combined_graphs,
            combined_labels,
            mode,
            label_to_id,
            desc=f"Preparing GCN-{mode} test graphs ({model_name})",
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

        y_true, y_pred = predict(model, test_loader, device)
        metrics = calculate_metrics(y_true, y_pred)

        print(
            f"GCN-{mode.capitalize()} | {model_name} | "
            f"Accuracy={metrics['accuracy']:.4f} | "
            f"Precision={metrics['precision']:.4f} | "
            f"Recall={metrics['recall']:.4f} | "
            f"F1={metrics['f1']:.4f}"
        )
        print("Confusion matrix:")
        print(confusion_matrix(y_true, y_pred))

        results.append({
            "model": model_name,
            "method": f"GCN-{mode.capitalize()}",
            "llm_samples": len(llm_graphs),
            "real_notphish_samples": len(real_notphish_graphs),
            **metrics,
        })

    return results


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="GCN-Tag and GCN-Semantic comparison for DOM phishing detection"
    )
    parser.add_argument("--train_path", default=TRAIN_PATH)
    parser.add_argument("--val_path", default=VAL_PATH)
    parser.add_argument("--llm_root", default=LLM_ROOT)
    parser.add_argument("--output_dir", default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--skip_llm", action="store_true")
    args = parser.parse_args()

    set_seed(RANDOM_STATE)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Train path:", args.train_path)
    print("Validation path:", args.val_path)
    print("LLM root:", args.llm_root)
    print("Output directory:", args.output_dir)

    # Load the exact existing train/validation folder split.
    train_graphs, train_labels, _ = load_graphs(
        args.train_path, desc="Training graphs"
    )
    val_graphs, val_labels, _ = load_graphs(
        args.val_path, desc="Validation graphs"
    )

    if not train_graphs or not val_graphs:
        raise RuntimeError(
            "Training or validation graphs were not loaded. "
            "Check the directory structure and paths."
        )

    # The semantic label set is derived from TRAIN graphs only,
    # matching the original code.
    semantic_label_set, semantic_counter = extract_semantic_label_set(
        train_graphs,
        min_freq=SEMANTIC_MIN_FREQ,
    )

    all_real_results = []
    all_llm_results = []

    for mode in ["tag", "semantic"]:
        # Reset the RNG so both variants start from a reproducible seed.
        set_seed(RANDOM_STATE)

        print("\n" + "#" * 72)
        print(f"STARTING GCN-{mode.upper()}")
        print("#" * 72)

        label_to_id = build_node_vocab(
            train_graphs,
            mode=mode,
            semantic_label_set=semantic_label_set if mode == "semantic" else None,
        )

        print(f"Node categories for GCN-{mode}: {len(label_to_id)}")

        train_dataset = convert_dataset(
            train_graphs,
            train_labels,
            mode,
            label_to_id,
            desc=f"GCN-{mode} training data",
        )
        val_dataset = convert_dataset(
            val_graphs,
            val_labels,
            mode,
            label_to_id,
            desc=f"GCN-{mode} validation data",
        )

        model, metrics, y_true, y_pred = train_model(
            mode=mode,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            num_node_categories=len(label_to_id),
            device=device,
            output_dir=args.output_dir,
            epochs=args.epochs,
        )

        all_real_results.append({
            "method": f"GCN-{mode.capitalize()}",
            **metrics,
        })

        # Save vocabulary for reproducibility and future inference.
        vocab_path = os.path.join(args.output_dir, f"gcn_{mode}_node_vocab.json")
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(label_to_id, f, ensure_ascii=False, indent=2)

        if not args.skip_llm:
            llm_results = evaluate_llm_models(
                model=model,
                mode=mode,
                label_to_id=label_to_id,
                llm_root=args.llm_root,
                val_graphs=val_graphs,
                val_labels=val_labels,
                device=device,
            )
            all_llm_results.extend(llm_results)

        # Release memory before next mode.
        del model, train_dataset, val_dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save summary tables.
    real_df = pd.DataFrame(all_real_results)
    real_csv = os.path.join(args.output_dir, "gcn_real_validation_comparison.csv")
    real_df.to_csv(real_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print("FINAL REAL VALIDATION COMPARISON")
    print("=" * 72)
    print(real_df.to_string(index=False))
    print("Saved:", real_csv)

    if all_llm_results:
        llm_df = pd.DataFrame(all_llm_results)
        llm_csv = os.path.join(args.output_dir, "gcn_llm_comparison.csv")
        llm_df.to_csv(llm_csv, index=False, encoding="utf-8-sig")

        print("\n" + "=" * 72)
        print("FINAL LLM COMPARISON")
        print("=" * 72)
        print(llm_df.to_string(index=False))
        print("Saved:", llm_csv)

    print("\nFinished.")


if __name__ == "__main__":
    main()
