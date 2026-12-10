import os
import pickle
import numpy as np
from tqdm import tqdm


def get_node_stats(path):

    node_counts = []

    for label in ["Phish", "NotPhish"]:

        label_path = os.path.join(path, label)

        for file in tqdm(os.listdir(label_path), desc=label):

            if not file.endswith(".pkl"):
                continue

            with open(os.path.join(label_path, file), "rb") as f:
                G = pickle.load(f)

            node_counts.append(G.number_of_nodes())

    node_counts = np.array(node_counts)

    print("Graph count:", len(node_counts))
    print("Average nodes:", node_counts.mean())
    print("Median nodes:", np.median(node_counts))
    print("Max nodes:", node_counts.max())
    print("Min nodes:", node_counts.min())


train_path = "D:/paper/website/pkl/training"

get_node_stats(train_path)

