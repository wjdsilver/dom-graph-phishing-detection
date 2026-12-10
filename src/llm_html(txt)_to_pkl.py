"""
llm_html_to_pkl.py

[목적]
  - LLM으로 생성된 HTML(txt) 파일을 DOM graph로 변환 후 pkl 저장
  - 원본 폴더 구조 (gpt / gemini / claude 등) 그대로 유지

[입력 구조 예시]
txt/llm/
 ├── gpt/
 ├── gemini/
 ├── claude/

[출력 구조]
pkl/llm_phish/
 ├── gpt/
 ├── gemini/
 ├── claude/
"""

import os
import pickle
from tqdm import tqdm
from bs4 import BeautifulSoup
import networkx as nx


# ─────────────────────────────────────────────
# node label 정의 (기존 코드 유지)
# ─────────────────────────────────────────────
def get_node_label(tag):

    name = tag.name

    if name == "input":
        t = tag.get("type")
        return f"input_{t}" if t else "input"

    if name == "form":
        action = tag.get("action")
        if action and "login" in action.lower():
            return "form_login"
        return "form"

    if name == "iframe":
        src = tag.get("src")
        if src and "http" in src:
            return "iframe_external"
        return "iframe"

    if name == "script":
        src = tag.get("src")
        if src:
            return "script_external"
        return "script"

    if name == "a":
        href = tag.get("href")
        if href and "http" in href:
            return "a_external"
        return "a"

    return name


# ─────────────────────────────────────────────
# HTML → DOM Graph
# ─────────────────────────────────────────────
def html_to_graph(html):

    soup = BeautifulSoup(html, "lxml")
    G = nx.DiGraph()

    node_id = 0

    def dfs(tag, parent=None):
        nonlocal node_id

        current = node_id
        label = get_node_label(tag)
        G.add_node(current, label=label)

        node_id += 1

        if parent is not None:
            G.add_edge(parent, current)

        for child in tag.children:
            if child.name:
                dfs(child, current)

    root = soup.find("html")
    if root is None:
        root = soup

    dfs(root)

    return G


# ─────────────────────────────────────────────
# LLM dataset 처리 (핵심)
# ─────────────────────────────────────────────
def process_llm_dataset(txt_root, pkl_root):

    print("\n[LLM DOM Graph Extraction]")

    total_files = 0
    for _, _, files in os.walk(txt_root):
        total_files += len([f for f in files if f.endswith(".txt")])

    for root, dirs, files in os.walk(txt_root):

        for file in tqdm(files, desc=f"Processing {root}"):

            if not file.endswith(".txt"):
                continue

            txt_path = os.path.join(root, file)

            # 상대 경로 유지 (gpt / gemini ...)
            rel_path = os.path.relpath(root, txt_root)

            # 저장 경로 생성
            save_dir = os.path.join(pkl_root, "llm_phish", rel_path)
            os.makedirs(save_dir, exist_ok=True)

            # 파일명 변환
            pkl_name = os.path.splitext(file)[0] + ".pkl"
            pkl_path = os.path.join(save_dir, pkl_name)

            # 이미 존재하면 skip
            if os.path.exists(pkl_path):
                continue

            try:
                with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
                    html = f.read()

                G = html_to_graph(html)

                # ⚠️ 너무 큰 그래프 제거 (안정성)
                if G.number_of_nodes() > 10000:
                    continue

                with open(pkl_path, "wb") as f:
                    pickle.dump(G, f)

            except Exception as e:
                print("Error:", txt_path, e)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":

    txt_root = "D:/paper/website/txt/llm"
    pkl_root = "D:/paper/website/pkl"

    process_llm_dataset(txt_root, pkl_root)

    print("\n✅ LLM DOM Graph Extraction 완료")