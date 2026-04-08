# src/visualizations.py
# All plots for the project

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TEAL   = "#1D9E75"
PURPLE = "#7F77DD"


# ── 1. Graph sample ─────────────────────────────────────────────────────────

def plot_graph(G: nx.Graph, ec: dict, n_nodes: int = 50):
    """
    Draw a subgraph of the top-N highest-degree nodes.
    Node size and colour = eigenvector centrality.
    """
    top_nodes = [n for n, _ in sorted(G.degree(), key=lambda x: x[1], reverse=True)[:n_nodes]]
    subG = G.subgraph(top_nodes)
    pos  = nx.spring_layout(subG, seed=42, k=1.8)

    sizes  = [ec.get(n, 0.01) * 8000 + 100 for n in subG.nodes()]
    colors = [ec.get(n, 0.0)               for n in subG.nodes()]

    fig, ax = plt.subplots(figsize=(12, 9))
    nx.draw_networkx_edges(subG, pos, alpha=0.15, edge_color="gray", ax=ax)
    sc = nx.draw_networkx_nodes(subG, pos, node_size=sizes,
                                 node_color=colors, cmap=plt.cm.plasma,
                                 alpha=0.9, ax=ax)
    nx.draw_networkx_labels(subG, pos,
                             labels={n: n.split("@")[0][:7] for n in subG.nodes()},
                             font_size=6, ax=ax)
    plt.colorbar(sc, ax=ax, label="Eigenvector Centrality")
    ax.set_title(f"Enron Email Network — top {n_nodes} nodes\n"
                  "Node size & colour = Eigenvector Centrality",
                  fontweight="bold", fontsize=13)
    ax.axis("off")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "graph_visualization.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[viz] Saved: {path}")
    plt.show()


# ── 2. Top-K recommendations ─────────────────────────────────────────────────

def plot_top_recommendations(jaccard_scores: list, ec_scores: list, top_n: int = 10):
    """Horizontal bar charts of top-N pairs for both methods."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Top-10 Friend Recommendations — Enron Email Dataset",
                 fontsize=14, fontweight="bold")

    for ax, scores, title, color in [
        (axes[0], jaccard_scores, "Jaccard Similarity",       TEAL),
        (axes[1], ec_scores,      "Eigenvector Centrality",   PURPLE),
    ]:
        top    = scores[:top_n]
        labels = [f"{u.split('@')[0][:10]}  ↔  {v.split('@')[0][:10]}"
                  for u, v, _ in top]
        values = [s for _, _, s in top]
        max_v  = max(values) if max(values) > 0 else 1.0
        norm   = [v / max_v for v in values]

        bars = ax.barh(range(top_n), norm[::-1], color=color, alpha=0.82)
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(labels[::-1], fontsize=8)
        ax.set_xlabel("Normalised Score (0 – 1)")
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(0, 1.18)

        for bar, val in zip(bars, norm[::-1]):
            ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontsize=8)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "top_recommendations.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[viz] Saved: {path}")
    plt.show()


# ── 3. Evaluation comparison bar chart ───────────────────────────────────────

def plot_comparison(r1: dict, r2: dict):
    """Side-by-side bar chart of AUC, P@10, P@50 for both methods."""
    metrics = ["AUC", "P@10", "P@50"]
    x       = np.arange(len(metrics))
    width   = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - width / 2, [r1[m] for m in metrics], width,
                label="Jaccard Similarity",     color=TEAL,   alpha=0.85)
    b2 = ax.bar(x + width / 2, [r2[m] for m in metrics], width,
                label="Eigenvector Centrality", color=PURPLE, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Jaccard vs Eigenvector Centrality — Evaluation Metrics",
                 fontweight="bold")
    ax.legend()

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f"{h:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "method_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[viz] Saved: {path}")
    plt.show()


# ── 4. Degree distribution ────────────────────────────────────────────────────

def plot_degree_distribution(G: nx.Graph):
    """Log-log degree distribution (power-law check)."""
    degrees = sorted([d for _, d in G.degree()], reverse=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(range(1, len(degrees) + 1), degrees, "o",
              color=TEAL, alpha=0.5, markersize=3)
    ax.set_xlabel("Rank (log)")
    ax.set_ylabel("Degree (log)")
    ax.set_title("Degree Distribution — Enron Email Network", fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "degree_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[viz] Saved: {path}")
    plt.show()
