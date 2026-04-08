# main.py
# ─────────────────────────────────────────────────────────────
#  Enron Friend Recommendation System
#  Methods: Jaccard Similarity  vs  Eigenvector Centrality
#
#  Run:  python main.py
# ─────────────────────────────────────────────────────────────

import os
import networkx as nx

from src.data_loader   import load_csv, parse_edges
from src.cleaning      import clean_edges
from src.graph_builder import build_graph, train_test_split, get_candidate_pairs
from src.jaccard       import compute_jaccard_scores
from src.eigenvector   import compute_ec, compute_ec_scores
from src.evaluation    import compare
from src.visualizations import (plot_graph, plot_top_recommendations,
                                 plot_comparison, plot_degree_distribution)

# ── CONFIG ────────────────────────────────────────────────────
CSV_PATH        = os.path.join("data", "emails.csv")
MAX_ROWS        = 50000    # set to None to use the full dataset (slower)
MIN_INTERACTIONS = 2       # drop edges with fewer emails than this
MAX_CANDIDATES  = 5000     # candidate non-edge pairs to evaluate
TOP_K           = 10       # recommendations to display
# ─────────────────────────────────────────────────────────────


def print_top_k(scores, method_name, k=10):
    print(f"\n{'='*60}")
    print(f"  TOP-{k} RECOMMENDATIONS  —  {method_name}")
    print(f"{'='*60}")
    print(f"  {'#':<4}  {'User A':<28}  {'User B':<28}  Score")
    print(f"  {'─'*56}")
    for i, (u, v, s) in enumerate(scores[:k], 1):
        ua = u.split("@")[0][:25]
        va = v.split("@")[0][:25]
        print(f"  {i:<4}  {ua:<28}  {va:<28}  {s:.6f}")


def main():

    # ── 1. Load & parse ───────────────────────────────────────
    if not os.path.exists(CSV_PATH):
        print("─" * 55)
        print("  emails.csv not found in data/ folder.")
        print("  Download from Kaggle:")
        print("  https://www.kaggle.com/datasets/wcukierski/enron-email-dataset")
        print("  Then place emails.csv inside the data/ folder and re-run.")
        print("─" * 55)

        print("\n  Running on a SYNTHETIC graph for demonstration...\n")
        G_raw = nx.barabasi_albert_graph(150, 4, seed=42)
        mapping = {i: f"user{i}@enron.com" for i in G_raw.nodes()}
        G_raw = nx.relabel_nodes(G_raw, mapping)
        nx.set_edge_attributes(G_raw, 1, "weight")
        G = G_raw
    else:
        df        = load_csv(CSV_PATH, max_rows=MAX_ROWS)
        raw_edges = parse_edges(df)
        clean     = clean_edges(raw_edges, min_interactions=MIN_INTERACTIONS)
        G         = build_graph(clean)

    # ── 2. Train / test split ─────────────────────────────────
    G_train, test_edges = train_test_split(G, test_ratio=0.1)

    # ── 3. Candidate pairs ────────────────────────────────────
    candidates = get_candidate_pairs(G_train, max_pairs=MAX_CANDIDATES)

    # ── 4. Jaccard ────────────────────────────────────────────
    jaccard_scores = compute_jaccard_scores(G_train, candidates)

    # ── 5. Eigenvector Centrality ─────────────────────────────
    ec             = compute_ec(G_train)
    ec_scores      = compute_ec_scores(G_train, candidates, ec)

    # ── 6. Print top recommendations ─────────────────────────
    print_top_k(jaccard_scores, "JACCARD SIMILARITY",       k=TOP_K)
    print_top_k(ec_scores,      "EIGENVECTOR CENTRALITY",   k=TOP_K)

    # ── 7. Evaluate ───────────────────────────────────────────
    r1, r2 = compare(jaccard_scores, ec_scores, test_edges)

    # ── 8. Visualisations ─────────────────────────────────────
    print("\n[main] Generating visualisations...")
    plot_degree_distribution(G_train)
    plot_graph(G_train, ec)
    plot_top_recommendations(jaccard_scores, ec_scores, top_n=TOP_K)
    plot_comparison(r1, r2)

    print("\n✅  All done!  Check the outputs/ folder for PNG charts.")


if __name__ == "__main__":
    main()
