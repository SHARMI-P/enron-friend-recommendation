# src/jaccard.py
# Method 1 — Jaccard Similarity for friend recommendation
#
# Formula:  score(A,B) = |N(A) ∩ N(B)| / |N(A) ∪ N(B)|
#
# Intuition:
#   Measures what fraction of the combined neighborhood
#   is shared by both A and B.
#   Purely LOCAL — only looks at direct neighbors.

import networkx as nx


def jaccard_score(G: nx.Graph, u: str, v: str) -> float:
    """Compute Jaccard similarity between nodes u and v."""
    nu = set(G.neighbors(u))
    nv = set(G.neighbors(v))
    union        = nu | nv
    intersection = nu & nv
    if not union:
        return 0.0
    return len(intersection) / len(union)


def compute_jaccard_scores(G: nx.Graph, candidate_pairs: list) -> list:
    """
    Score every candidate pair with Jaccard similarity.
    Returns list of (u, v, score) sorted descending by score.
    """
    print("[jaccard] Computing Jaccard scores...")
    results = []
    for u, v in candidate_pairs:
        score = jaccard_score(G, u, v)
        results.append((u, v, score))

    results.sort(key=lambda x: x[2], reverse=True)
    print(f"[jaccard] Done. Top score: {results[0][2]:.4f}")
    return results
