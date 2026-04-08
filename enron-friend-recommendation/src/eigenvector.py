# src/eigenvector.py
# Method 2 — Eigenvector Centrality-based friend recommendation
#
# Intuition:
#   Eigenvector Centrality (EC) scores each node by how important
#   its neighbors are — a node connected to influential people
#   gets a higher score (similar to Google PageRank).
#
#   For friend recommendation we combine:
#     score(A,B) = ec[A] + ec[B] + alpha * Σ ec[mutual_neighbor]
#
#   This rewards pairs where:
#     • Both A and B are globally influential
#     • Their shared mutual friends are also influential (strong bridge)
#
#   Difference from Jaccard:
#     Jaccard counts mutual friends equally.
#     EC weights them by their importance in the full network.

import networkx as nx


def compute_ec(G: nx.Graph) -> dict:
    """
    Compute eigenvector centrality for all nodes.
    Falls back to degree centrality if the power iteration
    does not converge (can happen on very sparse graphs).
    """
    print("[eigenvector] Computing eigenvector centrality...")
    try:
        ec = nx.eigenvector_centrality_numpy(G, weight="weight")
    except Exception:
        try:
            ec = nx.eigenvector_centrality(G, max_iter=1000, weight="weight")
        except nx.PowerIterationFailedConvergence:
            print("[eigenvector] Warning: did not converge, using degree centrality")
            ec = nx.degree_centrality(G)

    print("[eigenvector] Done.")
    return ec


def ec_recommendation_score(G: nx.Graph, u: str, v: str, ec: dict,
                             alpha: float = 2.0) -> float:
    """
    Eigenvector-centrality-based recommendation score for pair (u, v).

    Parameters
    ----------
    alpha : float
        Weight given to mutual neighbors' centrality contribution.
        Higher alpha = mutual-neighbor importance matters more.
    """
    nu     = set(G.neighbors(u))
    nv     = set(G.neighbors(v))
    mutual = nu & nv

    mutual_ec_sum = sum(ec.get(m, 0.0) for m in mutual)
    return ec.get(u, 0.0) + ec.get(v, 0.0) + alpha * mutual_ec_sum


def compute_ec_scores(G: nx.Graph, candidate_pairs: list, ec: dict) -> list:
    """
    Score every candidate pair using eigenvector centrality.
    Returns list of (u, v, score) sorted descending by score.
    """
    print("[eigenvector] Computing EC recommendation scores...")
    results = []
    for u, v in candidate_pairs:
        score = ec_recommendation_score(G, u, v, ec)
        results.append((u, v, score))

    results.sort(key=lambda x: x[2], reverse=True)
    print(f"[eigenvector] Done. Top score: {results[0][2]:.6f}")
    return results
