# src/evaluation.py
# Evaluates and compares Jaccard vs Eigenvector Centrality

from sklearn.metrics import roc_auc_score


def precision_at_k(labels: list, k: int) -> float:
    """Fraction of top-k predictions that are true positives."""
    if k <= 0:
        return 0.0
    return sum(labels[:k]) / k


def evaluate(scored_pairs: list, test_edges: set, method_name: str) -> dict:
    """
    Evaluate a ranked list of (u, v, score) against held-out test edges.

    Parameters
    ----------
    scored_pairs : list of (u, v, score) sorted descending
    test_edges   : set of (u, v) tuples that were removed (ground truth)
    method_name  : label for printing

    Returns
    -------
    dict with AUC, P@10, P@50
    """
    test_set = set(tuple(sorted(e)) for e in test_edges)

    labels = []
    scores = []
    for u, v, s in scored_pairs:
        labels.append(1 if tuple(sorted([u, v])) in test_set else 0)
        scores.append(s)

    try:
        auc = roc_auc_score(labels, scores) if sum(labels) > 0 else 0.0
    except Exception:
        auc = 0.0

    p10 = precision_at_k(labels, 10)
    p50 = precision_at_k(labels, 50)

    print(f"\n  ── {method_name} ──")
    print(f"     AUC-ROC   : {auc:.4f}")
    print(f"     P@10      : {p10:.4f}")
    print(f"     P@50      : {p50:.4f}")

    return {"method": method_name, "AUC": auc, "P@10": p10, "P@50": p50}


def compare(jaccard_scores: list, ec_scores: list, test_edges: list) -> tuple:
    """Run evaluation for both methods and return results."""
    print("\n========================================")
    print("  EVALUATION RESULTS")
    print("========================================")
    r1 = evaluate(jaccard_scores, test_edges, "Jaccard Similarity")
    r2 = evaluate(ec_scores,      test_edges, "Eigenvector Centrality")
    print()

    # Simple winner summary
    winner = r1["method"] if r1["AUC"] >= r2["AUC"] else r2["method"]
    print(f"  Better AUC: {winner}")
    return r1, r2
