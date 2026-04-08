# src/cleaning.py
# Cleans raw email addresses and filters noisy edges

import re
from collections import defaultdict


# Known noise patterns in Enron dataset
NOISE_PATTERNS = [
    "no.address@enron.com",
    "enron.announcements",
    "undisclosed",
    "receipt",
    "confirmation",
    "notify",
    "postmaster",
    "mailer-daemon",
    "delivery",
    "administrator",
    "noreply",
    "no-reply",
]


def clean_address(addr: str) -> str | None:
    """
    Normalize a single email address string.
    Returns None if the address looks like noise/bot.
    """
    if not addr:
        return None

    addr = addr.strip().lower()

    # Strip display names:  "John Doe <john@enron.com>" → "john@enron.com"
    match = re.search(r"<(.+?)>", addr)
    if match:
        addr = match.group(1).strip()

    # Must contain exactly one @
    if addr.count("@") != 1:
        return None

    # Reject unreasonably long addresses
    if len(addr) > 80:
        return None

    # Reject noise patterns
    for noise in NOISE_PATTERNS:
        if noise in addr:
            return None

    # Must look like a real email  (letters/digits/dots/hyphens)
    if not re.match(r"^[\w.\-+]+@[\w.\-]+\.[a-z]{2,}$", addr):
        return None

    return addr


def clean_edges(raw_edges: list, min_interactions: int = 2) -> list:
    """
    1. Clean both addresses in every edge.
    2. Remove self-loops.
    3. Count how many times each pair communicated.
    4. Drop pairs with fewer than min_interactions emails.

    Returns list of (user_a, user_b, weight) tuples.
    """
    print("[cleaning] Cleaning addresses...")
    counter = defaultdict(int)

    for sender, recipient in raw_edges:
        s = clean_address(sender)
        r = clean_address(recipient)
        if s and r and s != r:
            key = tuple(sorted([s, r]))   # undirected
            counter[key] += 1

    before = len(counter)
    filtered = {k: v for k, v in counter.items() if v >= min_interactions}
    after = len(filtered)

    print(f"[cleaning] Unique pairs before filter : {before}")
    print(f"[cleaning] Unique pairs after  filter : {after}  (min_interactions={min_interactions})")

    edges_weighted = [(u, v, w) for (u, v), w in filtered.items()]
    return edges_weighted
