# Enron Friend Recommendation System

A graph-based friend recommendation system built on the **Enron Email Dataset**.  
Compares two methods: **Jaccard Similarity** vs **Eigenvector Centrality**.

---

## Problem Statement

In large communication networks it is hard for users to find meaningful new connections.  
This project models the Enron email network as a graph and recommends potential friendships  
by analysing mutual connections and the global importance of users.

---

## Dataset

**Enron Email Dataset** — publicly available on Kaggle.

Download link: https://www.kaggle.com/datasets/wcukierski/enron-email-dataset

- ~500,000 emails between ~150 Enron employees  
- Each email = a directed edge (sender → recipient)  
- Modelled as an **undirected weighted graph** (edge weight = number of emails exchanged)

After downloading, place `emails.csv` inside the `data/` folder.

---

## Methods Compared

| Feature | Jaccard Similarity | Eigenvector Centrality |
|---|---|---|
| Perspective | Local (neighborhood overlap) | Global (network-wide importance) |
| Formula | \|N(A)∩N(B)\| / \|N(A)∪N(B)\| | ec(A) + ec(B) + α·Σec(mutual) |
| Strength | Simple, fast, interpretable | Captures influence of connections |
| Weakness | Ignores node importance | Needs full graph traversal |

---

## Project Structure

```
enron-friend-recommendation/
├── data/
│   └── emails.csv              ← download from Kaggle (not tracked in git)
├── src/
│   ├── data_loader.py          ← load & parse raw emails
│   ├── cleaning.py             ← clean addresses, filter noise
│   ├── graph_builder.py        ← build NetworkX graph, train/test split
│   ├── jaccard.py              ← Jaccard similarity scorer
│   ├── eigenvector.py          ← Eigenvector centrality scorer
│   ├── evaluation.py           ← AUC, Precision@K comparison
│   └── visualizations.py       ← all charts and plots
├── outputs/                    ← generated PNGs saved here
├── notebooks/
│   └── exploration.ipynb       ← EDA notebook
├── main.py                     ← run this
├── requirements.txt
└── README.md
```

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/enron-friend-recommendation.git
cd enron-friend-recommendation

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place emails.csv in data/ folder

# 5. Run
python main.py
```

If `emails.csv` is not found, the script automatically runs on a synthetic graph  
so you can verify everything works before downloading the full dataset.

---

## Evaluation Metrics

- **AUC-ROC** — area under the ROC curve (higher = better)
- **Precision@10** — fraction of top-10 recommendations that are real connections
- **Precision@50** — fraction of top-50 recommendations that are real connections

Evaluation uses a **link-removal strategy**: 10 % of existing edges are held out  
as ground truth and both methods are scored on how well they predict them back.

---

## Results

| Method | AUC | P@10 | P@50 |
|---|---|---|---|
| Jaccard Similarity | — | — | — |
| Eigenvector Centrality | — | — | — |

*(Fill in after running `main.py`)*

---

## Requirements

- Python 3.9+
- networkx · pandas · numpy · matplotlib · scikit-learn
