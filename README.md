# 🤝 Friend Recommendation System — Enron Dataset

A graph-based recommendation system that predicts potential connections using the **Enron Email Dataset**, comparing:

- **Jaccard Similarity (local)**
- **Eigenvector Centrality (global)**

---

## 📌 Overview

Large networks make it hard to discover meaningful connections.  
This project models email interactions as a graph and predicts new links using local vs global methods.

---

## 📊 Dataset

- ~500K emails (1999–2002)  
- ~150 users  
- Source: Kaggle (Enron Email Dataset)  

> Download `emails.csv` and place it in `data/`

---

## 🧠 Graph Model

- Nodes → Users  
- Edges → Email interactions  
- Weight → Email count  
- Type → Undirected, weighted  

**Final Graph:** 3,939 nodes | 7,185 edges  

---

## ⚙️ Methods

**Jaccard Similarity**
\[
J(A,B) = \frac{|N(A)\cap N(B)|}{|N(A)\cup N(B)|}
\]
- Fast, local  
- ❌ Poor ranking (many ties)

**Eigenvector Centrality**
- Global influence-based scoring  
- Inspired by PageRank  
- ✅ Better ranking

---

## 🧪 Evaluation

- Remove 10% edges (ground truth)  
- Predict missing links  
- Metrics: **AUC-ROC, Precision@K**

---

## 📈 Results

| Method | AUC | P@50 |
|--------|-----|------|
| Jaccard | 0.37 | 0.00 |
| **Eigenvector** | **0.54** | **0.04** |

**Conclusion:**  
Eigenvector Centrality outperforms Jaccard by leveraging global network structure.

---

## 📁 Structure


enron-friend-recommendation/
├── data/
├── src/
├── outputs/
├── notebooks/
├── main.py


---

## 🚀 Setup

```bash
git clone https://github.com/YOUR_USERNAME/enron-friend-recommendation.git
cd enron-friend-recommendation

python -m venv venv
pip install -r requirements.txt
python main.py

🛠️ Tech Stack

Python, NetworkX, Pandas, NumPy, Matplotlib, Scikit-learn

