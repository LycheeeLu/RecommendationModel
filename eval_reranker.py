import numpy as np
import pandas as pd
import lightgbm as lgb
from math import log2

# Load the reranker dataset (Top-100 per user with labels)
df = pd.read_csv("reranker_dataset.csv")

# Load trained model
booster = lgb.Booster(model_file="lgb_ranker.txt")

features = ["cosine", "dot", "user_mean", "item_mean"]

# Predict scores
df["pred_score"] = booster.predict(df[features])

# Metrics
def hitrate_at_k(ranks, k):
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)

def ndcg_at_k(ranks, k):
    s = 0.0
    for r in ranks:
        if r is not None and r <= k:
            s += 1.0 / log2(r + 1)
    return s / len(ranks)

K = 10
ranks = []

for uid, group in df.groupby("user_id"):
    g = group.sort_values("pred_score", ascending=False).reset_index(drop=True)

    pos = g.index[g["label"] == 1].tolist()
    if len(pos) == 0:
        continue
    rank = pos[0] + 1  # 1-indexed rank
    ranks.append(rank)

print("Evaluated users:", len(ranks))
print("HitRate@10:", round(hitrate_at_k(ranks, 10), 4))
print("nDCG@10:", round(ndcg_at_k(ranks, 10), 4))

for k in [1, 5, 10, 20]:
    print(f"HitRate@{k}:", round(hitrate_at_k(ranks, k), 4))


# Evaluated users: 579
# HitRate@10: 0.9793
# nDCG@10: 0.8746
# HitRate@1: 0.7617
# HitRate@5: 0.9465
# HitRate@10: 0.9793
# HitRate@20: 0.9948