import pandas as pd
import lightgbm as lgb
from math import log2

# Load test split
df = pd.read_csv("reranker_test_split.csv")

booster = lgb.Booster(model_file="lgb_ranker_split.txt")

features = ["cosine", "dot", "user_mean", "item_mean"]

df["pred_score"] = booster.predict(df[features])

def hitrate_at_k(ranks, k):
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)

def ndcg_at_k(ranks, k):
    s = 0.0
    for r in ranks:
        if r is not None and r <= k:
            s += 1.0 / log2(r + 1)
    return s / len(ranks)

ranks = []
for uid, group in df.groupby("user_id"):
    g = group.sort_values("pred_score", ascending=False).reset_index(drop=True)
    pos = g.index[g["label"] == 1].tolist()
    if not pos:
        continue
    ranks.append(pos[0] + 1)

print("Evaluated users:", len(ranks))
for k in [1, 5, 10, 20]:
    print(f"HitRate@{k}:", round(hitrate_at_k(ranks, k), 4))
print("nDCG@10:", round(ndcg_at_k(ranks, 10), 4))


# Evaluated users: 113
# HitRate@1: 0.0177
# HitRate@5: 0.0885
# HitRate@10: 0.177
# HitRate@20: 0.2832
# nDCG@10: 0.0775