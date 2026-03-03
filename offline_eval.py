import numpy as np
import pandas as pd
from collections import defaultdict



df = pd.read_csv("yelp_rec_sample.csv")
print(df.columns)
#df["date"] = pd.to_datetime(df["date"])
#df = df.sort_values(["user_id", "date"]).reset_index(drop=True)
X = np.load("review_embeddings.npy")

# cosine
def cos(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return -1.0
    return float(np.dot(a, b) / (na * nb))

# group by user
user_reviews = defaultdict(list)
for i, row in df.iterrows():
    user_reviews[row["user_id"]].append(i)

# precompute item mean vectors
df["idx"] = np.arange(len(df))
item_groups = df.groupby("business_id")["idx"].apply(list).to_dict()
item_vecs = {bid: X[idxs].mean(axis=0) for bid, idxs in item_groups.items()}

items = list(item_vecs.keys())

def hitrate_at_k(ranks, k):
    return sum(1 for r in ranks if r <= k) / len(ranks)

def ndcg_at_k(ranks, k):
    import math
    s = 0.0
    for r in ranks:
        if r <= k:
            s += 1.0 / math.log2(r + 1)
    return s / len(ranks)

K = 10
ranks = []

for uid, idxs in user_reviews.items():
    if len(idxs) < 3:
        continue

    # hold out the last one as test
    test_idx = idxs[-1]
    train_idxs = idxs[:-1]

    test_item = df.loc[test_idx, "business_id"]

    # user vector from train reviews only
    uvec = X[train_idxs].mean(axis=0)

    # rank all items (excluding ones already interacted in train)
    train_items = set(df.loc[train_idxs, "business_id"].tolist())

    scored = []
    for bid in items:
        if bid in train_items:
            continue
        scored.append((bid, cos(uvec, item_vecs[bid])))

    scored.sort(key=lambda x: x[1], reverse=True)

    # find rank of test_item
    rank = None
    for j, (bid, _) in enumerate(scored, start=1):
        if bid == test_item:
            rank = j
            break
    if rank is not None:
        ranks.append(rank)

print("Evaluated users:", len(ranks))
print("HitRate@10:", round(hitrate_at_k(ranks, 10), 4))
print("nDCG@10:", round(ndcg_at_k(ranks, 10), 4))



#Evaluated users: 2956
#HitRate@10: 0.0376
#nDCG@10: 0.0201

#further training with neural network is possible ...
#only focus on some area
# why we used it this way/ that way/.. etc. how my decision affect the final result
# formula should be concluded
