import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm import tqdm

df = pd.read_csv("yelp_rec_sample.csv")
X = np.load("review_embeddings.npy")

df["idx"] = np.arange(len(df))

# cosine
def cos(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return -1.0
    return float(np.dot(a, b) / (na * nb))

# group reviews per user
user_reviews = defaultdict(list)
for i, row in df.iterrows():
    user_reviews[row["user_id"]].append(i)

# item mean vectors
item_groups = df.groupby("business_id")["idx"].apply(list).to_dict()
item_vecs = {bid: X[idxs].mean(axis=0) for bid, idxs in item_groups.items()}

items = list(item_vecs.keys())

rows = []

for uid, idxs in tqdm(user_reviews.items()):
    if len(idxs) < 3:
        continue

    test_idx = idxs[-1]
    train_idxs = idxs[:-1]

    test_item = df.loc[test_idx, "business_id"]
    uvec = X[train_idxs].mean(axis=0)

    user_mean = df.loc[train_idxs, "stars"].mean()

    scored = []
    for bid in items:
        if bid in df.loc[train_idxs, "business_id"].values:
            continue
        ivec = item_vecs[bid]
        scored.append((bid, cos(uvec, ivec), np.dot(uvec, ivec)))

    scored.sort(key=lambda x: x[1], reverse=True)
    top100 = scored[:100]

    for bid, c, d in top100:
        item_mean = df[df["business_id"] == bid]["stars"].mean()
        label = 1 if bid == test_item else 0

        rows.append({
            "user_id": uid,
            "item_id": bid,
            "cosine": c,
            "dot": d,
            "user_mean": user_mean,
            "item_mean": item_mean,
            "label": label
        })

train_df = pd.DataFrame(rows)
train_df.to_csv("reranker_dataset.csv", index=False)

print("Saved reranker_dataset.csv")