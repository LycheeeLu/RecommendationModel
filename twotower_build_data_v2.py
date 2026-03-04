import numpy as np
import pandas as pd
from collections import defaultdict

df = pd.read_csv("yelp_rec_sample.csv")
X = np.load("review_embeddings.npy")  # (N, 1536)
df["idx"] = np.arange(len(df))

# group review indices by user/item
user_to_indices = df.groupby("user_id")["idx"].apply(list).to_dict()
item_to_indices = df.groupby("business_id")["idx"].apply(list).to_dict()

min_hist = 5
eligible_users = [u for u, idxs in user_to_indices.items() if len(idxs) >= min_hist]
print("Eligible users:", len(eligible_users))

# user-level split
rng = np.random.RandomState(42)
rng.shuffle(eligible_users)
split = int(0.8 * len(eligible_users))
train_users = set(eligible_users[:split])
test_users = set(eligible_users[split:])

# item vectors (mean of all reviews in this sampled dataset)
item_vec = {}
for bid, idxs in item_to_indices.items():
    item_vec[bid] = X[idxs].mean(axis=0).astype(np.float32)

# user vectors, and train/test pairs
user_vec = {}
train_pairs = []
test_pairs = []

for uid, idxs in user_to_indices.items():
    if uid not in train_users and uid not in test_users:
        continue
    if len(idxs) < min_hist:
        continue

    idxs_sorted = sorted(idxs)
    test_idx = idxs_sorted[-1]
    train_idxs = idxs_sorted[:-1]

    # user vector from train reviews only
    uvec = X[train_idxs].mean(axis=0).astype(np.float32)
    user_vec[uid] = uvec

    test_item = df.loc[test_idx, "business_id"]
    train_items = df.loc[train_idxs, "business_id"].tolist()

    if uid in train_users:
        # FIX A: use MANY positives per user (not just one)
        for pos_item in train_items:
            train_pairs.append((uid, pos_item))
    else:
        test_pairs.append((uid, test_item))

print("Train pairs:", len(train_pairs))
print("Test pairs:", len(test_pairs))
print("Users with vectors:", len(user_vec))
print("Items with vectors:", len(item_vec))

# ID mappings
uid2id = {u:i for i,u in enumerate(user_vec.keys())}
iid2id = {b:i for i,b in enumerate(item_vec.keys())}

# Save user/item matrices
U = np.stack([user_vec[u] for u in uid2id.keys()])  # (n_users, 1536)
V = np.stack([item_vec[b] for b in iid2id.keys()])  # (n_items, 1536)
np.save("U_uservec.npy", U)
np.save("V_itemvec.npy", V)

# Save train/test pairs as ids
train_u = np.array([uid2id[u] for u, _ in train_pairs if u in uid2id], dtype=np.int64)
train_i = np.array([iid2id[i] for _, i in train_pairs if i in iid2id], dtype=np.int64)

test_u = np.array([uid2id[u] for u, _ in test_pairs if u in uid2id], dtype=np.int64)
test_i = np.array([iid2id[i] for _, i in test_pairs if i in iid2id], dtype=np.int64)

np.save("train_u.npy", train_u)
np.save("train_i.npy", train_i)
np.save("test_u.npy", test_u)
np.save("test_i.npy", test_i)

print("Saved: U_uservec.npy, V_itemvec.npy, train_u.npy, train_i.npy, test_u.npy, test_i.npy")