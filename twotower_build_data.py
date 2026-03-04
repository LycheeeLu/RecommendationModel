import numpy as np
import pandas as pd
from collections import defaultdict

# Load data
df = pd.read_csv("yelp_rec_sample.csv")
X = np.load("review_embeddings.npy")  # (N_reviews, 1536)
df["idx"] = np.arange(len(df))

# Group review indices by user/item
user_to_indices = df.groupby("user_id")["idx"].apply(list).to_dict()
item_to_indices = df.groupby("business_id")["idx"].apply(list).to_dict()

# Filter users with enough history
min_hist = 5
users = [u for u, idxs in user_to_indices.items() if len(idxs) >= min_hist]
items = list(item_to_indices.keys())

print("Users eligible:", len(users))
print("Items:", len(items))


rng = np.random.RandomState(42)
rng.shuffle(users)
split = int(0.8 * len(users))
train_users = set(users[:split])
test_users = set(users[split:])

# Build item vectors
item_vec = {}
for bid, idxs in item_to_indices.items():
    item_vec[bid] = X[idxs].mean(axis=0).astype(np.float32)

# For each user: leave-one-out (hold out last interaction as test)
# Build user vector from train interactions only
train_pairs = []  # (uid, pos_item)
test_pairs  = []  # (uid, test_item)
user_vec = {}

for uid, idxs in user_to_indices.items():
    if uid not in train_users and uid not in test_users:
        continue
    if len(idxs) < min_hist:
        continue

    # define holdout = last review row for this user
    idxs_sorted = sorted(idxs)
    test_idx = idxs_sorted[-1]
    train_idxs = idxs_sorted[:-1]

    test_item = df.loc[test_idx, "business_id"]
    train_items = df.loc[train_idxs, "business_id"].tolist()

    # user vector: mean of train review embeddings
    uvec = X[train_idxs].mean(axis=0).astype(np.float32)
    user_vec[uid] = uvec

    # choose one positive item for training (simplest: sample one from train_items)
    pos_item = train_items[-1]

    if uid in train_users:
        train_pairs.append((uid, pos_item))
    else:
        test_pairs.append((uid, test_item))

print("Train pairs:", len(train_pairs))
print("Test pairs:", len(test_pairs))

# Create ID mappings
uid2id = {u:i for i,u in enumerate(user_vec.keys())}
iid2id = {b:i for i,b in enumerate(item_vec.keys())}

# Save numpy arrays
U = np.stack([user_vec[u] for u in uid2id.keys()])  # (n_users, 1536)
V = np.stack([item_vec[b] for b in iid2id.keys()])  # (n_items, 1536)

np.save("U_uservec.npy", U)
np.save("V_itemvec.npy", V)

# Save pairs as integer IDs
train_u = np.array([uid2id[u] for u,_ in train_pairs], dtype=np.int64)
train_i = np.array([iid2id[i] for _,i in train_pairs], dtype=np.int64)

test_u  = np.array([uid2id[u] for u,_ in test_pairs if u in uid2id], dtype=np.int64)
test_i  = np.array([iid2id[i] for _,i in test_pairs if i in iid2id], dtype=np.int64)

np.save("train_u.npy", train_u)
np.save("train_i.npy", train_i)
np.save("test_u.npy", test_u)
np.save("test_i.npy", test_i)

print("Saved: U_uservec.npy, V_itemvec.npy, train_u.npy, train_i.npy, test_u.npy, test_i.npy")