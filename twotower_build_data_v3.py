import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm import tqdm

SEED = 42
rng = np.random.RandomState(SEED)

df = pd.read_csv("yelp_rec_sample.csv")
X = np.load("review_embeddings.npy")
df["idx"] = np.arange(len(df))

# groups
user_to_indices = df.groupby("user_id")["idx"].apply(list).to_dict()
item_to_indices = df.groupby("business_id")["idx"].apply(list).to_dict()

min_hist = 5
eligible_users = [u for u, idxs in user_to_indices.items() if len(idxs) >= min_hist]
print("Eligible users:", len(eligible_users))

# user split
rng.shuffle(eligible_users)
split = int(0.8 * len(eligible_users))
train_users = set(eligible_users[:split])
test_users = set(eligible_users[split:])

# build item vectors
item_ids = list(item_to_indices.keys())
item_vecs = {}
for bid, idxs in item_to_indices.items():
    item_vecs[bid] = X[idxs].mean(axis=0).astype(np.float32)

# build user vectors + train positives + test holdout
user_vecs = {}
train_pos = defaultdict(list)  # uid -> list of positive items (train only)
test_holdout = []              # list of (uid, test_item)

for uid, idxs in user_to_indices.items():
    if uid not in train_users and uid not in test_users:
        continue
    if len(idxs) < min_hist:
        continue

    idxs_sorted = sorted(idxs)
    test_idx = idxs_sorted[-1]
    train_idxs = idxs_sorted[:-1]

    uvec = X[train_idxs].mean(axis=0).astype(np.float32)
    user_vecs[uid] = uvec

    test_item = df.loc[test_idx, "business_id"]
    train_items = df.loc[train_idxs, "business_id"].tolist()

    if uid in train_users:
        train_pos[uid] = train_items
    else:
        test_holdout.append((uid, test_item))

print("Train users:", len(train_pos), "Test users:", len(test_holdout))
print("Items:", len(item_vecs))

# normalize vectors for cosine retrieval
def normalize(v):
    n = np.linalg.norm(v)
    return v if n == 0 else v / n

item_mat = np.stack([normalize(item_vecs[i]) for i in item_ids]).astype(np.float32)
item_id_to_col = {bid: j for j, bid in enumerate(item_ids)}

# for each train user: get hard negative pool = top200 by cosine excluding positives
hard_pools = {}
TOPN = 200

for uid, pos_items in tqdm(train_pos.items(), desc="Building hard pools"):
    u = normalize(user_vecs[uid]).astype(np.float32)
    scores = item_mat @ u  # (n_items,)
    top_idx = np.argpartition(scores, -TOPN)[-TOPN:]
    # sort them
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

    pos_set = set(pos_items)
    pool = [item_ids[j] for j in top_idx if item_ids[j] not in pos_set]
    if len(pool) == 0:
        pool = [item_ids[j] for j in top_idx]  # fallback
    hard_pools[uid] = pool

# Create ID mappings
uid_list = list(user_vecs.keys())
uid2id = {u:i for i,u in enumerate(uid_list)}
iid2id = {b:i for i,b in enumerate(item_ids)}

U = np.stack([user_vecs[u] for u in uid_list]).astype(np.float32)
V = np.stack([item_vecs[b] for b in item_ids]).astype(np.float32)

np.save("U_uservec.npy", U)
np.save("V_itemvec.npy", V)
np.save("uid_list.npy", np.array(uid_list, dtype=object), allow_pickle=True)
np.save("item_ids.npy", np.array(item_ids, dtype=object), allow_pickle=True)

# Build training triples
triples_u = []
triples_pos = []
triples_neg = []

for uid, pos_items in train_pos.items():
    pool = hard_pools[uid]
    for pos in pos_items:
        # sample one hard negative per positive (you can increase later)
        neg = pool[rng.randint(len(pool))]
        triples_u.append(uid2id[uid])
        triples_pos.append(iid2id[pos])
        triples_neg.append(iid2id[neg])

triples_u = np.array(triples_u, dtype=np.int64)
triples_pos = np.array(triples_pos, dtype=np.int64)
triples_neg = np.array(triples_neg, dtype=np.int64)

np.save("train_u_triples.npy", triples_u)
np.save("train_pos_triples.npy", triples_pos)
np.save("train_neg_triples.npy", triples_neg)

# Save test pairs
test_u = np.array([uid2id[u] for u,_ in test_holdout if u in uid2id], dtype=np.int64)
test_i = np.array([iid2id[i] for _,i in test_holdout if i in iid2id], dtype=np.int64)
np.save("test_u.npy", test_u)
np.save("test_i.npy", test_i)

print("Training triples:", len(triples_u))
print("Test pairs:", len(test_u))