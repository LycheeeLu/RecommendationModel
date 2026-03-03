import numpy as np
import pandas as pd

df = pd.read_csv("yelp_rec_sample.csv")
X = np.load("review_embeddings.npy")

df["idx"] = np.arange(len(df))

# business
bids = []
B = []
for bid, sub in df.groupby("business_id"):
    bids.append(bid)
    B.append(X[sub["idx"].values].mean(axis=0))

B = np.vstack(B).astype(np.float32)
np.save("item_matrix.npy", B)
np.save("item_ids.npy", np.array(bids, dtype=object))

# user
uids = []
U = []
for uid, sub in df.groupby("user_id"):
    uids.append(uid)
    U.append(X[sub["idx"].values].mean(axis=0))

U = np.vstack(U).astype(np.float32)
np.save("user_matrix.npy", U)
np.save("user_ids.npy", np.array(uids, dtype=object))

print("Saved user_matrix.npy", U.shape, "item_matrix.npy", B.shape)
