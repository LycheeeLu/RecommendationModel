import numpy as np
import pandas as pd


df = pd.read_csv("yelp_rec_sample.csv")
X = np.load("review_embeddings.npy")

df["idx"] = np.arange(len(df))
# content-based representation - sentence / document aggregation


# item vectors = mean of its review embeddings
item_vecs = {}
for bid, sub in df.groupby("business_id"):
    item_vecs[bid] = X[sub["idx"].values].mean(axis=0)

# user vectors = mean of the user's review embeddings
user_vecs = {}
for uid, sub in df.groupby("user_id"):
    user_vecs[uid] = X[sub["idx"].values].mean(axis=0)

np.save("item_vecs.npy", item_vecs, allow_pickle=True)
np.save("user_vecs.npy", user_vecs, allow_pickle=True)

print("Users:", len(user_vecs), "Items:", len(item_vecs))
print("Saved item_vecs.npy and user_vecs.npy")