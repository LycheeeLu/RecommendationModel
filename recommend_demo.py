import numpy as np
import pandas as pd

df = pd.read_csv("yelp_rec_sample.csv")
user_vecs = np.load("user_vecs.npy", allow_pickle=True).item()
item_vecs = np.load("item_vecs.npy", allow_pickle=True).item()

# cosine similarity
def cos(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return -1.0
    return float(np.dot(a, b) / (na * nb))

# pick a user to demo
demo_user = df["user_id"].value_counts().index[0]
user_hist = set(df[df["user_id"] == demo_user]["business_id"].tolist())

scores = []
uvec = user_vecs[demo_user]

for bid, ivec in item_vecs.items():
    if bid in user_hist:
        continue
    scores.append((bid, cos(uvec, ivec)))

scores.sort(key=lambda x: x[1], reverse=True)
top10 = scores[:10]

print("Demo user:", demo_user)
print("Top-10 recommendations (business_id, score):")
for bid, s in top10:
    print(bid, round(s, 4))
