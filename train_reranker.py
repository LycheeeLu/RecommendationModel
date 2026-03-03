import lightgbm as lgb
import pandas as pd
import numpy as np

df = pd.read_csv("reranker_dataset.csv")

features = ["cosine", "dot", "user_mean", "item_mean"]
X = df[features]
y = df["label"]

# group size per user
group = df.groupby("user_id").size().to_list()

ranker = lgb.LGBMRanker(
    objective="lambdarank",
    metric="ndcg",
    ndcg_at=[10],
    learning_rate=0.05,
    num_leaves=31,
    n_estimators=200,
    random_state=42
)

ranker.fit(X, y, group=group)

ranker.booster_.save_model("lgb_ranker.txt")

print("Model trained and saved.")