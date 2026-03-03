import numpy as np
import pandas as pd
import lightgbm as lgb

df = pd.read_csv("reranker_dataset.csv")

users = df["user_id"].unique()
rng = np.random.RandomState(42)
rng.shuffle(users)

split = int(0.8 * len(users))
train_users = set(users[:split])
test_users = set(users[split:])

train_df = df[df["user_id"].isin(train_users)].copy()
test_df  = df[df["user_id"].isin(test_users)].copy()

print("Users total:", len(users))
print("Train users:", train_df["user_id"].nunique(), "Test users:", test_df["user_id"].nunique())
print("Train rows:", len(train_df), "Test rows:", len(test_df))

features = ["cosine", "dot", "user_mean", "item_mean"]

X_train = train_df[features]
y_train = train_df["label"]

group_train = train_df.groupby("user_id").size().to_list()

ranker = lgb.LGBMRanker(
    objective="lambdarank",
    metric="ndcg",
    ndcg_at=[10],
    learning_rate=0.05,
    num_leaves=31,
    n_estimators=200,
    random_state=42
)

ranker.fit(X_train, y_train, group=group_train)

ranker.booster_.save_model("lgb_ranker_split.txt")
print("Saved model: lgb_ranker_split.txt")

test_df.to_csv("reranker_test_split.csv", index=False)
print("Saved test split: reranker_test_split.csv")