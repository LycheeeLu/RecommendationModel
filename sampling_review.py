import pandas as pd

file_path = "../YelpJSON/yelp_dataset/yelp_academic_dataset_review.json"

# pool 200k reviews
df = pd.read_json(file_path, lines=True, chunksize=200000)
pool = next(df)[["user_id", "business_id", "text", "stars"]].dropna()

# sift：save users and items with at least 5 reviews
min_user = 5
min_item = 5

u_cnt = pool["user_id"].value_counts()
i_cnt = pool["business_id"].value_counts()

pool = pool[
    pool["user_id"].isin(u_cnt[u_cnt >= min_user].index) &
    pool["business_id"].isin(i_cnt[i_cnt >= min_item].index)
].reset_index(drop=True)

print("After filtering:", len(pool))
print("Users:", pool["user_id"].nunique(), "Items:", pool["business_id"].nunique())

# finally save 20000
n = 20000
if len(pool) < n:
    n = len(pool)

df_small = pool.sample(n, random_state=42).reset_index(drop=True)
df_small.to_csv("yelp_rec_sample.csv", index=False)

print("Saved yelp_rec_sample.csv with rows:", len(df_small))


# after filtering: 25015
# users: 3303 items: 4497
# average 6 reviews per user