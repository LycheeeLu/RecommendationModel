import numpy as np
import pandas as pd
from tqdm import tqdm
from openai import OpenAI

from dotenv import load_dotenv
load_dotenv()



df = pd.read_csv("yelp_rec_sample.csv")
texts = df["text"].tolist()

client = OpenAI()

batch_size = 100
embeddings = []

for i in tqdm(range(0, len(texts), batch_size)):
    batch = texts[i:i+batch_size]
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=batch
    )
    for item in resp.data:
        embeddings.append(item.embedding)

X = np.array(embeddings, dtype=np.float32)
np.save("review_embeddings.npy", X)

print("Saved review_embeddings.npy", X.shape)
