import numpy as np

X = np.load("review_embeddings.npy")

print(X.shape)
print(X.dtype)
print("min / max:", X.min(), X.max())
