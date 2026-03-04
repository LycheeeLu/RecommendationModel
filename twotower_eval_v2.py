import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import log2

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cpu")

U = np.load("U_uservec.npy")
V = np.load("V_itemvec.npy")
test_u = np.load("test_u.npy")
test_i = np.load("test_i.npy")

U_t = torch.tensor(U, dtype=torch.float32).to(device)
V_t = torch.tensor(V, dtype=torch.float32).to(device)

class Tower(nn.Module):
    def __init__(self, in_dim=1536, hidden=256, out_dim=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )
    def forward(self, x):
        x = self.net(x)
        return F.normalize(x, dim=-1)

class TwoTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.user_tower = Tower()
        self.item_tower = Tower()
    def encode_users(self, U):
        return self.user_tower(U)
    def encode_items(self, V):
        return self.item_tower(V)

model = TwoTower().to(device)
model.load_state_dict(torch.load("twotower_v2.pt", map_location=device))
model.eval()

with torch.no_grad():
    item_emb = model.encode_items(V_t)  # (n_items, d)

def hitrate_at_k(ranks, k):
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)

def ndcg_at_k(ranks, k):
    s = 0.0
    for r in ranks:
        if r is not None and r <= k:
            s += 1.0 / log2(r + 1)
    return s / len(ranks)

ranks = []

with torch.no_grad():
    for u_id, true_i in zip(test_u, test_i):
        u_emb = model.encode_users(U_t[u_id:u_id+1])  # (1, d)
        scores = (u_emb @ item_emb.T).squeeze(0)      # (n_items,)
        sorted_idx = torch.argsort(scores, descending=True)

        pos = (sorted_idx == int(true_i)).nonzero(as_tuple=False)
        if len(pos) == 0:
            continue
        ranks.append(int(pos[0].item()) + 1)

print("Evaluated users:", len(ranks))
for k in [1, 5, 10, 20]:
    print(f"HitRate@{k}:", round(hitrate_at_k(ranks, k), 4))
print("nDCG@10:", round(ndcg_at_k(ranks, 10), 4))


#Evaluated users: 413
#HitRate@1: 0.0048
#HitRate@5: 0.0169
#HitRate@10: 0.0339
#HitRate@20: 0.0726
#nDCG@10: 0.0165