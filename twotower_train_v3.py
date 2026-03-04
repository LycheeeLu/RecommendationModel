import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cpu")

U = np.load("U_uservec.npy")
V = np.load("V_itemvec.npy")
u_ids = np.load("train_u_triples.npy")
pos_ids = np.load("train_pos_triples.npy")
neg_ids = np.load("train_neg_triples.npy")

U_t = torch.tensor(U, dtype=torch.float32)
V_t = torch.tensor(V, dtype=torch.float32)

class TripleDataset(Dataset):
    def __init__(self, u, p, n):
        self.u = u
        self.p = p
        self.n = n
    def __len__(self):
        return len(self.u)
    def __getitem__(self, idx):
        return int(self.u[idx]), int(self.p[idx]), int(self.n[idx])

loader = DataLoader(TripleDataset(u_ids, pos_ids, neg_ids),
                    batch_size=512, shuffle=True, drop_last=True)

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
    def encode_users(self, x): return self.user_tower(x)
    def encode_items(self, x): return self.item_tower(x)

model = TwoTower().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

print("Training Two-Tower with BPR (hard negatives)...")
for epoch in range(1, 16):
    model.train()
    total = 0.0
    steps = 0

    for u, p, n in loader:
        uvec = U_t[u]
        pvec = V_t[p]
        nvec = V_t[n]

        ue = model.encode_users(uvec)
        pe = model.encode_items(pvec)
        ne = model.encode_items(nvec)

        s_pos = (ue * pe).sum(dim=1)
        s_neg = (ue * ne).sum(dim=1)

        # BPR loss
        loss = -torch.log(torch.sigmoid(s_pos - s_neg) + 1e-8).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()

        total += float(loss.item())
        steps += 1

    print(f"epoch={epoch} loss={total / max(1, steps):.4f}")

torch.save(model.state_dict(), "twotower_bpr.pt")
print("Saved checkpoint: twotower_bpr.pt")