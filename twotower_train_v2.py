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
train_u = np.load("train_u.npy")
train_i = np.load("train_i.npy")

U_t = torch.tensor(U, dtype=torch.float32)
V_t = torch.tensor(V, dtype=torch.float32)

class PairDataset(Dataset):
    def __init__(self, u_ids, i_ids):
        self.u = u_ids
        self.i = i_ids
    def __len__(self):
        return len(self.u)
    def __getitem__(self, idx):
        return int(self.u[idx]), int(self.i[idx])

ds = PairDataset(train_u, train_i)
loader = DataLoader(ds, batch_size=512, shuffle=True, drop_last=True)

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
    def forward(self, u_vec, i_vec):
        return self.user_tower(u_vec), self.item_tower(i_vec)

model = TwoTower().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

tau = 0.07

print("Starting Two-Tower training (v2)...")
for epoch in range(1, 21):
    model.train()
    total_loss = 0.0
    steps = 0

    for u_ids, i_ids in loader:
        u_vec = U_t[u_ids].to(device)
        i_vec = V_t[i_ids].to(device)

        u_emb, v_emb = model(u_vec, i_vec)

        logits = (u_emb @ v_emb.T) / tau
        labels = torch.arange(logits.size(0), device=device)

        loss = F.cross_entropy(logits, labels)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total_loss += float(loss.item())
        steps += 1

    print(f"epoch={epoch} loss={total_loss / max(1, steps):.4f}")

torch.save(model.state_dict(), "twotower_v2.pt")
print("Saved checkpoint: twotower_v2.pt")