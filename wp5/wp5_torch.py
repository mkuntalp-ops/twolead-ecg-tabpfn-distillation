"""WP5 MLP student. With the defaults (width (128, 64), lr 1e-3, weight decay 1e-3, dropout 0, no class weights) it is
the WP3 / Phase 3B procedure of wp3_teacher_mlp.train_mlp: same architecture and parameter order, same Adam
settings, same minibatch generator (seed*10000 + fold*1000 + epoch), early stopping on student-val Macro F1 (patience
15), best epoch restored. The deterministic pre-check (wp5_precheck.py) compares this code with stored WP3 output.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

K = 5


def as_t(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


class MLP(nn.Module):
    def __init__(self, in_features=50, h1=128, h2=64, num_classes=K, dropout=0.0):
        super().__init__()
        layers = [nn.Linear(in_features, h1), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers += [nn.Linear(h1, h2), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(h2, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def init_state(init_seed: int, h1=128, h2=64, dropout=0.0) -> dict:
    """WP3: torch.manual_seed(seed*1000 + fold) immediately before constructing the network."""
    torch.manual_seed(init_seed)
    return {k: v.clone() for k, v in MLP(h1=h1, h2=h2, dropout=dropout).state_dict().items()}


def train_mlp(state, X_tr, Q, X_val, y_val, X_te, seed, fold, h1=128, h2=64, dropout=0.0, lr=1e-3,
              weight_decay=1e-3, class_weights=None, dropout_seed=None, batch_size=64, max_epochs=200, patience=15):
    """Returns (val_probs, test_probs, best_epoch). class_weights (length K) weight each example by the weight of its
    reference class, normalized per minibatch as in torch's weighted cross-entropy (used only with hard labels)."""
    model = MLP(h1=h1, h2=h2, dropout=dropout); model.load_state_dict(state)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if dropout > 0:  # dropout masks come from the global generator; fix it so every arm is reproducible
        torch.manual_seed(dropout_seed)
    w_ex = None
    if class_weights is not None:
        w_ex = as_t(np.asarray(class_weights)[Q.argmax(1)])
    ds = TensorDataset(as_t(X_tr), as_t(Q), w_ex if w_ex is not None else torch.ones(len(X_tr)))
    Xv = as_t(X_val)
    best_f1, best_state, best_epoch, wait = -1.0, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        g = torch.Generator(); g.manual_seed(seed * 10000 + fold * 1000 + epoch)
        for bx, bq, bw in DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g):
            opt.zero_grad()
            per = -torch.sum(bq * F.log_softmax(model(bx), 1), 1)
            loss = torch.mean(per) if w_ex is None else torch.sum(bw * per) / torch.sum(bw)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vf1 = f1_score(y_val, model(Xv).argmax(1).numpy(), average="macro", zero_division=0)
        if vf1 > best_f1:
            best_f1, best_epoch, wait = vf1, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        return F.softmax(model(Xv), 1).numpy(), F.softmax(model(as_t(X_te)), 1).numpy(), best_epoch
