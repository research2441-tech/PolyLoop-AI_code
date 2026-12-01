"""Spectral classifiers: PLS-DA, SVM, 1D-CNN, spectral transformer (PolyLoop-ID)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)


class CNN1D(nn.Module):
    def __init__(self, n_cls=6, contam_head=False):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(2, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.cls = nn.Linear(64, n_cls)
        self.reg = nn.Linear(64, 2) if contam_head else None

    def forward(self, x):
        h = self.f(x)
        return h, self.cls(h), (torch.sigmoid(self.reg(h)) if self.reg is not None else None)


class SpecTransformer(nn.Module):
    """Patch-token transformer over the (SNV, derivative) spectral pair."""
    def __init__(self, n_cls=6, L=128, patch=8, d=64, depth=3, heads=4, contam_head=True):
        super().__init__()
        self.patch = patch
        n_tok = L // patch
        self.embed = nn.Linear(2 * patch, d)
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(0.02 * torch.randn(1, n_tok + 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(d)
        self.cls = nn.Linear(d, n_cls)
        self.reg = nn.Linear(d, 2) if contam_head else None

    def forward(self, x):
        b = x.shape[0]
        t = x.unfold(2, self.patch, self.patch)            # b,2,ntok,patch
        t = t.permute(0, 2, 1, 3).reshape(b, t.shape[2], -1)
        t = self.embed(t)
        t = torch.cat([self.cls_tok.expand(b, -1, -1), t], 1) + self.pos
        h = self.norm(self.enc(t)[:, 0])
        return h, self.cls(h), (torch.sigmoid(self.reg(h)) if self.reg is not None else None)


def coral(hs, ht):
    d = hs.shape[1]
    cs = torch.cov(hs.T)
    ct = torch.cov(ht.T)
    return ((cs - ct) ** 2).sum() / (4 * d * d)


def train_deep(arch, Xs, ys, Xt_unl, rng, aug=None, use_coral=False, contam_head=False,
               epochs=30, gamma=1.0, beta=0.5, seed=0, aug_fn=None, feat_fn=None):
    """aug: None | 'physics' | 'generic'. Xs raw spectra, Xt_unl raw unlabeled target spectra."""
    torch.manual_seed(seed)
    model = (SpecTransformer(contam_head=contam_head) if arch == "tf" else CNN1D(contam_head=contam_head))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = Xs.shape[0]
    bs = 128
    steps = epochs * int(np.ceil(n / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
    Ft = torch.from_numpy(feat_fn(Xt_unl)) if use_coral else None
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = Xs[idx]
            xi = None
            if aug is not None:
                # augment 75% of the batch, keep 25% clean
                m = rng.random(len(idx)) < 0.75
                xa, xia = aug_fn(rng, xb[m], aug)
                xb = xb.copy(); xb[m] = xa
                if xia is not None:
                    xi = np.zeros((len(idx), 2), np.float32); xi[m] = xia
            fb = torch.from_numpy(feat_fn(xb))
            yb = torch.from_numpy(ys[idx]).long()
            h, logit, r = model(fb)
            loss = F.cross_entropy(logit, yb, label_smoothing=0.05)
            if contam_head and r is not None and xi is not None:
                loss = loss + beta * F.mse_loss(r, torch.from_numpy(xi))
            if use_coral:
                j = rng.integers(0, Ft.shape[0], len(idx))
                ht, _, _ = model(Ft[j])
                loss = loss + gamma * coral(h, ht)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict_deep(model, X, feat_fn):
    out_p, out_r = [], []
    F_ = torch.from_numpy(feat_fn(X))
    for i in range(0, F_.shape[0], 512):
        _, lg, r = model(F_[i:i + 512])
        out_p.append(torch.softmax(lg, 1).numpy())
        if r is not None:
            out_r.append(r.numpy())
    return np.vstack(out_p), (np.vstack(out_r) if out_r else None)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
