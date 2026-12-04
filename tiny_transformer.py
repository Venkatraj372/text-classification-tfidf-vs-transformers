"""A small transformer encoder for text classification, trained FROM SCRATCH (no pretraining).

tokens -> word embedding + position embedding -> N × [self-attention + feed-forward] -> mean pool -> 2 classes
"""
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import tokenize

PAD, UNK = 0, 1


class Vocab:
    def __init__(self, texts, max_size=20_000, min_freq=2):
        counts = Counter(tok for t in texts for tok in tokenize(t))
        words = [w for w, c in counts.most_common(max_size - 2) if c >= min_freq]
        self.itos = ["<pad>", "<unk>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, texts, max_len=256):
        """Token ids, truncated (keeping the START of the review) and padded to max_len."""
        out = np.zeros((len(texts), max_len), dtype=np.int64)
        for i, t in enumerate(texts):
            ids = [self.stoi.get(tok, UNK) for tok in tokenize(t)[:max_len]]
            out[i, :len(ids)] = ids
        return torch.tensor(out)


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, max_len=256, d_model=64, n_heads=4, n_layers=2, dim_ff=128, dropout=0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d_model)                 # learned positional embeddings
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, 2)

    def forward(self, ids):
        mask = ids == PAD                                         # don't attend to padding
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        x = self.encoder(x, src_key_padding_mask=mask)
        keep = (~mask).unsqueeze(-1).float()
        pooled = (x * keep).sum(1) / keep.sum(1).clamp(min=1)     # mean over real tokens
        return self.out(self.norm(pooled))


class BagOfEmbeddings(nn.Module):
    """Same embeddings, no attention: average the word vectors (a fastText-style baseline)."""

    def __init__(self, vocab_size, d_model=64):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.out = nn.Linear(d_model, 2)

    def forward(self, ids):
        keep = (ids != PAD).unsqueeze(-1).float()
        return self.out((self.tok(ids) * keep).sum(1) / keep.sum(1).clamp(min=1))


def train_model(model, X, y, X_val, y_val, epochs=4, lr=1e-3, batch_size=64, seed=0, log=print):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    history = []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), batch_size):
            idx = order[i:i + batch_size]
            opt.zero_grad()
            F.cross_entropy(model(X[idx]), y[idx]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        acc = evaluate(model, X_val, y_val)
        history.append(acc)
        log(f"      epoch {epoch + 1}: validation accuracy {acc:.4f}")
    return history


@torch.no_grad()
def predict_proba(model, X, batch_size=512):
    model.eval()
    return torch.cat([F.softmax(model(X[i:i + batch_size]), -1)[:, 1] for i in range(0, len(X), batch_size)])


def evaluate(model, X, y):
    return float(((predict_proba(model, X) >= 0.5).long() == y).float().mean())
