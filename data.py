"""Shared data loading and splitting, so every model (including DistilBERT) sees the exact same reviews."""
import os
import re

import numpy as np
import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/Ankit152/IMDB-sentiment-analysis/master/IMDB-Dataset.csv"
SEED = 42


def clean(text: str) -> str:
    text = re.sub(r"<br\s*/?>", " ", text)          # 58% of reviews contain HTML line breaks
    return re.sub(r"\s+", " ", text).strip()


def load_split(test_size=0.5, seed=SEED):
    """Deduplicate BEFORE splitting (duplicate reviews would otherwise leak between train and test),
    then a stratified 50/50 split like the original IMDB benchmark."""
    path = "IMDB-Dataset.csv"
    if not os.path.exists(path):
        pd.read_csv(DATA_URL).to_csv(path, index=False)
    df = pd.read_csv(path)
    df["text"] = df["review"].map(clean)
    # clean first, then deduplicate: some reviews differ only in HTML line breaks or spacing
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df["label"] = (df["sentiment"] == "positive").astype("int64")   # explicit: on Windows "int" means int32

    rng = np.random.default_rng(seed)
    test_idx = np.concatenate([
        rng.permutation(np.where(df["label"] == c)[0])[: int(round((df["label"] == c).sum() * test_size))]
        for c in (0, 1)
    ])
    is_test = np.zeros(len(df), dtype=bool)
    is_test[test_idx] = True
    train, test = df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
    return train[["text", "label"]], test[["text", "label"]]


TOKEN_RE = re.compile(r"[a-z0-9']+|[!?]")


def tokenize(text: str):
    """Simple lowercase word tokenizer for the from-scratch transformer."""
    return TOKEN_RE.findall(text.lower())
