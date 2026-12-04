
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from data import load_split

MODEL_NAME = "distilbert-base-uncased"


def encode(tokenizer, texts, max_len):
    enc = tokenizer(list(texts), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    for step, (ids, mask, y) in enumerate(loader):
        ids, mask, y = ids.to(device), mask.to(device), y.to(device)
        logits = model(input_ids=ids, attention_mask=mask).logits
        loss = F.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        if step % 100 == 0:
            print(f"   step {step:>5}/{len(loader)}  loss {loss.item():.4f}", flush=True)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for ids, mask, y in loader:
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        correct += int((logits.argmax(-1).cpu() == y).sum())
        total += len(y)
    return correct / total


def run(model, tokenizer, train_size=None, test_size=None, epochs=1, max_len=256, batch_size=16, lr=2e-5, seed=42,
        device=None):
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    train, test = load_split()
    rng = np.random.default_rng(seed)
    if train_size:
        train = train.iloc[rng.permutation(len(train))[:train_size]]
    if test_size:
        test = test.iloc[rng.permutation(len(test))[:test_size]]

    tr = TensorDataset(*encode(tokenizer, train["text"], max_len), torch.tensor(train["label"].to_numpy()))
    te = TensorDataset(*encode(tokenizer, test["text"], max_len), torch.tensor(test["label"].to_numpy()))
    tr_loader = DataLoader(tr, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    te_loader = DataLoader(te, batch_size=batch_size * 4)

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * len(tr_loader)
    warmup = max(1, int(0.06 * total_steps))
    # linear warm-up then linear decay: the standard recipe for fine-tuning BERT-style models
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(1, total_steps - warmup))))

    t0 = time.time()
    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs} on {device}")
        train_epoch(model, tr_loader, optimizer, scheduler, device)
    acc = evaluate(model, te_loader, device)
    return {"model": MODEL_NAME, "train_size": len(train), "test_size": len(test), "epochs": epochs,
            "max_len": max_len, "lr": lr, "test_acc": round(acc, 4), "minutes": round((time.time() - t0) / 60, 1),
            "device": device}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-size", type=int, default=None, help="subsample training reviews (CPU runs)")
    parser.add_argument("--test-size", type=int, default=None, help="subsample test reviews (CPU runs)")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=256)
    args = parser.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    result = run(model, tokenizer, args.train_size, args.test_size, args.epochs, args.max_len)
    print(f"\nDistilBERT test accuracy: {result['test_acc']:.4f} "
          f"({result['train_size']:,} train / {result['test_size']:,} test, {result['minutes']} min on {result['device']})")
    with open("results_distilbert.json", "w") as f:
        json.dump(result, f, indent=2)
    print("Saved results_distilbert.json. Re-run train.py to add it to the learning-curve plot.")


if __name__ == "__main__":
    main()
