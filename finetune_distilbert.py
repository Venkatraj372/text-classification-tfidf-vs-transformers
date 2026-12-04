"""
Fine-tune PRETRAINED DistilBERT on the same IMDB split as train.py.

Best run on a GPU. Free option: Google Colab -> Runtime -> Change runtime type -> T4 GPU, then:
    !git clone https://github.com/<you>/<this-repo>.git && cd <this-repo>
    !pip install -q transformers
    !python finetune_distilbert.py
Full data, 1 epoch, max 256 tokens: roughly 15-20 minutes on a T4 (choose "T4 GPU", not TPU).
Writes results_distilbert.json.

On your own NVIDIA GPU (e.g. a 4 GB laptop RTX), install the CUDA build of PyTorch first; see README.
If you hit "CUDA out of memory", add --batch-size 8.

On a CPU-only laptop use a subset, e.g.:  python finetune_distilbert.py --train-size 2000 --test-size 2000
(about 20-40 minutes), and note in the README that it used less data.
"""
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


def train_epoch(model, loader, optimizer, scheduler, device, scaler=None):
    model.train()
    use_amp = scaler is not None
    for step, (ids, mask, y) in enumerate(loader):
        ids, mask, y = ids.to(device), mask.to(device), y.to(device)
        # mixed precision on NVIDIA GPUs: ~half the memory, ~2x faster on RTX/T4 cards
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids=ids, attention_mask=mask).logits
            loss = F.cross_entropy(logits.float(), y)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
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
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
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

    tr = TensorDataset(*encode(tokenizer, train["text"], max_len), torch.tensor(train["label"].to_numpy(), dtype=torch.long))
    te = TensorDataset(*encode(tokenizer, test["text"], max_len), torch.tensor(test["label"].to_numpy(), dtype=torch.long))
    tr_loader = DataLoader(tr, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    te_loader = DataLoader(te, batch_size=batch_size * 4)

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * len(tr_loader)
    warmup = max(1, int(0.06 * total_steps))
    # linear warm-up then linear decay: the standard recipe for fine-tuning BERT-style models
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(1, total_steps - warmup))))

    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
    if device == "cpu":
        print("WARNING: no NVIDIA GPU found, training on CPU will be very slow. "
              "On Colab choose a T4 GPU; locally install the CUDA build of PyTorch (see README).")
    else:
        print(f"GPU: {torch.cuda.get_device_name(0)}, mixed precision on")
    t0 = time.time()
    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs} on {device}")
        train_epoch(model, tr_loader, optimizer, scheduler, device, scaler)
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
    parser.add_argument("--batch-size", type=int, default=16, help="use 8 on a 4 GB GPU if you run out of memory")
    parser.add_argument("--output", default="results_distilbert.json",
                        help="results file; use a different name to keep several runs, e.g. results_distilbert_512.json")
    args = parser.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    result = run(model, tokenizer, args.train_size, args.test_size, args.epochs, args.max_len, args.batch_size)
    print(f"\nDistilBERT test accuracy: {result['test_acc']:.4f} "
          f"({result['train_size']:,} train / {result['test_size']:,} test, {result['minutes']} min on {result['device']})")
    result["batch_size"] = args.batch_size
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved {args.output}. Run plot_results.py to add it to the charts.")


if __name__ == "__main__":
    main()
