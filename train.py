"""
Day 9 of 30 Days of AI: sentiment classification on 50,000 IMDB movie reviews.

1. TF-IDF baselines: Naive Bayes and logistic regression (unigrams vs unigrams + bigrams)
2. How much data does each need? Learning curve
3. Neural models trained FROM SCRATCH: bag of embeddings vs a small transformer
4. What TF-IDF learned (top words) and where it fails (error analysis)

The pretrained transformer (DistilBERT) is in finetune_distilbert.py: run it on a GPU
(e.g. free Google Colab) and it writes results_distilbert.json for the comparison.

Run:  python train.py   (about 10 minutes on a laptop CPU)
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from data import load_split
from tiny_transformer import BagOfEmbeddings, TinyTransformer, Vocab, predict_proba, train_model

SEED = 42
torch.manual_seed(SEED)


def tfidf_lr(ngrams=(1, 2), C=None):
    model = LogisticRegression(C=C or 1.0, max_iter=2000)
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=ngrams, min_df=2, max_df=0.9, sublinear_tf=True)),
        ("model", model),
    ])


def main():
    os.makedirs("plots", exist_ok=True)
    train, test = load_split()
    Xtr, ytr, Xte, yte = train["text"].tolist(), train["label"].to_numpy(), test["text"].tolist(), test["label"].to_numpy()
    print(f"IMDB: {len(train) + len(test):,} unique reviews -> {len(train):,} train / {len(test):,} test "
          f"(50% positive)\n")
    results = {"n_train": len(train), "n_test": len(test)}

    # ---------------- 1. TF-IDF baselines ----------------
    print("1) Classic baselines")
    rows = []
    t0 = time.time()
    nb = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9)), ("model", MultinomialNB())])
    nb.fit(Xtr, ytr)
    rows.append({"model": "TF-IDF (1-2 grams) + Naive Bayes", "test_acc": float((nb.predict(Xte) == yte).mean()),
                 "seconds": round(time.time() - t0)})

    t0 = time.time()
    uni = tfidf_lr(ngrams=(1, 1)).fit(Xtr, ytr)
    rows.append({"model": "TF-IDF (words) + logistic regression", "test_acc": float((uni.predict(Xte) == yte).mean()),
                 "seconds": round(time.time() - t0)})

    t0 = time.time()
    search = GridSearchCV(tfidf_lr(ngrams=(1, 2)), {"model__C": [1, 4, 16]},
                          cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=-1).fit(Xtr, ytr)
    best_lr = search.best_estimator_
    best_C = search.best_params_["model__C"]
    rows.append({"model": f"TF-IDF (words + bigrams) + logistic regression (C={best_C})",
                 "test_acc": float((best_lr.predict(Xte) == yte).mean()), "seconds": round(time.time() - t0)})
    n_features = len(best_lr.named_steps["tfidf"].vocabulary_)
    for r in rows:
        print(f"   {r['model']:<60}{r['test_acc']:.4f}   ({r['seconds']} s)")
    print(f"   Best TF-IDF vocabulary: {n_features:,} words and word pairs")

    # ---------------- 2. learning curve ----------------
    print("\n2) Learning curve: TF-IDF + logistic regression")
    rng = np.random.default_rng(SEED)
    curve = []
    for n in [250, 1000, 4000, 12000, len(Xtr)]:
        idx = rng.permutation(len(Xtr))[:n]
        m = tfidf_lr(ngrams=(1, 2), C=best_C).fit([Xtr[i] for i in idx], ytr[idx])
        acc = float((m.predict(Xte) == yte).mean())
        curve.append({"train_size": n, "test_acc": round(acc, 4)})
        print(f"   {n:>6,} reviews -> {acc:.4f}")
    results["learning_curve_tfidf"] = curve

    # ---------------- 3. neural models from scratch ----------------
    print("\n3) Neural models trained from scratch (no pretraining)")
    vocab = Vocab(Xtr)
    ids_tr, ids_te = vocab.encode(Xtr), vocab.encode(Xte)
    y_tr_t, y_te_t = torch.tensor(ytr, dtype=torch.long), torch.tensor(yte, dtype=torch.long)
    # hold out 2,000 training reviews for monitoring; the models never train on them
    perm = torch.tensor(np.random.default_rng(1).permutation(len(Xtr)))
    val, fit_idx = perm[:2000], perm[2000:]
    neural = {}
    for name, model, epochs in [
        ("Bag of embeddings (no attention)", BagOfEmbeddings(len(vocab)), 6),
        ("Tiny transformer (2 layers, 4 heads, d=64)", TinyTransformer(len(vocab)), 4),
    ]:
        print(f"   {name}: {sum(p.numel() for p in model.parameters()):,} params, vocab {len(vocab):,}, "
              f"first 256 tokens per review")
        t0 = time.time()
        train_model(model, ids_tr[fit_idx], y_tr_t[fit_idx], ids_tr[val], y_tr_t[val], epochs=epochs, seed=SEED)
        p = predict_proba(model, ids_te).numpy()
        acc = float(((p >= 0.5).astype(int) == yte).mean())
        neural[name] = acc
        rows.append({"model": f"{name} [from scratch]", "test_acc": acc, "seconds": round(time.time() - t0),
                     "params": sum(p.numel() for p in model.parameters())})
        print(f"   -> TEST {acc:.4f} ({round(time.time() - t0)} s)")

    # ---------------- 4. what did TF-IDF learn, and where does it fail? ----------------
    vec, clf = best_lr.named_steps["tfidf"], best_lr.named_steps["model"]
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    top_pos = [(names[i], round(float(clf.coef_[0][i]), 2)) for i in order[::-1][:15]]
    top_neg = [(names[i], round(float(clf.coef_[0][i]), 2)) for i in order[:15]]
    print("\n4) Strongest positive words: " + ", ".join(w for w, _ in top_pos[:10]))
    print("   Strongest negative words: " + ", ".join(w for w, _ in top_neg[:10]))

    p_lr = best_lr.predict_proba(Xte)[:, 1]
    wrong = np.where((p_lr >= 0.5).astype(int) != yte)[0]
    confident_wrong = wrong[np.argsort(-np.abs(p_lr[wrong] - 0.5))][:8]
    examples = [{"true": "positive" if yte[i] else "negative", "p_positive": round(float(p_lr[i]), 3),
                 "text": Xte[i][:400]} for i in confident_wrong]
    neg_words = ["not", "no", "never", "n't"]
    has_negation = np.array([any(f" {w} " in f" {t.lower()} " for w in ["not", "no", "never"]) for t in Xte])
    long_review = np.array([len(t.split()) > 400 for t in Xte])
    err = (p_lr >= 0.5).astype(int) != yte
    print(f"   Error rate: {err.mean():.1%} overall | reviews over 400 words {err[long_review].mean():.1%} | "
          f"short reviews {err[~long_review].mean():.1%}")
    bigram_examples = {w: round(float(clf.coef_[0][vec.vocabulary_[w]]), 2)
                       for w in ["not good", "not bad", "good", "bad", "worst", "must see", "waste of"]
                       if w in vec.vocabulary_}
    print("   Bigrams handle simple negation: " + ", ".join(f"'{w}' {v:+.2f}" for w, v in bigram_examples.items()))

    results.update({
        "models": [{**r, "test_acc": round(r["test_acc"], 4)} for r in rows],
        "tfidf_best_C": best_C, "tfidf_vocabulary": n_features,
        "top_positive_terms": top_pos, "top_negative_terms": top_neg, "negation_terms": bigram_examples,
        "error_rate_long_reviews": round(float(err[long_review].mean()), 4),
        "error_rate_other_reviews": round(float(err[~long_review].mean()), 4),
        "confident_mistakes": examples,
    })

    # ---------------- plots ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, terms, colour, title in [(axes[0], top_pos, "#55A868", "→ positive"), (axes[1], top_neg, "#C44E52", "→ negative")]:
        ax.barh([w for w, _ in terms][::-1], [abs(v) for _, v in terms][::-1], color=colour)
        ax.set_title(f"Strongest TF-IDF terms {title}")
        ax.set_xlabel("|logistic regression weight|")
    fig.tight_layout()
    fig.savefig("plots/top_words.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot([c["train_size"] for c in curve], [c["test_acc"] for c in curve], "o-", label="TF-IDF + logistic regression")
    tiny_acc = neural["Tiny transformer (2 layers, 4 heads, d=64)"]
    ax.scatter([len(Xtr)], [tiny_acc], marker="s", s=60, color="#C44E52", zorder=3,
               label=f"Tiny transformer from scratch ({tiny_acc:.1%})")
    if os.path.exists("results_distilbert.json"):
        db = json.load(open("results_distilbert.json"))
        ax.scatter([db["train_size"]], [db["test_acc"]], marker="*", s=180, color="#8172B3", zorder=3,
                   label=f"Pretrained DistilBERT, fine-tuned ({db['test_acc']:.1%})")
    ax.set_xscale("log")
    ax.set_xlabel("Training reviews")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy vs amount of labelled data")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig("plots/learning_curve.png", dpi=150)
    plt.close(fig)

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results.json and plots/")


if __name__ == "__main__":
    main()
