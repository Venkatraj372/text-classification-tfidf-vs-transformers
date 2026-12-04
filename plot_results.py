"""Redraw the comparison charts from saved results (no retraining).

After running finetune_distilbert.py, run:  python plot_results.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    r = json.load(open("results.json"))
    # every DistilBERT run: results_distilbert.json, results_distilbert_512.json, ...
    runs = sorted((json.load(open(p)) for p in glob.glob("results_distilbert*.json")), key=lambda run: run["test_acc"])
    label = lambda r: f"DistilBERT, fine-tuned ({r['max_len']} tokens, {r['epochs']} epoch{'s' if r['epochs'] > 1 else ''})"
    curve = r["learning_curve_tfidf"]
    tiny = next(m for m in r["models"] if m["model"].startswith("Tiny transformer"))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot([c["train_size"] for c in curve], [c["test_acc"] for c in curve], "o-", label="TF-IDF + logistic regression")
    ax.scatter([r["n_train"]], [tiny["test_acc"]], marker="s", s=60, color="#C44E52", zorder=3,
               label=f"Tiny transformer from scratch ({tiny['test_acc']:.1%})")
    for run, colour in zip(runs, ["#B39DDB", "#8172B3", "#5E35B1"]):
        ax.scatter([run["train_size"]], [run["test_acc"]], marker="*", s=200, color=colour, zorder=3,
                   label=f"{label(run)}: {run['test_acc']:.1%}")
    ax.set_xscale("log")
    ax.set_xlabel("Training reviews")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy vs amount of labelled data")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig("plots/learning_curve.png", dpi=150)
    plt.close(fig)

    models = [(m["model"].split(" [")[0].replace(" (C=16)", ""), m["test_acc"]) for m in r["models"]]
    for run in runs:
        models.append((label(run), run["test_acc"]))
    models.sort(key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    colours = ["#8172B3" if "DistilBERT" in n else "#C44E52" if "transformer" in n.lower()
               else "#DD8452" if "embeddings" in n else "#4C72B0" for n, _ in models]
    bars = ax.barh([n for n, _ in models], [a for _, a in models], color=colours)
    for b, (_, a) in zip(bars, models):
        ax.text(a + 0.002, b.get_y() + b.get_height() / 2, f"{a:.1%}", va="center", fontsize=9)
    ax.set_xlim(0.8, 0.97)
    ax.set_xlabel("Test accuracy (24,789 IMDB reviews)")
    ax.set_title("Sentiment classification: which model wins?")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig("plots/model_comparison.png", dpi=150)
    plt.close(fig)
    print(f"Saved plots/learning_curve.png and plots/model_comparison.png ({len(runs)} DistilBERT run(s))")


if __name__ == "__main__":
    main()
