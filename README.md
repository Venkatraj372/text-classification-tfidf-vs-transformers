# Day 9 / 30 — Text Classification: TF-IDF vs Transformers

Sentiment analysis on **49,578 IMDB movie reviews**: is a review positive or negative? Classic TF-IDF models against neural networks, including a transformer trained from scratch and a pretrained, fine-tuned DistilBERT.

The question behind it: **when a transformer wins, is it the architecture or the pretraining?**

Part of my **30 Days of AI** series. Previous: [Day 7 neural net from scratch](https://github.com/Venkatraj372/neural-network-from-scratch) · [Day 8 CNNs & transfer learning](https://github.com/Venkatraj372/cnn-transfer-learning-pytorch) · [all repos](https://github.com/Venkatraj372?tab=repositories)

## Results (test set: 24,789 reviews, 50% positive)

![Model comparison](plots/model_comparison.png)

| Model | Test accuracy | Training time (2-core CPU) |
|---|---|---|
| TF-IDF (words + bigrams) + Naive Bayes | 88.2% | 21 s |
| TF-IDF (words) + logistic regression | 89.2% | 5 s |
| **TF-IDF (words + bigrams) + logistic regression** | **90.8%** | 77 s, including a 3-fold grid search |
| Bag of word embeddings, trained from scratch | 87.7% | 12 s |
| Small transformer (2 layers, 4 heads), trained from scratch | 85.5% | 23 min |
| DistilBERT, pretrained + fine-tuned | *run `finetune_distilbert.py`* | GPU recommended |

**The transformer trained from scratch came last.** It took 23 minutes and scored 5 points below a logistic regression that trains in about a minute. With ~23,000 labelled reviews, it has to learn the meaning of English from scratch, and that isn't enough data. TF-IDF builds in a strong, simple assumption (sentiment ≈ which words appear) that suits this task well.

Pretrained models like DistilBERT have already read billions of words before seeing a single review, and fine-tuning only adapts that knowledge. That's the same lesson as Day 8: **pretraining is what makes transfer work.**

> **DistilBERT:** my cloud workspace can't download pretrained models from Hugging Face, so `finetune_distilbert.py` is built to run on a free Google Colab GPU, on exactly the same train/test split (steps below). The script is tested end-to-end in `test_text.py` with a tiny, randomly initialised DistilBERT built locally.

## How much labelled data does TF-IDF need?

![Learning curve](plots/learning_curve.png)

| Training reviews | 250 | 1,000 | 4,000 | 12,000 | 24,789 |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 78.3% | 85.2% | 88.0% | 89.9% | 90.8% |

Most of the gain comes from the first few thousand reviews: 1,000 reviews already reach 85%. After that, each doubling adds about a point.

## What TF-IDF learned

![Top words](plots/top_words.png)

The strongest words are exactly what you'd expect: *great, excellent, perfect, loved* vs *worst, awful, boring, waste*. One quirk: **"today"** is a strong positive word, probably from phrases like "still holds up today."

**Bigrams handle simple negation:**

| Term | Weight |
|---|---|
| good | +3.93 |
| **not good** | **−5.42** |
| bad | −15.19 |
| **not bad** | **+3.66** |

With single words only, "not good" looks positive. Adding word pairs lifted accuracy from 89.2% to 90.8%. Longer-range negation and sarcasm ("I wanted to love this film…") still need a model that reads context, which is where pretrained transformers shine.

## Some "mistakes" are label errors

The model's most confident mistakes include:
- *"This movie was pure genius. John Waters is brilliant. It is hilarious…"*, labelled **negative**
- *"…the most pathetic attempt at a slasher film ever"*, labelled **positive**

The model was right; the dataset was wrong. Every real-world dataset has label noise, and looking at confident errors is one of the fastest ways to find it.

## Data quality fixes

- **422 duplicate reviews removed before splitting.** Some differed only in HTML line breaks or spacing, so they're removed *after* cleaning; otherwise the same review could land in both train and test (leakage, as on Day 4). A unit test checks there's zero overlap.
- **HTML `<br />` tags** (in 58% of reviews) are replaced with spaces.
- **Validation for the neural models** uses 2,000 training reviews they never train on.

## Run it

```bash
pip install -r requirements.txt
python train.py           # about 30 minutes on a 2-core CPU (most of it the from-scratch transformer)
pytest -q                 # 6 tests, including an end-to-end run of the DistilBERT script on a tiny local model
```

### DistilBERT on free Google Colab

1. Open [colab.research.google.com](https://colab.research.google.com), create a new notebook, then **Runtime → Change runtime type → T4 GPU**.
2. Run:
   ```
   !git clone https://github.com/Venkatraj372/text-classification-tfidf-vs-transformers.git
   %cd text-classification-tfidf-vs-transformers
   !pip install -q transformers
   !python finetune_distilbert.py
   ```
3. It prints the test accuracy and writes `results_distilbert.json`. Run `python plot_results.py` to add DistilBERT to both charts.

No GPU? Use a subset on your laptop: `python finetune_distilbert.py --train-size 2000 --test-size 2000`.

## What I learned

1. **Always start with a TF-IDF baseline.** Fast, cheap and hard to beat; 90.8% in about a minute.
2. **Transformers aren't magic on their own.** A small one trained from scratch on ~23k examples lost to logistic regression. Their power comes from pretraining on huge text corpora.
3. **N-grams are a cheap way to capture local context** such as negation.
4. **Look at your errors.** Confident mistakes revealed mislabelled data.
5. **Deduplicate after cleaning, then split.** Near-duplicates are a common, silent source of leakage in text data.

## Files

- `data.py`: download, clean, deduplicate, stratified split (shared by every model)
- `train.py`: TF-IDF baselines, learning curve, from-scratch neural models, word weights, error analysis
- `tiny_transformer.py`: vocabulary, a small transformer encoder and a bag-of-embeddings model in PyTorch
- `finetune_distilbert.py`: fine-tune pretrained DistilBERT (GPU recommended)
- `plot_results.py`: redraw the charts from saved results, including DistilBERT once it's run
- `test_text.py`: unit tests
- `CONCEPTS.md`: study notes and interview questions

Dataset: IMDB Large Movie Review Dataset (Maas et al., 2011), via a [GitHub CSV mirror](https://github.com/Ankit152/IMDB-sentiment-analysis).
