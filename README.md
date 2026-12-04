# Day 9 / 30 — Text Classification: TF-IDF vs Transformers

Sentiment analysis on **49,578 IMDB movie reviews**: is a review positive or negative? Classic TF-IDF models against neural networks, including a transformer trained from scratch and a pretrained, fine-tuned DistilBERT.

The question behind it: **when a transformer wins, is it the architecture or the pretraining?**

**Answer: the pretraining, and letting it read the whole review.** Pretrained DistilBERT reached **92.9%**, against 90.8% for TF-IDF and 85.5% for a transformer trained from scratch.

Part of my **30 Days of AI** series. Previous: [Day 7 neural net from scratch](https://github.com/Venkatraj372/neural-network-from-scratch) · [Day 8 CNNs & transfer learning](https://github.com/Venkatraj372/cnn-transfer-learning-pytorch) · [all repos](https://github.com/Venkatraj372?tab=repositories)

## Results (test set: 24,789 reviews, 50% positive)

![Model comparison](plots/model_comparison.png)

| Model | Test accuracy | Training time |
|---|---|---|
| Small transformer (2 layers, 4 heads), trained from scratch | 85.5% | 23 min (2-core CPU) |
| Bag of word embeddings, trained from scratch | 87.7% | 12 s (CPU) |
| TF-IDF (words + bigrams) + Naive Bayes | 88.2% | 21 s (CPU) |
| TF-IDF (words) + logistic regression | 89.2% | 5 s (CPU) |
| DistilBERT, pretrained + fine-tuned: first 256 tokens, 1 epoch | 90.8% | 5.7 min (RTX 3050 laptop GPU) |
| TF-IDF (words + bigrams) + logistic regression | 90.85% | 77 s (CPU), including a 3-fold grid search |
| **DistilBERT, pretrained + fine-tuned: 512 tokens, 2 epochs** | **92.9%** | 21.7 min (RTX 3050 laptop GPU) |

Three findings:

1. **A transformer trained from scratch came last.** It took 23 minutes and scored 5 points below a logistic regression that trains in about a minute. With ~23,000 labelled reviews, it has to learn the meaning of English from scratch, and that isn't enough data.
2. **Pretrained DistilBERT reading only 256 tokens merely tied TF-IDF** (90.8% vs 90.85%). About 42% of reviews are longer than 256 tokens, so it never saw their endings, which is often where the verdict is ("…but overall, a waste of time"). TF-IDF reads every word.
3. **Letting DistilBERT read up to 512 tokens, for 2 epochs, lifted it to 92.9%:** 23% fewer errors than TF-IDF (7.1% vs 9.15% error rate). Only about 13% of reviews exceed 512 tokens.

Pretrained models like DistilBERT have already read billions of words before seeing a single review, and fine-tuning only adapts that knowledge. That's the same lesson as Day 8: **pretraining is what makes transfer work.** But setup matters too: a truncated pretrained model was no better than a one-minute baseline.

The trade-off: DistilBERT needed a GPU and 22 minutes and is far heavier to serve, while TF-IDF trains in about a minute on a CPU and is within 2.1 points. Which one to deploy depends on whether those 2 points are worth the cost.

> **How DistilBERT was run:** my cloud workspace can't download pretrained models from Hugging Face, so `finetune_distilbert.py` was run on my own laptop GPU (RTX 3050, 4 GB) with mixed precision, on exactly the same train/test split. The script is also tested end-to-end in `test_text.py` with a tiny, randomly initialised DistilBERT built locally.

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

The two runs in this repo:
```
python finetune_distilbert.py                                       # 256 tokens, 1 epoch  -> 90.8%
python finetune_distilbert.py --max-len 512 --epochs 2 --batch-size 8 --output results_distilbert_512.json   # -> 92.9%
```

### DistilBERT on your own NVIDIA GPU (e.g. a 4 GB laptop RTX)

1. Check the GPU is visible: `nvidia-smi`
2. Install the **CUDA build** of PyTorch. On Windows, plain `pip install torch` gives a CPU-only build. Use the command from [pytorch.org/get-started](https://pytorch.org/get-started/locally/) (pick Windows → Pip → CUDA), then check it:
   ```
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   This should print `True` and your GPU's name.
3. `pip install transformers`, then `python finetune_distilbert.py`. It uses mixed precision (fp16) automatically. If you see `CUDA out of memory`, add `--batch-size 8`.

No GPU at all? Use a subset on CPU: `python finetune_distilbert.py --train-size 2000 --test-size 2000`.

## What I learned

1. **Always start with a TF-IDF baseline.** Fast, cheap and hard to beat; 90.8% in about a minute.
2. **Transformers aren't magic on their own.** A small one trained from scratch on ~23k examples lost to logistic regression. Their power comes from pretraining on huge text corpora.
3. **Watch the context window.** Truncating to 256 tokens cut off 42% of reviews and erased DistilBERT's advantage. At 512 tokens it won by 2 points.
4. **N-grams are a cheap way to capture local context** such as negation.
5. **Look at your errors.** Confident mistakes revealed mislabelled data.
6. **Deduplicate after cleaning, then split.** Near-duplicates are a common, silent source of leakage in text data.

## Files

- `data.py`: download, clean, deduplicate, stratified split (shared by every model)
- `train.py`: TF-IDF baselines, learning curve, from-scratch neural models, word weights, error analysis
- `tiny_transformer.py`: vocabulary, a small transformer encoder and a bag-of-embeddings model in PyTorch
- `finetune_distilbert.py`: fine-tune pretrained DistilBERT (GPU recommended)
- `plot_results.py`: redraw the charts from saved results, including every DistilBERT run
- `results_distilbert.json`, `results_distilbert_512.json`: the two DistilBERT runs
- `test_text.py`: unit tests
- `CONCEPTS.md`: study notes and interview questions

Dataset: IMDB Large Movie Review Dataset (Maas et al., 2011), via a [GitHub CSV mirror](https://github.com/Ankit152/IMDB-sentiment-analysis).
