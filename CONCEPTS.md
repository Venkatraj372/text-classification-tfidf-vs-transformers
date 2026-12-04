# Day 9 — Core concepts

## 1. Turning text into numbers
Models need numbers. The main approaches, from simplest to most powerful:
- **Bag of words:** count each word. Word order is lost.
- **TF-IDF:** term frequency × inverse document frequency, which up-weights words that are distinctive for a document and down-weights words that appear everywhere ("the", "movie").
- **Word embeddings (word2vec, GloVe):** dense vectors where similar words are close.
- **Contextual embeddings (BERT and others):** a word's vector depends on its sentence ("bank" of a river vs a bank account).

## 2. TF-IDF details
tf-idf(t, d) = tf(t, d) × log(N / df(t)). Useful settings:
- `ngram_range=(1, 2)` adds word pairs, capturing "not good."
- `min_df` drops rare typos; `max_df` drops near-universal words.
- `sublinear_tf` uses 1 + log(tf), so a word repeated 10 times doesn't dominate.

The result is a huge, sparse matrix (424k features here), which is perfect for linear models.

## 3. Linear models on text
Logistic regression and linear SVMs on TF-IDF are strong, fast and interpretable baselines: each word gets a weight. Naive Bayes assumes words are independent given the class. It's a little less accurate here but very fast, and good with tiny datasets.

## 4. Tokenization
Splitting text into units. Simple word tokenizers struggle with rare words. Modern models use **subword tokenization** (WordPiece for BERT, BPE for GPT): "unbelievably" becomes "un", "##believ", "##ably", so there's no out-of-vocabulary problem and the vocabulary stays modest (~30k).

## 5. Embeddings and the bag-of-embeddings model
An embedding layer maps each token ID to a learned vector. Averaging the vectors in a review gives a fast neural baseline (like fastText), but word order is lost.

## 6. Self-attention and the transformer
Each token builds a query, key and value; attention weights = softmax(QKᵀ / √d), and the output is a weighted sum of values. Every token can look at every other token, so the model captures context like negation across a sentence.
- **Positional embeddings** add word order, which attention alone lacks.
- **Multi-head attention** learns several relationships in parallel.
- **Encoders** (BERT) read the whole text and suit classification; **decoders** (GPT) generate text left to right.
- Attention costs O(n²) in sequence length, hence the usual 256–512-token limits.

## 7. Pretraining and fine-tuning
BERT-style models are pretrained on billions of words with **masked language modelling** (predict hidden words), learning grammar, meaning and some world knowledge. **Fine-tuning** adds a small classification head and trains everything for 1–3 epochs at a low learning rate (2e-5 to 5e-5), with warm-up and linear decay. Without pretraining, a transformer needs far more labelled data, which is why ours scored 85.5%.

## 8. DistilBERT
A smaller BERT trained by **knowledge distillation**: a "student" learns to mimic BERT's outputs. It's about 40% smaller and 60% faster while keeping about 97% of BERT's language-understanding performance. A good default when you need speed.

## 9. Choosing an approach in practice
- **Small budget, need speed or interpretability:** TF-IDF + logistic regression.
- **Need the best accuracy and have a GPU:** fine-tune a pretrained transformer.
- **Very few labels:** use a pretrained model's embeddings, or prompt an LLM (zero- or few-shot).
- **Production:** also weigh latency, cost per prediction and how easy the model is to explain.

## 10. Text data quality
Remove duplicates *after* normalising text and *before* splitting. Strip markup. Watch for label noise, and inspect the model's most confident errors. Check the class balance.

## Interview questions to practise
1. Explain TF-IDF. Why is it better than raw word counts?
2. How do n-grams help with negation? What are their limits?
3. Why might a transformer trained from scratch lose to logistic regression?
4. What is subword tokenization, and why do modern models use it?
5. Explain self-attention. Why does a transformer need positional information?
6. What is the difference between BERT (encoder) and GPT (decoder)?
7. How do you fine-tune BERT for classification? Which learning rate and why?
8. What is knowledge distillation?
9. You have 500 labelled examples. Which approach would you choose?
10. How would you find mislabelled examples in a dataset?
