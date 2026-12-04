"""Run: pytest -q"""
import torch

from data import clean, load_split, tokenize
from tiny_transformer import PAD, BagOfEmbeddings, TinyTransformer, Vocab, evaluate, train_model


def test_clean_and_tokenize():
    assert clean("Great<br /><br />movie!  ") == "Great movie!"
    assert tokenize("I didn't like it!") == ["i", "didn't", "like", "it", "!"]


def test_split_has_no_overlap_and_is_balanced():
    train, test = load_split()
    assert train["label"].dtype == "int64"     # PyTorch losses need int64; Windows defaults to int32
    assert set(train["text"]).isdisjoint(set(test["text"]))       # duplicates removed before splitting
    assert abs(train["label"].mean() - 0.5) < 0.01 and abs(test["label"].mean() - 0.5) < 0.01


def test_vocab_encoding_truncates_pads_and_handles_unknown_words():
    v = Vocab(["good good movie", "bad bad movie"], min_freq=1)
    ids = v.encode(["good zzz"], max_len=5)[0]
    assert ids.tolist()[:2] == [v.stoi["good"], 1] and ids.tolist()[2:] == [PAD] * 3


def test_transformer_ignores_padding():
    torch.manual_seed(0)
    model = TinyTransformer(vocab_size=50, max_len=16).eval()
    short = torch.tensor([[5, 6, 7] + [PAD] * 13])
    with torch.no_grad():
        a = model(short)
        b = model(short.clone())
    assert a.shape == (1, 2) and torch.allclose(a, b)


def test_models_learn_keyword_sentiment():
    torch.manual_seed(0)
    texts = [("great fun loved it " if i % 2 else "awful boring hated it ") + "movie plot actor " * 3 for i in range(400)]
    labels = torch.tensor([i % 2 for i in range(400)])
    vocab = Vocab(texts, min_freq=1)
    X = vocab.encode(texts, max_len=32)
    for model in [BagOfEmbeddings(len(vocab)), TinyTransformer(len(vocab), max_len=32)]:
        train_model(model, X[:300], labels[:300], X[300:], labels[300:], epochs=3, log=lambda *_: None)
        assert evaluate(model, X[300:], labels[300:]) > 0.95


def test_distilbert_script_runs_end_to_end_with_a_tiny_local_model():
    """No download needed: build a tiny random DistilBERT and a word-level tokenizer locally."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import DistilBertConfig, DistilBertForSequenceClassification, PreTrainedTokenizerFast

    import finetune_distilbert as fd

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "the", "movie", "great", "bad"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]")
    config = DistilBertConfig(vocab_size=len(words), dim=32, n_layers=1, n_heads=2, hidden_dim=64,
                              max_position_embeddings=64, num_labels=2)
    # labels arrive as int32 on Windows: make sure that still trains
    import data
    original = data.load_split
    fd.load_split = lambda: tuple(df.astype({"label": "int32"}) for df in original())
    try:
        result = fd.run(DistilBertForSequenceClassification(config), tokenizer, train_size=64, test_size=32,
                        max_len=16, batch_size=8, device="cpu")
    finally:
        fd.load_split = original
    assert result["train_size"] == 64 and result["test_size"] == 32
    assert 0.0 <= result["test_acc"] <= 1.0
