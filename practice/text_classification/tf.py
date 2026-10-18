import numpy as np
import pandas

def tokenize(text):
    return text.split()

# Only keeps tokens that occur at least with min_freq
def build_vocab(df, min_freq):
    vocab = {}
    vocab_freq = {}
    for text in df["text"]:
        tokens = tokenize(text)
        for token in tokens:
            if token not in vocab:
                vocab[token] = len(vocab)
                vocab_freq[token] = 1
            vocab_freq[token] += 1
    kept_tokens = [token for token in vocab if vocab_freq[token] >= min_freq]
    vocab = {token: i for i, token in enumerate(kept_tokens)}
    return vocab

def build_data(df, vocab):
    data = np.ndarray([len(df), len(vocab)])
    for i in range(len(df)):
        tokens = tokenize(df["text"][i])
        indices = [vocab[token] for token in tokens if token in vocab]
        data[i] = np.bincount(indices, minlength=len(vocab))
    return data

