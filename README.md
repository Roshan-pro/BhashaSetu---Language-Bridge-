# BhashaSetu---Language-Bridge-
# Hindi-Transformer

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

English-to-Hindi Neural Machine Translation system built from scratch using Transformer architecture. This project implements the complete Transformer model (encoder-decoder) with multi-head attention, positional encoding, and training pipeline for translating English sentences to Hindi.

## 📋 Overview

- **Dataset**: 130k+ English-Hindi sentence pairs (filtered to 48k after cleaning)
- **Vocabulary**: 18,769 English words | 21,701 Hindi words
- **Model**: Custom Transformer with 4 encoder/decoder layers, 4 attention heads, 64-dim embeddings
- **Features**: Positional encoding, masked multi-head attention, label smoothing, early stopping

## 🏗️ Architecture

- **Embedding Layer**: Token embeddings + positional encoding
- **Encoder**: 4 layers of multi-head self-attention + feed-forward network with residual connections
- **Decoder**: 4 layers with masked self-attention, cross-attention, and feed-forward network
- **Output**: Linear layer with softmax over Hindi vocabulary

## 📊 Key Features

- Custom vocabulary builder with `<pad>`, `<sos>`, `<eos>`, `<unk>` tokens
- Proper masking (padding mask + causal mask for decoder)
- Training with CrossEntropyLoss (ignore padding)
- Learning rate scheduling with ReduceLROnPlateau
- Early stopping to prevent overfitting
- Translation inference function

## 🚀 Usage

```python
# Train the model
python train.py

# Translate a sentence
sentence = "himalaya is known by many names"
translation = translate_sentence(sentence, model, eng_vocab, hin_vocab)
print(translation)  # हिमालय को कई नामों से भी जाना जाता है।
```


## 📈 Results
Achieved competitive BLEU scores on English-Hindi translation task with clean preprocessing and optimized training.

## 🛠️ Requirements
  - PyTorch
  - pandas
  - matplotlib
  - wordcloud
  - tqdm
