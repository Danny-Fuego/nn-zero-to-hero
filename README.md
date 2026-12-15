# nn-zero-to-hero

My work through Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) series, rebuilt on my own datasets instead of the course data. The end goal is a small GPT trained from scratch on engineering text.

## 01 — Bigram character model on world city names

[`01_bigram_cities.ipynb`](01_bigram_cities.ipynb)

Karpathy's makemore Part 1, but trained on **23,850 world city names** (from the GeoNames-based [world-cities](https://github.com/datasets/world-cities) dataset) instead of baby names. Names are lowercased, accents stripped (Zürich → zurich), and filtered to single-word a–z names of 3–15 letters, which keeps the vocabulary at 27 tokens (a–z plus a `.` start/end token). That gives 202,260 bigram training examples.

The same bigram model is built two ways:

1. **Counting:** a 27×27 table of bigram counts, smoothed (+10) and normalized into probabilities.
2. **Neural net:** one-hot inputs, one 27×27 weight matrix, softmax, and negative log-likelihood loss, trained with 100 steps of gradient descent.

### Results (average negative log-likelihood, lower is better)

| Model | Loss |
|---|---|
| Uniform guessing (log 27) | 3.30 |
| Neural net, random weights | 3.76 |
| Neural net, after 100 steps | **2.61** |
| Counting (+10 smoothing) | **2.60** |

Gradient descent converges to essentially the same model as counting. With the same random seed, 7 of 10 sampled cities come out identical from both models.

City names are harder to model than English baby names. Karpathy's bigram gets about 2.45 on names; cities span many languages, so letter patterns are less predictable.

### Sample generated cities

```
gotas
mozi
teda
qunau
staripubutthi
cogllurarochitahamponimittainjakadk   <- a bigram model has no memory of word length
```

### Next

02: MLP (makemore Part 2). Goal: beat 2.60 on the same city dataset.
