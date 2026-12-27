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

## 02 — MLP character model on world city names

[`02_mlp_cities.ipynb`](02_mlp_cities.ipynb)

Karpathy's makemore Part 2 (Bengio et al. 2003), on the same city names. Each prediction looks at the **previous 3 characters**: every character gets a learned embedding vector, the 3 embeddings are concatenated and passed through a tanh hidden layer of 200 neurons, then a softmax over the 27 tokens. The names are split 80/10/10 into train/dev/test **by name**, so dev loss measures how well the model handles city names it has never seen.

### Results (dev-set loss, lower is better)

| Model | Train | Dev |
|---|---|---|
| Uniform guessing (log 27) | 3.30 | 3.30 |
| Bigram from 01 | 2.60 | — |
| MLP: 2-dim embeddings, 100 hidden (whole dataset, no split) | 2.85 | — |
| MLP: 10-dim embeddings, 200 hidden, 30k steps | 2.535 | 2.573 |
| + **E02** fix the init (output layer scaled to ~0, loss at step 0: 17 → 3.30) | 2.432 | 2.489 |
| + 60k steps instead of 30k | 2.423 | 2.484 |
| + Kaiming init on the hidden layer (gain 5/3 ÷ √fan_in) | 2.396 | 2.447 |
| + 20-dim embeddings | **2.369** | **2.429** |

What I learned in the exercises:

- **Initialization mattered more than training time.** Starting from random weights, the first loss was ~17: the network was *confidently wrong*, and the first few thousand steps were spent just undoing that. Making the output layer start near zero brings the step-0 loss to ln(27) ≈ 3.30 and the "hockey stick" disappears from the loss curve.
- **Doubling the steps barely helped (−0.005)**, about the same as the run-to-run noise from random minibatches. The loss curve was already flat.
- **Saturated tanh neurons were the real limit.** With unscaled weights, many hidden pre-activations land deep in tanh's flat region, where the gradient is ~0 and the neuron can't learn. Kaiming scaling keeps them near the useful range and was worth 4× more than doubling the steps.
- **Bigger embeddings helped (−0.018)** without widening the train/dev gap (~0.06), so the model isn't memorizing yet.

### Sample generated cities

```
paqui
hevi
kimru
vadba
mondin
buda
quintharlinga
wajerogijaruni
neranipichaihvin   <- 3 characters of context still forgets how long a name has been going
```

### Next

03: activations, gradients and BatchNorm (makemore Part 3). Longer context (block_size 8) comes with the WaveNet-style model in Part 5.
