# perceptron-bouncer

A Python project that builds a simple perceptron from scratch with NumPy. The perceptron acts as a pub bouncer: given a few facts about a guest, it decides whether they get in. It is part of the Northcoders AI and ML course.

## What it does

- Stores a weight for each input feature, plus a bias.
- Calculates the chance a guest should be let in, using a weighted sum of their features passed through a sigmoid function.
- Turns that chance into a yes or no decision: 1 (allowed in) if the probability is 0.5 or more, otherwise 0 (not allowed in).

Training is not implemented yet, so the weights and bias start at zero and can be set by hand.

## Project structure

| File | Purpose |
| --- | --- |
| `perceptron.py` | The `Perceptron` class: constructor, `sigmoid`, `predict_probability` and `predict` |
| `data.py` | `get_training_data()`, which returns the training data as NumPy arrays |
| `main.py` | Entry point for running the project |
| `test_perceptron.py` | Tests for the `Perceptron` class |
| `requirements` | Dependencies: `numpy` and `pytest` |

## Training data

`get_training_data()` returns a dictionary with three NumPy arrays:

- `features`: the four things we know about a guest (wears an "I love JavaScript" t-shirt, carries a menacing rubber duck, tries to pay with pennies, jumps the queue).
- `dataset`: seven guests, each row holding a 1 or 0 for every feature.
- `targets`: whether each guest was let in (1) or not (0).

## Setup

```
python -m venv venv
source venv/bin/activate
pip install pytest numpy
```

## Run

```
python main.py
```

## Example

```python
import numpy as np
from perceptron import Perceptron

p = Perceptron(input_size=2)
p.weights = np.array([10, 10])
p.bias = 5.0

p.predict_probability(np.array([1, 0]))
p.predict(np.array([1, 0]))
```

With these weights and bias, the probability is very close to 1, so `predict` returns 1 and the guest is let in.

## Tests

```
pytest
```

The tests cover the constructor defaults, the sigmoid function, the probability output for single and batch inputs, and the 0 or 1 decision.

## Status

Done: constructor, sigmoid, prediction functions, training data and tests.