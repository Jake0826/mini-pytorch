# Mini PyTorch

A deep learning framework I built from scratch in NumPy, with every layer's forward and backward pass written by hand. I used it to train a fully connected network and a CNN, and benchmarked both against identical PyTorch models.

| Dataset | Model | Mini PyTorch | PyTorch |
|---------|-------|--------------|---------|
| Spiral (8 classes) | 3-layer MLP | **86.3%** test accuracy | 85.0% |
| Fashion MNIST (10 classes) | 2-layer CNN | **89.3%** test accuracy | 91.6% |

## What I implemented

- **Layers:** `Linear`, `Conv2d`, `MaxPool2d`, `ReLU`, `Softmax`, `Dropout`, `Flatten`, each with a hand-derived backward pass
- **Vectorized convolutions and pooling:** `Conv2d` and `MaxPool2d` build sliding-window views with `np.lib.stride_tricks.as_strided` and compute the forward and backward passes with `np.einsum`, replacing the nested Python loops of my first version
- **Losses:** cross-entropy and mean squared error
- **Optimizer:** Adam
- **Training utilities:** a `Sequential` container that chains layers, loss, and optimizer, plus training, validation, and test loops with metric plots

## Architecture

The `/cnn` directory contains the building blocks, with each component in its own Python file. All layers inherit from a base `Module` class that includes forward and backward methods. The `Sequential` class, which accepts an ordered list of layers, a loss function, and an optimizer, chains the pieces together.

```
cnn/
├── layers/
│   ├── conv2d.py
│   ├── maxpool2d.py
│   ├── linear.py
│   ├── relu.py
│   ├── softmax.py
│   ├── flatten.py
│   └── dropout.py
├── loss/
│   ├── cross_entropy_loss.py
│   ├── mse.py
│   └── loss_func.py
├── optim/
│   ├── optimzer.py
│   └── adam.py
├── utils/
│   └── utils.py
├── module.py
└── sequential.py
```

The `/models` directory contains the experiments: each notebook trains a model with this framework and an identical PyTorch model on the same data.

## Getting started

```bash
git clone https://github.com/Jake0826/mini-pytorch.git
cd mini-pytorch
pip install -e .
```

Then open `models/spiral.ipynb` or `models/fashion_mnist.ipynb`. The notebooks also use PyTorch, scikit-learn, and Matplotlib for the comparison models and plots.

## Usage example

```python
from cnn.layers import Linear, ReLU, Softmax, Conv2d, MaxPool2d, Flatten
from cnn.loss import CrossEntropyLoss
from cnn.optim import Adam
from cnn.sequential import Sequential
from cnn.utils import train_val

# Define architecture
model = Sequential(
    layers=[
        Conv2d(in_channels=1, out_channels=16, kernel_size=3),
        ReLU(),
        MaxPool2d(kernel_size=2, stride=2),
        Flatten(),
        Linear(1024, num_classes),
        Softmax()
    ],
    loss_func=CrossEntropyLoss(),
    optimizer=Adam(lr=1e-3)
)

# Train
train_losses, train_accuracies, val_losses, val_accuracies = train_val(
    model, X_train, y_train, X_val, y_val,
    epochs=100,
    batch_size=32,
    verbose_freq=10
)
```

## Results

Each experiment compares my implementation against a PyTorch model with the same architecture. All training ran locally on my Mac's M1 CPU.

### Spiral dataset

![Spiral Dataset](images/spiral/data.png)

In `models/spiral.ipynb`, I trained a fully connected network on a 2D coordinate classification task with 8 classes. The dataset comes from Stanford CS231n's course website. The model uses 3 linear layers with ReLU activations, trained with Adam (lr=1e-3) and cross-entropy loss.

```python
ordered_layers = [
    Linear(2, 32),
    ReLU(),
    Linear(32, 16),
    ReLU(),
    Linear(16, 8),
    Softmax()
]
```

| Metric | Mini PyTorch | PyTorch |
|--------|--------------|---------|
| Test Loss | 0.368 | 0.386 |
| Test Accuracy | 86.3% | 85.0% |
| Training Time | 5.2s | 14.6s |

My implementation matched PyTorch's accuracy and trained about 3× faster on this problem. I suspect that's PyTorch's fixed overhead: with a dataset and model this small, its optimizations don't have room to pay off.

#### Mini PyTorch
![Mini PyTorch Metrics](images/spiral/homemade_metrics.png)
![Mini PyTorch Decision Boundaries](images/spiral/homemade_decision_boundaries.png)

#### PyTorch
![PyTorch Metrics](images/spiral/pytorch_metrics.png)
![PyTorch Decision Boundaries](images/spiral/pytorch_decision_boundaries.png)

### Fashion MNIST

![Fashion MNIST Dataset](images/fashion_mnist/data.png)

In `models/fashion_mnist.ipynb`, I trained a convolutional neural network to classify 10 clothing items from the Fashion MNIST dataset:

```python
ordered_layers = [
    Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1),
    ReLU(),
    MaxPool2d(kernel_size=2, stride=2),
    Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
    ReLU(),
    MaxPool2d(kernel_size=2, stride=2),
    Flatten(),
    Linear(1568, 128),
    ReLU(),
    Dropout(),
    Linear(128, 10),
    Softmax()
]
```

| Metric | Mini PyTorch | PyTorch |
|--------|--------------|---------|
| Test Loss | 0.310 | 0.229 |
| Test Accuracy | 89.3% | 91.6% |
| Training Time | 80m | 3m |

PyTorch trained much faster: 3 minutes versus my 80. Linear layers are straightforward, because `np.dot` uses optimized BLAS libraries much like PyTorch does under the hood. Convolutions and pooling are harder. Even vectorized, max pooling reshapes a 4D array into a 6D view of every pooling window before taking each window's max, which means a lot of memory manipulation. PyTorch handles these operations in optimized C++ and avoids that overhead.

#### Mini PyTorch
![Mini PyTorch Metrics](images/fashion_mnist/homemade_metrics.png)

#### PyTorch
![PyTorch Metrics](images/fashion_mnist/pytorch_metrics.png)

## Conclusion

Building this gave me a much deeper understanding of how neural networks train. It's rewarding to have a framework I wrote from scratch work correctly, even if it can't match PyTorch's speed on `Conv2d` and `MaxPool2d`, which are hard to optimize in Python.

CNNs are no longer the state of the art, but I think it's essential to understand the foundational ideas behind today's architectures.

## References

- [Neural Networks from Scratch](https://nnfs.io/)
- [Stanford CS231n: Convolutional Neural Networks for Visual Recognition](https://cs231n.stanford.edu/)
- [Vizuara - Building Neural Networks from Scratch](https://www.youtube.com/playlist?list=PLPTV0NXA_ZSj6tNyn_UadmUeU3Q3oR-hu)
- [Andrej Karpathy - Autograd](https://www.youtube.com/watch?v=VMj-3S1tku0)
