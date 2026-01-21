# NumPy Neural Network Framework

A modular, efficient, and educational neural network framework built from scratch using Python and NumPy.

## Overview
This project demonstrates the fundamental concepts of Deep Learning, including forward propagation, backpropagation, and gradient descent optimization, without the use of high-level libraries like TensorFlow or PyTorch.

## Project Structure
The project follows a "build-flow" structure, where each file is prefixed by its step in the development process:

```text
├── 00_manual_backprop.py    # Step 0: Manual 3-layer 1-neuron math demo
├── main.py                  # Step 6: Full framework demonstration (XOR)
└── neural_network/
    ├── _01_layers.py        # Step 1: Base Layer and Dense (Linear) Layer
    ├── _02_activations.py   # Step 2: ReLU, Softmax, Sigmoid, Tanh
    ├── _03_losses.py        # Step 3: MSE and Cross-Entropy
    ├── _04_optimizers.py    # Step 4: SGD, Momentum, and Adam
    ├── _05_network.py       # Step 5: Network management and Batch Processing
    └── _06_utils.py         # Step 6: Data preprocessing helpers
```

## Features
- **Modular Design**: Stack any number of layers and neurons.
- **Advanced Optimizers**: Includes **Adam** and **Momentum** optimization for faster convergence.
- **Batch Processing**: Efficiently train on subsets of data.
- **Educational Demo**: A standalone script (`00_manual_backprop.py`) that implements a network with exactly one neuron per layer, making the chain rule calculations explicit.

## Installation
```bash
pip install -r requirements.txt
```

## Usage
### Full Framework Demo (XOR Problem)
```bash
python main.py
```

### Manual Math Demo
```bash
python 00_manual_backprop.py
```

## Key Concepts Implemented
- **Forward Propagation**: Matrix multiplication $Y = XW + B$
- **Backpropagation**: Calculating gradients using the Chain Rule.
- **Gradient Descent**: Updating weights using $\theta = \theta - \eta \cdot \nabla \theta$
- **Activations**: Non-linearity to allow the network to learn complex patterns.
- **Numerical Stability**: Softmax implementation includes shift-invariance to prevent overflow.