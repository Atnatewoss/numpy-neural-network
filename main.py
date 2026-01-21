import numpy as np
from src.neural_network import (
    Network, Dense, ReLU, Softmax, 
    CrossEntropy, Adam, one_hot_encode
)

"""
Main Framework Demonstration
----------------------------
Task: Train a multi-layer neural network on the XOR problem or a simple classification task.
We will use the XOR problem as it's a classic case that requires non-linearity.
"""

def main():
    # 1. Prepare Data (XOR Problem)
    # XOR: [0,0]->0, [0,1]->1, [1,0]->1, [1,1]->0
    X = np.array([[0,0], [0,1], [1,0], [1,1]])
    # For classification, we use one-hot encoding for the labels
    y = np.array([0, 1, 1, 0])
    y_encoded = one_hot_encode(y, num_classes=2)

    # 2. Build the Model
    model = Network()
    # Hidden Layer 1: 2 inputs -> 4 neurons
    model.add(Dense(2, 4))
    model.add(ReLU())
    # Hidden Layer 2: 4 neurons -> 4 neurons
    model.add(Dense(4, 4))
    model.add(ReLU())
    # Output Layer: 4 neurons -> 2 neurons (classes)
    model.add(Dense(4, 2))
    model.add(Softmax())

    # 3. Choose Loss and Optimizer
    loss = CrossEntropy()
    optimizer = Adam(learning_rate=0.01)
    model.use(loss, optimizer)

    # 4. Train the Model
    print("--- Training Modular XOR Network ---")
    model.train(X, y_encoded, epochs=100, batch_size=4, verbose=True)

    # 5. Evaluate and Predict
    print("\n--- Predictions ---")
    loss_val, predictions = model.evaluate(X, y_encoded)
    
    for i in range(len(X)):
        pred_class = np.argmax(predictions[i])
        print(f"Input: {X[i]}, Predicted: {pred_class}, Actual: {y[i]}")

if __name__ == "__main__":
    main()
