import numpy as np

"""
Manual Backpropagation Example
------------------------------
Task: Implement a simple 3-layer neural network where each layer has exactly ONE neuron.
This makes the math for gradient descent very clear and easy to follow.

Architecture:
Layer 1: Input (x) -> w1, b1 -> z1 -> a1 (ReLU)
Layer 2: a1 -> w2, b2 -> z2 -> a2 (ReLU)
Layer 3: a2 -> w3, b3 -> z3 -> a3 (Identity/None for regression)

Loss: Mean Squared Error (MSE)
"""

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

# 1. Initialize parameters
np.random.seed(42)
w1, b1 = np.random.randn(), np.random.randn()
w2, b2 = np.random.randn(), np.random.randn()
w3, b3 = np.random.randn(), np.random.randn()

# Hyperparameters
learning_rate = 0.01
epochs = 100

# Training data (Simple x -> y mapping)
x_train = np.array([1.0, 2.0, 3.0])
y_train = np.array([2.0, 4.0, 6.0]) # Target: y = 2x

print("Starting training for 3-layer 1-neuron network...")
print(f"Initial: w1={w1:.3f}, w2={w2:.3f}, w3={w3:.3f}")

for epoch in range(epochs):
    epoch_loss = 0
    
    # Stochastic Gradient Descent (one sample at a time for calculation simplicity)
    for x, y in zip(x_train, y_train):
        # --- FORWARD PROPAGATION ---
        z1 = x * w1 + b1
        a1 = relu(z1)
        
        z2 = a1 * w2 + b2
        a2 = relu(z2)
        
        z3 = a2 * w3 + b3
        a3 = z3 # Output
        
        # Loss (MSE)
        loss = 0.5 * (a3 - y)**2
        epoch_loss += loss
        
        # --- BACKPROPAGATION ---
        # Chain rule: dL/dw = (dL/da) * (da/dz) * (dz/dw)
        
        # Layer 3 gradients
        da3 = (a3 - y)
        dz3 = da3 * 1 # Identity derivative is 1
        dw3 = dz3 * a2
        db3 = dz3
        
        # Layer 2 gradients
        da2 = dz3 * w3
        dz2 = da2 * relu_derivative(z2)
        dw2 = dz2 * a1
        db2 = dz2
        
        # Layer 1 gradients
        da1 = dz2 * w2
        dz1 = da1 * relu_derivative(z1)
        dw1 = dz1 * x
        db1 = dz1
        
        # --- UPDATE WEIGHTS ---
        w3 -= learning_rate * dw3
        b3 -= learning_rate * db3
        
        w2 -= learning_rate * dw2
        b2 -= learning_rate * db2
        
        w1 -= learning_rate * dw1
        b1 -= learning_rate * db1
        
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(x_train):.5f}")

print("\nTraining Complete.")
print(f"Final Weights: w1={w1:.3f}, w2={w2:.3f}, w3={w3:.3f}")

# Test
x_test = 5.0
z1 = x_test * w1 + b1
a1 = relu(z1)
z2 = a1 * w2 + b2
a2 = relu(z2)
z3 = a2 * w3 + b3
print(f"Prediction for x=5: {z3:.3f} (Expected near 10.0)")
