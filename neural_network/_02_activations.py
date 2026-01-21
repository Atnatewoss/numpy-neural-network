import numpy as np
from ._01_layers import Layer

class Activation(Layer):
    """
    Base class for activation functions.
    Activations are treated as layers for simplicity in the modular design.
    """
    def __init__(self, activation_func, activation_derivative):
        super().__init__()
        self.activation = activation_func
        self.derivative = activation_derivative

    def forward(self, input_data):
        self.input = input_data
        self.output = self.activation(self.input)
        return self.output

    def backward(self, output_gradient, learning_rate):
        # Element-wise multiplication with the derivative
        return output_gradient * self.derivative(self.input)

class ReLU(Activation):
    def __init__(self):
        def relu(x):
            return np.maximum(0, x)
        
        def relu_derivative(x):
            return (x > 0).astype(float)
            
        super().__init__(relu, relu_derivative)

class Sigmoid(Activation):
    def __init__(self):
        def sigmoid(x):
            return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
        
        def sigmoid_derivative(x):
            s = sigmoid(x)
            return s * (1 - s)
            
        super().__init__(sigmoid, sigmoid_derivative)

class Tanh(Activation):
    def __init__(self):
        def tanh(x):
            return np.tanh(x)
        
        def tanh_derivative(x):
            return 1 - np.tanh(x)**2
            
        super().__init__(tanh, tanh_derivative)

class Softmax(Layer):
    """
    Softmax activation. 
    Note: Usually paired with Cross-Entropy loss for stability.
    """
    def forward(self, input_data):
        self.input = input_data
        # Subtract max for numerical stability
        exp_values = np.exp(input_data - np.max(input_data, axis=1, keepdims=True))
        self.output = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        return self.output

    def backward(self, output_gradient, learning_rate):
        """
        Calculates the backward pass for Softmax.
        This is slightly more complex if not combined with Cross-Entropy.
        For simplicity, we implement it here, but it's most efficient when 
        the loss + activation derivative is used directly.
        """
        batch_size = output_gradient.shape[0]
        input_gradient = np.zeros_like(output_gradient)
        
        for i in range(batch_size):
            # Single row output
            s = self.output[i].reshape(-1, 1)
            # Jacobian matrix for softmax: diag(s) - ss^T
            jacobian = np.diagflat(s) - np.dot(s, s.T)
            input_gradient[i] = np.dot(jacobian, output_gradient[i])
            
        return input_gradient
