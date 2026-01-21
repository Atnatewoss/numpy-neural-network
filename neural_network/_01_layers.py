import numpy as np

class Layer:
    """Base class for all layers in the neural network."""
    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input_data):
        """Computes the forward pass of the layer."""
        raise NotImplementedError

    def backward(self, output_gradient, learning_rate):
        """Computes the backward pass and updates parameters."""
        raise NotImplementedError

class Dense(Layer):
    """
    Fully connected (Dense) layer.
    Inherits from Layer.
    """
    def __init__(self, input_size, output_size):
        super().__init__()
        # Xavier/Glorot initialization for weights
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2. / (input_size + output_size))
        self.bias = np.zeros((1, output_size))
        
        # Gradients for optimization (used by optimizers)
        self.d_weights = None
        self.d_bias = None

    def forward(self, input_data):
        """
        Forward pass: Y = XW + B
        input_data: (batch_size, input_size)
        """
        self.input = input_data
        self.output = np.dot(self.input, self.weights) + self.bias
        return self.output

    def backward(self, output_gradient, learning_rate):
        """
        Backward pass: 
        dL/dX = dL/dY * W^T
        dL/dW = X^T * dL/dY
        dL/dB = sum(dL/dY)
        """
        # output_gradient: (batch_size, output_size)
        
        # dL/dW = X.T @ dL/dY
        self.d_weights = np.dot(self.input.T, output_gradient)
        # dL/dB = sum over batch
        self.d_bias = np.sum(output_gradient, axis=0, keepdims=True)
        
        # dL/dX (input gradient to pass back)
        input_gradient = np.dot(output_gradient, self.weights.T)
        
        return input_gradient
