import numpy as np

class Optimizer:
    """Base class for all optimizers."""
    def __init__(self, learning_rate):
        self.learning_rate = learning_rate

    def update(self, layer):
        """Updates the parameters of a layer."""
        raise NotImplementedError

class SGD(Optimizer):
    """Stochastic Gradient Descent optimizer."""
    def update(self, layer):
        if hasattr(layer, 'weights'):
            layer.weights -= self.learning_rate * layer.d_weights
            layer.bias -= self.learning_rate * layer.d_bias

class Momentum(Optimizer):
    """Gradient Descent with Momentum."""
    def __init__(self, learning_rate, momentum=0.9):
        super().__init__(learning_rate)
        self.momentum = momentum
        self.v_weights = {} # Using dictionary to store momentum for each layer
        self.v_bias = {}

    def update(self, layer):
        if not hasattr(layer, 'weights'):
            return

        layer_id = id(layer)
        if layer_id not in self.v_weights:
            self.v_weights[layer_id] = np.zeros_like(layer.weights)
            self.v_bias[layer_id] = np.zeros_like(layer.bias)

        # Update velocity
        self.v_weights[layer_id] = self.momentum * self.v_weights[layer_id] - self.learning_rate * layer.d_weights
        self.v_bias[layer_id] = self.momentum * self.v_bias[layer_id] - self.learning_rate * layer.d_bias

        # Apply update
        layer.weights += self.v_weights[layer_id]
        layer.bias += self.v_bias[layer_id]

class Adam(Optimizer):
    """Adam optimizer."""
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        super().__init__(learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m_weights = {}
        self.v_weights = {}
        self.m_bias = {}
        self.v_bias = {}
        self.t = 0 # Time step

    def update(self, layer):
        if not hasattr(layer, 'weights'):
            return

        self.t += 1
        layer_id = id(layer)
        if layer_id not in self.m_weights:
            self.m_weights[layer_id] = np.zeros_like(layer.weights)
            self.v_weights[layer_id] = np.zeros_like(layer.weights)
            self.m_bias[layer_id] = np.zeros_like(layer.bias)
            self.v_bias[layer_id] = np.zeros_like(layer.bias)

        # Gradients
        dw, db = layer.d_weights, layer.d_bias

        # Update biased first moment estimate
        self.m_weights[layer_id] = self.beta1 * self.m_weights[layer_id] + (1 - self.beta1) * dw
        self.m_bias[layer_id] = self.beta1 * self.m_bias[layer_id] + (1 - self.beta1) * db

        # Update biased second raw moment estimate
        self.v_weights[layer_id] = self.beta2 * self.v_weights[layer_id] + (1 - self.beta2) * (dw**2)
        self.v_bias[layer_id] = self.beta2 * self.v_bias[layer_id] + (1 - self.beta2) * (db**2)

        # Compute bias-corrected first moment estimate
        m_w_corr = self.m_weights[layer_id] / (1 - self.beta1**self.t)
        m_b_corr = self.m_bias[layer_id] / (1 - self.beta1**self.t)

        # Compute bias-corrected second raw moment estimate
        v_w_corr = self.v_weights[layer_id] / (1 - self.beta2**self.t)
        v_b_corr = self.v_bias[layer_id] / (1 - self.beta2**self.t)

        # Update parameters
        layer.weights -= self.learning_rate * m_w_corr / (np.sqrt(v_w_corr) + self.epsilon)
        layer.bias -= self.learning_rate * m_b_corr / (np.sqrt(v_b_corr) + self.epsilon)
