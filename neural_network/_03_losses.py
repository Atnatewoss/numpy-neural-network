import numpy as np

class Loss:
    """Base class for loss functions."""
    def forward(self, y_true, y_pred):
        """Calculates the loss value."""
        raise NotImplementedError

    def backward(self, y_true, y_pred):
        """Calculates the gradient of the loss with respect to the prediction."""
        raise NotImplementedError

class MSE(Loss):
    """Mean Squared Error loss."""
    def forward(self, y_true, y_pred):
        return np.mean(np.power(y_true - y_pred, 2))

    def backward(self, y_true, y_pred):
        # Result is (batch_size, output_size)
        return 2 * (y_pred - y_true) / np.size(y_true)

class CrossEntropy(Loss):
    """
    Cross-Entropy loss.
    Commonly used with Softmax activation for classification.
    """
    def forward(self, y_true, y_pred):
        # Clip to avoid log(0)
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        return -np.mean(y_true * np.log(y_pred))

    def backward(self, y_true, y_pred):
        # Clip to avoid division by zero
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        return - (y_true / y_pred) / np.size(y_true)
