import numpy as np

def one_hot_encode(y, num_classes):
    """Encodes labels into one-hot format."""
    one_hot = np.zeros((y.size, num_classes))
    one_hot[np.arange(y.size), y] = 1
    return one_hot


