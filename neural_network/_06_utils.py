import numpy as np

def one_hot_encode(y, num_classes):
    """Encodes labels into one-hot format."""
    one_hot = np.zeros((y.size, num_classes))
    one_hot[np.arange(y.size), y] = 1
    return one_hot

def train_test_split(X, y, test_size=0.2, random_state=None):
    """Splits data into training and testing sets."""
    if random_state:
        np.random.seed(random_state)
    
    indices = np.random.permutation(len(X))
    split_idx = int(len(X) * (1 - test_size))
    
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]
    
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
