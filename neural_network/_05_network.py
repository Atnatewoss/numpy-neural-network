import numpy as np

class Network:
    """
    Neural Network class.
    Manages layers, training, and prediction.
    """
    def __init__(self):
        self.layers = []
        self.loss = None
        self.optimizer = None

    def add(self, layer):
        """Adds a layer to the network."""
        self.layers.append(layer)

    def use(self, loss_func, optimizer):
        """Sets the loss function and optimizer to use."""
        self.loss = loss_func
        self.optimizer = optimizer

    def predict(self, input_data):
        """Forward pass for prediction."""
        output = input_data
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def train(self, x_train, y_train, epochs, batch_size=32, verbose=True):
        """
        Trains the network using batch processing.
        """
        n_samples = len(x_train)
        
        for epoch in range(epochs):
            epoch_loss = 0
            # Shuffle data
            indices = np.random.permutation(n_samples)
            x_shuffled = x_train[indices]
            y_shuffled = y_train[indices]
            
            # Batch processing
            for i in range(0, n_samples, batch_size):
                x_batch = x_shuffled[i:i + batch_size]
                y_batch = y_shuffled[i:i + batch_size]
                
                # --- FORWARD PASS ---
                output = x_batch
                for layer in self.layers:
                    output = layer.forward(output)
                
                # Loss
                epoch_loss += self.loss.forward(y_batch, output)
                
                # --- BACKWARD PASS ---
                gradient = self.loss.backward(y_batch, output)
                for layer in reversed(self.layers):
                    # For activation layers, optimizer update does nothing
                    # For dense layers, gradient is passed back and weights/bias are stored
                    gradient = layer.backward(gradient, self.optimizer.learning_rate)
                    
                # --- OPTIMIZER UPDATE ---
                for layer in self.layers:
                    self.optimizer.update(layer)
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss / (n_samples/batch_size):.5f}")

    def evaluate(self, x_test, y_test):
        """Evaluates the network on test data."""
        predictions = self.predict(x_test)
        loss = self.loss.forward(y_test, predictions)
        return loss, predictions
