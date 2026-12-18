
# Z=XW+b

# He initialization, which is commonly used with ReLU.
import numpy as np
from mnist_from_scratch.activations import relu, softmax, relu_derivative

def he_init(n_in: int, n_out: int):
    # He initialization: scale random weights for ReLU layers
    std = np.sqrt(2.0 / n_in)

    # Weight matrix: (number of inputs, number of neurons)
    weights = np.random.randn(n_in, n_out) * std

    # Bias vector: initially all zeros
    biases = np.zeros((1, n_out))

    return weights, biases


class NeuralNetwork:

    def __init__(self):
        # Network architecture: 784 -> 128 -> 64 -> 10

        self.W1, self.b1 = he_init(784, 128)
        self.W2, self.b2 = he_init(128, 64)
        self.W3, self.b3 = he_init(64, 10)
        
    def forward(self, X):
        # first hidden layer
        Z1 = X @ self.W1 + self.b1
        A1 = relu(Z1)
        
        # second hidden layer
        Z2 = A1 @ self.W2 + self.b2
        A2 = relu(Z2)
        
        # output layer
        Z3 = A2 @ self.W3 + self.b3
        A3 = softmax(Z3)
        
        self.cache = {
             "X": X,
            "Z1": Z1,
            "A1": A1,
            "Z2": Z2,
            "A2": A2,
            "Z3": Z3,
            "A3": A3
        }
        
        return A3
        
    def backward(self, y_true):
        X = self.cache["X"]
        Z1 = self.cache["Z1"]
        A1 = self.cache["A1"]
        Z2 = self.cache["Z2"]
        A2 = self.cache["A2"]
        A3 = self.cache["A3"]
        
       