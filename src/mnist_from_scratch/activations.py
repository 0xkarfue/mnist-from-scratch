import numpy as np

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(np.float32)

def softmax(x):
    # Subtract maximum for numerical stability
    x = x - np.max(x, axis=-1, keepdims=True)
    
    # Exponentiate each value
    exp_x = np.exp(x)

    # Normalize so probabilities sum to 1
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
