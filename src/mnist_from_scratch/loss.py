

# y_true actual label
# y_pred predicted array of 10 0-9
# cross entropy loss formula -->  \[ L=-\log(p_{\text{correct}})\]
import numpy as np


def cross_entropy(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    batch_size = y_true.shape[0]

    correct_probabilities = y_pred[np.arange(batch_size), y_true]
    correct_probabilities = np.clip(correct_probabilities, 1e-12, 1.0)

    losses = -np.log(correct_probabilities)

    return float(np.mean(losses))

# derivative of average cross-entropy loss with respect to y_pred
def cross_entropy_derivative(y_true, y_pred):
    
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    batch_size = y_true.shape[0]
    y_pred_clipped = np.clip(y_pred, 1e-12, 1.0)

    grad = np.zeros_like(y_pred, dtype=np.float64)
    grad[np.arange(batch_size), y_true] = -1.0 / y_pred_clipped[
        np.arange(batch_size), y_true
    ]
    
    return grad / batch_size