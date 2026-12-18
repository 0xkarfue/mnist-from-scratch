
import numpy as np


def preprocess_data(x_train, x_test):

    # Convert pixel values to float32 and normalize
    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    # Flatten images: (N, 28, 28) -> (N, 784)
    x_train = x_train.reshape(x_train.shape[0], -1)
    x_test = x_test.reshape(x_test.shape[0], -1)

    return x_train, x_test
