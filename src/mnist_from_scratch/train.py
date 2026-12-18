
import numpy as np

from mnist_from_scratch.data_loader import MnistDataloader
from mnist_from_scratch.preprocessing import preprocess_data
from mnist_from_scratch.neural_network import NeuralNetwork
from mnist_from_scratch.loss import cross_entropy


# Training configuration
EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 0.01



def evaluate(model, X_test, y_test):

    # Get probabilities for all test images
    probabilities = model.forward(X_test)

    # Convert probabilities into predicted digit labels
    predictions = np.argmax(probabilities, axis=1)

    # Count how many predictions match the actual labels
    accuracy = np.mean(predictions == y_test)

    return accuracy



def train():

    # 1. Load MNIST dataset
    loader = MnistDataloader(
        "data/train-images.idx3-ubyte",
        "data/train-labels.idx1-ubyte",
        "data/t10k-images.idx3-ubyte",
        "data/t10k-labels.idx1-ubyte"
    )

    (X_train, y_train), (X_test, y_test) = loader.load_data()
    # 2. Normalize and flatten images
    X_train, X_test = preprocess_data(X_train, X_test)

    # 3. Create neural network
    model = NeuralNetwork()

    # Number of training images
    num_samples = X_train.shape[0]

    # 4. Start training
    for epoch in range(EPOCHS):

        # Shuffle training images for this epoch
        indices = np.random.permutation(num_samples)

        total_loss = 0.0

        # Process one mini-batch at a time
        for start in range(0, num_samples, BATCH_SIZE):

            batch_indices = indices[start:start + BATCH_SIZE]

            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]

            # Forward propagation
            predictions = model.forward(X_batch)

            # Calculate loss
            loss = cross_entropy(y_batch, predictions)
            total_loss += loss

            # Backpropagation
            model.backward(y_batch)

            # Update weights and biases
            model.update(LEARNING_RATE)

        # Average loss across all batches
        average_loss = total_loss / int(np.ceil(num_samples / BATCH_SIZE))

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {average_loss:.4f}"
        )
        
        accuracy = evaluate(model, X_test, y_test)

        print(f"Test Accuracy: {accuracy * 100:.2f}%")


if __name__ == "__main__":
    train()

