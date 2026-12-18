neural-network-from-scratch/
│
├── data/
│   └── mnist/
│
├── docs/
│   ├── architecture.md
│   ├── mathematics.md
│   ├── forward-propagation.md
│   ├── backpropagation.md
│   ├── training.md
│   └── things-learned.md
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── activations.py
│   ├── layers.py
│   ├── neural_network.py
│   ├── loss.py
│   ├── optimizer.py
│   ├── train.py
│   └── predict.py
│
├── tests/
│   ├── test_activations.py
│   ├── test_layers.py
│   ├── test_gradients.py
│   └── test_network.py
│
└── README.md


- Matrix multiplication.
- Neurons, weights and biases.
- Partial derivatives.
- Chain rule.
- Activation functions.
- Loss functions.
- Cross-entropy.
- Gradient descent.
- Backpropagation fundamentals.


These are the first implementation responsibilities.
File	What you will implement
data_loader.py	Load MNIST images and labels
preprocessing.py	Flatten images and normalize pixel values
activations.py	ReLU, ReLU derivative, Softmax
layers.py	Linear transformation using weights and biases
neural_network.py	Connect the three layers
predict.py	Convert model outputs into digit predictions

Implement in this order:
1. activations.py — ReLU, ReLU derivative, softmax.
2. layers.py — forward calculation for a dense layer.
3. neural_network.py — connect the three layers.
4. loss.py — cross-entropy.
5. backpropagation — calculate all gradients.
6. optimizer.py — update weights and biases.
7. train.py — put everything together.