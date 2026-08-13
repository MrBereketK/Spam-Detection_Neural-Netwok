import numpy as np

from activations import relu, sigmoid


class NeuralNetwork:

    def __init__(self, input_size, hidden_size):

        self.W1 = np.random.randn(
            hidden_size,
            input_size
        ) * 0.01

        self.b1 = np.zeros(
            (hidden_size, 1)
        )

        self.W2 = np.random.randn(
            1,
            hidden_size
        ) * 0.01

        self.b2 = np.zeros(
            (1, 1)
        )

    def forward(self, X):

        self.X = X

        self.Z1 = self.W1 @ X + self.b1

        self.A1 = relu(self.Z1)

        self.Z2 = self.W2 @ self.A1 + self.b2

        self.A2 = sigmoid(self.Z2)

        return self.A2

    def backward(self, Y):

        m = Y.shape[1]

        # Output layer gradient
        dZ2 = self.A2 - Y

        self.dW2 = (
            dZ2 @ self.A1.T
        ) / m

        self.db2 = (
            np.sum(dZ2, axis=1, keepdims=True)
        ) / m

        # Propagate gradient backwards
        dA1 = self.W2.T @ dZ2

        dZ1 = dA1 * (self.Z1 > 0)

        self.dW1 = (
            dZ1 @ self.X.T
        ) / m

        self.db1 = (
            np.sum(dZ1, axis=1, keepdims=True)
        ) / m