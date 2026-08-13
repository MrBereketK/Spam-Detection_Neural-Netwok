import numpy as np

from preprocessing import (
    load_data,
    build_vocabulary,
    message_to_vector
)

from model import NeuralNetwork
from loss import binary_cross_entropy
from optimizer import update_parameters


# -------------------------
# Load data
# -------------------------

messages, labels = load_data(
    "data/raw/spam.csv"
)

vocabulary = build_vocabulary(messages)


# -------------------------
# Convert text → numbers
# -------------------------

X = np.array([
    message_to_vector(
        message,
        vocabulary
    )
    for message in messages
]).T


Y = np.array(labels).reshape(1, -1)


# -------------------------
# Create model
# -------------------------

model = NeuralNetwork(
    input_size=X.shape[0],
    hidden_size=8
)


# -------------------------
# Training
# -------------------------

epochs = 5000

learning_rate = 0.1


for epoch in range(epochs):

    # Forward propagation
    predictions = model.forward(X)

    # Calculate loss
    loss = binary_cross_entropy(
        Y,
        predictions
    )

    # Backpropagation
    model.backward(Y)

    # Gradient descent
    update_parameters(
        model,
        learning_rate
    )

    if epoch % 500 == 0:

        print(
            f"Epoch {epoch} | Loss: {loss:.4f}"
        )


# -------------------------
# Final predictions
# -------------------------

predictions = model.forward(X)

print("\nPredictions:")

for i, prediction in enumerate(
    predictions[0]
):

    actual = labels[i]

    predicted = (
        "spam"
        if prediction >= 0.5
        else "ham"
    )

    print(
        f"{messages[i]}"
    )

    print(
        f"Actual: {actual} | "
        f"Predicted: {predicted} | "
        f"Probability: {prediction:.4f}\n"
    )