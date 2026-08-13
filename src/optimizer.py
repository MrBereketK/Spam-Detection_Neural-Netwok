def update_parameters(model, learning_rate):

    model.W1 -= learning_rate * model.dW1
    model.b1 -= learning_rate * model.db1

    model.W2 -= learning_rate * model.dW2
    model.b2 -= learning_rate * model.db2