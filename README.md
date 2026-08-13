# Spam Neural Network

A simple neural network project for classifying text messages as either **Spam** or **Ham** (legitimate messages).

The project is designed as a learning-oriented implementation of a basic neural network, covering the complete workflow from preparing text data to training the model and making predictions.

---

## 1. Project Overview

The goal of this project is to build a neural network that can determine whether a given message is:

* **Ham (`0`)** → a normal/legitimate message
* **Spam (`1`)** → an unwanted or suspicious message

For example:

```text
"Can you send me the assignment?"
→ Ham

"Congratulations! You won a free prize!"
→ Spam
```

The model also produces a probability indicating how confident it is in its prediction.

Example:

```text
Predicted: spam
Probability: 0.9999
```

This means the model estimates approximately a **99.99% probability of spam**.

---

# 2. How the System Works

The overall pipeline is:

```text
                Text Message
                     │
                     ▼
             Text Preprocessing
                     │
                     ▼
             Numerical Features
                     │
                     ▼
              Neural Network
                     │
                     ▼
              Model Prediction
                     │
             ┌───────┴────────┐
             ▼                ▼
           Ham              Spam
            0                 1
```

During training, the process is slightly different:

```text
Training Data
     │
     ▼
Preprocess Messages
     │
     ▼
Convert Text → Numbers
     │
     ▼
Neural Network
     │
     ▼
Prediction
     │
     ▼
Calculate Loss
     │
     ▼
Backpropagation
     │
     ▼
Update Weights
     │
     ▼
Repeat for multiple epochs
```

---

# 3. Project Structure

The project follows this general structure:

```text
spam-neural-network/
│
├── src/
│   ├── train.py
│   └── ...
│
├── data/
│   └── ...
│
├── README.md
│
└── ...
```

The exact files may depend on the current version of the project.

The main entry point for training is:

```text
src/train.py
```

---

# 4. Requirements

You need:

* Python 3.x
* PyTorch
* NumPy
* A terminal such as PowerShell, Command Prompt, or Linux/macOS terminal
* Git (optional, but recommended)

---

# 5. Clone the Repository

If you are getting the project from GitHub:

```bash
git clone <repository-url>
```

Move into the project:

```bash
cd spam-neural-network
```

---

# 6. Create a Virtual Environment

It is recommended to use a Python virtual environment.

On Windows:

```powershell
python -m venv venv
```

Activate it:

```powershell
venv\Scripts\activate
```

You should then see something similar to:

```text
(venv) PS C:\...\spam-neural-network>
```

On Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

---

# 7. Install Dependencies

Install the required Python packages:

```bash
pip install torch numpy
```

If the project contains a `requirements.txt` file, you can instead run:

```bash
pip install -r requirements.txt
```

---

# 8. Train the Neural Network

From the project root directory, run:

```bash
python src/train.py
```

On Windows, the project can therefore be run with:

```powershell
PS C:\Users\USER\OneDrive\Desktop\Projects\spam-neural-network> python src/train.py
```

The training script will run the neural network for multiple epochs and periodically print the training loss.

Example:

```text
Epoch 0 | Loss: 0.6932
Epoch 500 | Loss: 0.0066
Epoch 1000 | Loss: 0.0020
Epoch 1500 | Loss: 0.0011
Epoch 2000 | Loss: 0.0008
Epoch 2500 | Loss: 0.0006
Epoch 3000 | Loss: 0.0005
Epoch 3500 | Loss: 0.0004
Epoch 4000 | Loss: 0.0003
Epoch 4500 | Loss: 0.0003
```

---

# 9. Understanding the Training Output

The output contains:

```text
Epoch 500 | Loss: 0.0066
```

### Epoch

An **epoch** represents one complete training iteration over the training process/data as implemented by the project.

The project currently trains for approximately:

```text
5000 epochs
```

### Loss

The loss measures how different the model's predictions are from the expected labels.

Generally:

```text
Higher loss
    ↓
Worse predictions

Lower loss
    ↓
Better predictions
```

In the observed training run, the loss decreased from:

```text
0.6932
```

to approximately:

```text
0.0003
```

This indicates that the model successfully fitted the provided training examples.

---

# 10. Understanding the Prediction Output

After training, the program evaluates example messages.

Example:

```text
Hey are we still meeting today?
Actual: 0 | Predicted: ham | Probability: 0.0002
```

The components mean:

### Message

```text
Hey are we still meeting today?
```

The input text given to the model.

### Actual

```text
Actual: 0
```

The correct label.

The project uses:

```text
0 = Ham
1 = Spam
```

### Predicted

```text
Predicted: ham
```

The class selected by the model.

### Probability

```text
Probability: 0.0002
```

The model's estimated spam probability.

For example:

```text
0.0002 ≈ 0.02%
```

So the model is highly confident that the message is not spam.

---

# 11. Example Spam Prediction

```text
Congratulations! You won a free prize!
Actual: 1 | Predicted: spam | Probability: 1.0000
```

Here:

```text
Actual = 1
```

means the message is spam.

The model predicted:

```text
spam
```

with a probability close to:

```text
100%
```

---

# 12. Example Complete Output

A successful training run may look similar to:

```text
Epoch 0 | Loss: 0.6932
Epoch 500 | Loss: 0.0066
Epoch 1000 | Loss: 0.0020
...
Epoch 4500 | Loss: 0.0003

Predictions:

Hey are we still meeting today?
Actual: 0 | Predicted: ham | Probability: 0.0002

Congratulations! You won a free prize!
Actual: 1 | Predicted: spam | Probability: 1.0000
```

The program then continues evaluating the provided test messages.

---

# 13. What the Neural Network Learns

During training, the neural network adjusts its internal weights.

Initially:

```text
Input
  ↓
Random/initial weights
  ↓
Poor prediction
```

After training:

```text
Input
  ↓
Learned weights
  ↓
Better prediction
```

The learning cycle is:

```text
1. Give the model an input
        ↓
2. Model produces prediction
        ↓
3. Compare prediction with correct answer
        ↓
4. Calculate loss
        ↓
5. Calculate gradients
        ↓
6. Update neural-network weights
        ↓
7. Repeat
```

---

# 14. Training vs Prediction

There are two different concepts to keep in mind.

## Training

Training changes the neural network's weights.

```text
Training Data
     ↓
Neural Network
     ↓
Loss
     ↓
Backpropagation
     ↓
Weight Updates
```

## Prediction

Prediction uses the already-trained weights.

```text
New Message
     ↓
Trained Neural Network
     ↓
Prediction
```

During prediction, the model is not supposed to learn from the message.

---

# 15. Why the Loss Starts Around 0.693

The first output was:

```text
Epoch 0 | Loss: 0.6932
```

A binary classifier that initially predicts close to 50% probability for each class can produce a binary cross-entropy loss around:

```text
0.693
```

because:

```text
-ln(0.5) ≈ 0.693
```

As training progresses, the model becomes more confident in the correct class and the loss decreases.

---

# 16. Important Warning About Accuracy

A very low training loss does **not automatically mean the model is good at real-world spam detection**.

For example, the current examples contain very obvious spam signals:

```text
FREE
WIN
PRIZE
CLAIM
MONEY
URGENT
WINNER
```

The model may therefore learn simple patterns that separate the provided examples extremely well.

This is called **overfitting** if the model performs very well on training data but poorly on unseen data.

A stronger experiment would use separate:

```text
Training set
Validation set
Test set
```

For example:

```text
Dataset
   │
   ├── Training Data
   │       ↓
   │     Model
   │
   ├── Validation Data
   │       ↓
   │   Tune/check model
   │
   └── Test Data
           ↓
      Final evaluation
```

---

# 17. Recommended Next Improvements

This project is currently useful as a learning prototype.

Possible next improvements include:

### 1. Larger dataset

Use a larger collection of real SMS/email examples.

### 2. Train/test split

Separate training data from unseen evaluation data.

### 3. Validation set

Monitor validation loss during training.

### 4. Accuracy

Calculate classification accuracy.

### 5. Precision and recall

For spam detection, precision and recall are especially useful.

### 6. Confusion matrix

Analyze:

```text
                 Predicted
              Ham       Spam
Actual Ham    TN         FP
Actual Spam   FN         TP
```

### 7. Early stopping

Stop training when validation performance stops improving.

### 8. Better text representation

Experiment with different methods for converting text into numerical features.

### 9. Model checkpointing

Save the trained model so that it can be reused without retraining.

---

# 18. Running the Project Again

Every time you want to train the model:

```bash
cd spam-neural-network
```

Activate the virtual environment if you created one:

```powershell
venv\Scripts\activate
```

Then:

```bash
python src/train.py
```

---

# 19. Learning Objective

This project is intentionally small so that the entire neural-network training pipeline can be understood.

The key concepts to study from this implementation are:

1. Text preprocessing
2. Numerical representation of text
3. Neural-network architecture
4. Forward propagation
5. Prediction
6. Loss function
7. Backpropagation
8. Gradients
9. Optimizers
10. Learning rate
11. Epochs
12. Training vs inference
13. Model evaluation
14. Overfitting
15. Generalization

Understanding these concepts provides a foundation for more advanced machine-learning systems, including deep learning and reinforcement learning.

---

# 20. Quick Start

If Python and the dependencies are already installed:

```bash
git clone <repository-url>
cd spam-neural-network
pip install torch numpy
python src/train.py
```

That's it.

The training script will train the neural network and then display predictions for the example messages.
