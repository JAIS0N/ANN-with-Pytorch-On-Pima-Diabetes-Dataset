## Overview of the Project

This notebook builds an **Artificial Neural Network (ANN)** using **PyTorch** to classify whether a patient is diabetic or not based on the **Pima Indians Diabetes dataset**.

The workflow includes:

1. Loading and exploring the dataset  
2. Data preprocessing  
3. Train-test splitting  
4. Converting data to PyTorch tensors  
5. Building an ANN model  
6. Training the model  
7. Evaluating performance  
8. Saving and loading the model  
9. Making predictions on new data  

---

## 1. Importing and Exploring the Dataset

```python
import pandas as pd
df = pd.read_csv("diabetes.csv")
df.head()
```

### Explanation

- `pandas` is used for handling structured data.
- The dataset is loaded into a DataFrame.
- `head()` shows the first five rows.

---

```python
df.isnull().sum()
```

### Explanation

- Checks for missing values in each column.
- Ensures the dataset is clean before training.

---

## 2. Data Visualization

```python
import seaborn as sns
import numpy as np

df["Outcome"] = np.where(df["Outcome"] == 1, "Diabetic", "Not Diabetic")
sns.pairplot(df, hue="Outcome")
```

### Explanation

- Converts numeric target into labels for visualization.
- `pairplot` shows relationships between features.
- `hue` colors points by class label.

After visualization, reload the dataset:

```python
df = pd.read_csv("diabetes.csv")
```

---

## 3. Feature and Target Separation

```python
X = df.drop("Outcome", axis=1).values
y = df["Outcome"].values
```

### Explanation

- `X` contains independent variables.
- `y` contains the target variable.
- `.values` converts to NumPy arrays.

There are 8 input features:
- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BodyMassIndex
- DiabetesPedigreeFunction
- Age

---

## 4. Train-Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)
```

### Explanation

- 80 percent data for training.
- 20 percent data for testing.
- `random_state=0` ensures reproducibility.

---

## 5. Importing PyTorch Libraries

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
```

---

## 6. Converting Data to Tensors

```python
X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)
```

### Explanation

- Features must be FloatTensor.
- Targets must be LongTensor because CrossEntropyLoss expects integer class labels.

---

## 7. Creating the Artificial Neural Network Model

```python
class ANN_Model(nn.Module):

    def __init__(self, input_features=8, hidden1=20, hidden2=20, out_features=2):
        super().__init__()
        self.fc1 = nn.Linear(input_features, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.out = nn.Linear(hidden2, out_features)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.out(x)
        return x
```

### Architecture

- Input layer: 8 features  
- Hidden layer 1: 20 neurons  
- Hidden layer 2: 20 neurons  
- Output layer: 2 neurons  

Each linear layer performs:

Z = XWᵀ + b

ReLU activation introduces non-linearity.

Note: No Softmax is used because CrossEntropyLoss applies LogSoftmax internally.

---

## 8. Model Initialization

```python
torch.manual_seed(20)
model = ANN_Model()
```

- Ensures reproducible results.
- Creates model instance.

---

## 9. Loss Function and Optimizer

```python
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
```

### Explanation

- CrossEntropyLoss is used for classification.
- Adam optimizer updates weights using adaptive learning rates.

---

## 10. Training Loop

```python
epochs = 500
final_losses = []

for i in range(epochs):

    y_pred = model(X_train)
    loss = loss_function(y_pred, y_train)

    final_losses.append(loss.item())

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### Training Steps

1. Forward pass  
2. Compute loss  
3. Zero previous gradients  
4. Backpropagation  
5. Update weights  

---

## 11. Plotting Loss Curve

```python
import matplotlib.pyplot as plt

plt.plot(range(epochs), final_losses)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.show()
```

Shows how the loss decreases during training.

---

## 12. Making Predictions

```python
predictions = []

with torch.no_grad():
    for data in X_test:
        y_pred = model(data)
        predictions.append(y_pred.argmax().item())
```

- `no_grad()` disables gradient tracking.
- `argmax()` selects class with highest score.

---

## 13. Confusion Matrix and Accuracy

```python
from sklearn.metrics import confusion_matrix, accuracy_score

cm = confusion_matrix(y_test, predictions)
score = accuracy_score(y_test, predictions)

print(cm)
print(score)
```

### Confusion Matrix

|                | Predicted 0 | Predicted 1 |
|----------------|------------|------------|
| Actual 0       | True Negative | False Positive |
| Actual 1       | False Negative | True Positive |

Accuracy formula:

Accuracy = Correct Predictions / Total Predictions

---

## 14. Saving and Loading the Model

```python
torch.save(model, "diabetes.pt")
```

```python
model = torch.load("diabetes.pt")
model.eval()
```

- Saves trained model.
- Loads model for inference.
- `eval()` switches to evaluation mode.

---

## 15. Predicting New Data

```python
lst1 = [6.0, 130.0, 72.0, 40.0, 0.0, 25.6, 0.627, 45.0]
new_data = torch.tensor(lst1).float()

with torch.no_grad():
    output = model(new_data)
    prediction = output.argmax().item()

print(prediction)
```

- 0 means Not Diabetic  
- 1 means Diabetic  

---

## Summary

This project demonstrates:

- Data preprocessing  
- Artificial Neural Network creation  
- Forward and backward propagation  
- Model evaluation  
- Saving and loading models  
- Making predictions on new data  

It is a complete end-to-end deep learning classification workflow using PyTorch.
