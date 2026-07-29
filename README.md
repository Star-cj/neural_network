# 🧠 Neural Network & Machine Learning for MNIST Digit Recognition

A machine learning project that recognizes handwritten digits using the **MNIST dataset**. This repository contains two different approaches:

1. **A Neural Network built completely from scratch using NumPy**
2. **Traditional Machine Learning models using Scikit-learn**

The project demonstrates how handwritten digit classification works from both a mathematical and practical machine learning perspective.

---

## 📌 Project Overview

This project uses the famous **MNIST Handwritten Digits Dataset** containing **42,000 images** of handwritten digits (0–9).

Each image consists of:

- **28 × 28 pixels**
- **784 features**
- **1 label (0–9)**

The goal is to train a model capable of correctly classifying handwritten digits.

---

## 📂 Repository Structure

```
neural_network/
│
├── neural_network.ipynb        # Machine Learning models (Random Forest, SVM, Logistic Regression, Decision Tree)
├── nural_network.ipynb         # Neural Network built from scratch using NumPy
├── nn.py                       # Python implementation
├── train.csv                   # MNIST dataset
├── best_mnist_model.joblib     # Saved best trained model
├── mnist_scaler.joblib         # Saved StandardScaler
└── README.md
```

---

# 🚀 Features

## Neural Network (NumPy)

Implemented completely from scratch without TensorFlow or PyTorch.

Includes:

- Weight initialization
- Forward propagation
- ReLU activation
- Softmax output
- One-hot encoding
- Backpropagation
- Gradient Descent
- Accuracy calculation
- Prediction visualization

---

## Machine Learning Models

The project also compares several Scikit-learn algorithms.

Models trained include:

- Logistic Regression
- Support Vector Machine (RBF Kernel)
- Random Forest
- Decision Tree

The best-performing model is automatically selected and saved.

---

# 📊 Dataset

Dataset used:

**MNIST Handwritten Digits**

Each row contains:

- Label (0–9)
- 784 pixel values

Dataset size:

- **42,000 samples**
- **785 columns**

Training/Test split:

- 80% Training
- 20% Testing

---

# 🛠 Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

---

# 📦 Installation

Clone the repository

```bash
git clone https://github.com/Star-cj/neural_network.git
```

Go inside the project

```bash
cd neural_network
```

Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib
```

---

# ▶ Running the Project

Run the notebook

```bash
jupyter notebook neural_network.ipynb
```

or

```bash
jupyter notebook nural_network.ipynb
```

You can also execute

```bash
python nn.py
```

---

# 📈 Model Comparison

| Model | Accuracy |
|---------|----------|
| Logistic Regression | 90.58% |
| SVM (RBF) | 95.85% |
| Random Forest | **96.25%** |
| Decision Tree | 84.76% |

The Random Forest classifier achieved the highest accuracy and is saved as:

```
best_mnist_model.joblib
```

The preprocessing scaler is saved as:

```
mnist_scaler.joblib
```

These results are taken directly from the notebook output. :contentReference[oaicite:0]{index=0}

---

# 🧠 Neural Network Architecture

The custom neural network uses:

```
Input Layer
784 neurons

↓

Hidden Layer
10 neurons
ReLU Activation

↓

Output Layer
10 neurons
Softmax Activation
```

Training uses:

- Gradient Descent
- Backpropagation
- Learning Rate = 0.1
- 1000 iterations

---

# 📊 Visualizations

The notebooks include:

- Model Accuracy Comparison
- Confusion Matrix
- Prediction Examples
- Misclassified Images
- Sample Digit Visualization

---

# 🔍 Prediction

The project allows prediction on:

- Test images
- Individual handwritten digits
- Custom pixel arrays

Example:

```python
prediction = predict_custom_image(pixel_values)
```

or

```python
predict_and_show_image(image_data)
```

---

# 💾 Saved Model

After training, the best model is automatically saved.

```python
joblib.dump(best_model, "best_mnist_model.joblib")
```

Load later using

```python
import joblib

model = joblib.load("best_mnist_model.joblib")
scaler = joblib.load("mnist_scaler.joblib")
```

---

# 📚 Learning Objectives

This repository demonstrates:

- Building a neural network from scratch
- Understanding forward propagation
- Understanding backpropagation
- Gradient descent optimization
- Comparing classical machine learning algorithms
- Evaluating classification models
- Saving and loading trained models

---

# 📸 Sample Output

```
Best Model:
Random Forest

Accuracy:
96.25%

Prediction:
8

Confidence:
84%
```

---

# 🔮 Future Improvements

- Implement Mini-batch Gradient Descent
- Add Adam Optimizer
- Add Dropout
- Improve Neural Network accuracy
- Implement Convolutional Neural Network (CNN)
- Build a Streamlit web application
- Train using TensorFlow/PyTorch for comparison

---

# 👨‍💻 Author

**Chigozie Emeafu**

GitHub: https://github.com/Star-cj

---

# ⭐ Support

If you found this project useful:

⭐ Star the repository

🍴 Fork it

🧠 Contribute improvements

---

## 📜 License

This project is open source and available under the **MIT License**.
