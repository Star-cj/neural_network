import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix,classification_report

mnist=pd.read_csv('train.csv')

y, x= mnist['label'], mnist.drop('label',axis=1)

x_train,x_test, y_train, y_test=train_test_split(x,y,train_size=0.8, random_state=42)

print(f'The shape x: {x_train.shape} {x_test.shape} and y: {y_train.shape} {y_test.shape}')

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'SVM (RBF)': SVC(kernel='rbf', probability=True),
    'Random Forest': RandomForestClassifier(n_estimators=100),
    'Decision Tree': DecisionTreeClassifier(max_depth=10)
}

results = {}
best_model = None
best_accuracy = 0
best_model_name = ""
y_best_pred = None

all_predictions = {}

print("Training models...")
for name, model in models.items():
    print(f"\nTraining {name}...")
    
    if name in ['Logistic Regression', 'SVM (RBF)']:
        model.fit(x_train_scaled, y_train)
        y_pred = model.predict(x_test_scaled)
    else:
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
    
    all_predictions[name] = y_pred
    
    accuracy = accuracy_score(y_test, y_pred)
    results[name] = accuracy
    
    print(f"{name} Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred))
    
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name
        y_best_pred = y_pred

print(f"\n{'='*50}")
print(f"Best Model: {best_model_name}")
print(f"Best Accuracy: {best_accuracy:.4f}")
print(f"{'='*50}")

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
bars = plt.bar(results.keys(), results.values())
plt.ylabel('Accuracy')
plt.title('Model Comparison on MNIST')
plt.xticks(rotation=45)
plt.ylim(0, 1)
for i, (name, acc) in enumerate(results.items()):
    plt.text(i, acc + 0.01, f'{acc:.3f}', ha='center')

# Show confusion matrix
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title(f'Confusion Matrix of {best_model_name}')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

print("\nPredictions comparison for first 10 test samples:")
comparison_df = pd.DataFrame({
    'True Label': y_test.iloc[:10].values
})
for name, preds in all_predictions.items():
    comparison_df[name] = preds[:10]
print(comparison_df)

# Final best predictions are stored in y_best_pred
print(f"\nFinal best predictions (from {best_model_name}) shape: {y_best_pred.shape}")
print("First 10 best predictions:", y_best_pred[:10])

def show_misclassified(x_test, y_true, y_best_pred, num_examples=5):
    if isinstance(x_test, pd.DataFrame):
        x_test_np = x_test.values
    else:
        x_test_np = x_test
    
    misclassified = np.where(y_true.values != y_best_pred)[0]
    
    if len(misclassified) == 0:
        print("No misclassified examples!")
        return
    
    num_to_show = min(num_examples, len(misclassified))
    fig, axes = plt.subplots(1, num_to_show, figsize=(15, 3))
    
    # Handle case when only one image is shown
    if num_to_show == 1:
        axes = [axes]
    
    for i, idx in enumerate(misclassified[:num_to_show]):
        image = x_test_np[idx].reshape(28, 28)
        axes[i].imshow(image, cmap='gray')
        axes[i].set_title(f'True: {y_true.iloc[idx]}\nPred: {y_best_pred[idx]}', color='red')
        axes[i].axis('off')
    
    plt.suptitle(f'Misclassified Examples: {best_model_name}', fontsize=14)
    plt.tight_layout()
    plt.show()


# Show misclassified examples using best model's predictions
print(f"\nShowing misclassified examples from {best_model_name}:")
show_misclassified(x_test, y_test, y_best_pred)

print("\nPredicteds comparison of first 10 test samples: ")
comparison_df=pd.DataFrame({
    'True Label': y_test.iloc[:10].values
})
for name, preds in all_predictions.items():
    comparison_df[name]=preds[:10]

print(comparison_df)

print(f'First best predictions (from {best_model_name}) shape: {y_best_pred}')
print(f'First 10 best predictions: {y_best_pred[:10]}')

# Visualize comparison
plt.figure(figsize=(10, 6))
plt.bar(results.keys(), results.values())
plt.ylabel('Accuracy')
plt.title('Model Comparison on MNIST Subset')
plt.xticks(rotation=45)
plt.ylim(0, 1)
for i, (name, acc) in enumerate(results.items()):
    plt.text(i, acc + 0.01, f'{acc:.3f}', ha='center')
plt.tight_layout()
plt.show()


def display_predictions_pandas(x_df, y_series, y_pred, num_samples=5):
    """
    Alternative version that explicitly handles pandas objects
    """
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
    if num_samples == 1:
        axes = [axes]

    # Reset index to ensure integer indexing works
    x_reset = x_df.reset_index(drop=True)
    y_reset = y_series.reset_index(drop=True)

    for i in range(num_samples):
        # Get the data using integer position
        image = x_reset.iloc[i].values.reshape(28, 28)
        
        axes[i].imshow(image, cmap='gray')
        axes[i].set_title(f'True: {y_reset.iloc[i]}\nPred: {y_pred[i]}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()


display_predictions_pandas(x_test, y_test, y_best_pred, num_samples=5)

