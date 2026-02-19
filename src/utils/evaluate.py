import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os

def evaluate_model(y_true, y_pred, model_name="Model", save_path="notebooks"):
    """
    Prints classification report and plots confusion matrix.
    """
    print(f"--- Evaluation for {model_name} ---")
    print(classification_report(y_true, y_pred))
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Depressed'], yticklabels=['Normal', 'Depressed'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {model_name}')
    
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(f"{save_path}/confusion_matrix_{model_name.lower().replace(' ', '_')}.png")
        print(f"Confusion matrix saved to {save_path}")
