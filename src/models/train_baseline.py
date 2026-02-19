import pandas as pd
import numpy as np
import joblib
import os
import sys

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.data.preprocess import preprocess_text
from src.utils.evaluate import evaluate_model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def train_baseline(data_path='data/raw/synthetic_data.csv'):
    if not os.path.exists(data_path):
        print("Data file not found.")
        return

    print("Loading data...")
    df = pd.read_csv(data_path)
    
    # Preprocessing
    print("Preprocessing text...")
    df['processed_text'] = df['text'].apply(preprocess_text)
    
    X = df['processed_text']
    y = df['label']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # TF-IDF
    print("Vectorizing...")
    tfidf = TfidfVectorizer(max_features=5000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    # Logistic Regression
    print("Training Logistic Regression...")
    lr_model = LogisticRegression(random_state=42)
    lr_model.fit(X_train_tfidf, y_train)
    y_pred_lr = lr_model.predict(X_test_tfidf)
    evaluate_model(y_test, y_pred_lr, model_name="Logistic Regression")
    
    # Random Forest
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(random_state=42)
    rf_model.fit(X_train_tfidf, y_train)
    y_pred_rf = rf_model.predict(X_test_tfidf)
    evaluate_model(y_test, y_pred_rf, model_name="Random Forest")
    
    # Save models
    save_dir = 'src/models/saved'
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(lr_model, f'{save_dir}/lr_model.pkl')
    joblib.dump(rf_model, f'{save_dir}/rf_model.pkl')
    joblib.dump(tfidf, f'{save_dir}/tfidf_vectorizer.pkl')
    print(f"Models saved to {save_dir}")

if __name__ == "__main__":
    train_baseline()
