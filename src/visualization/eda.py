import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os
import sys

# Add src to path to import preprocess
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.data.preprocess import preprocess_text

def run_eda(filepath='data/raw/synthetic_data.csv'):
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    df = pd.read_csv(filepath)
    print("Dataset Shape:", df.shape)
    print(df.head())
    
    # Class Distribution
    plt.figure(figsize=(6,4))
    sns.countplot(x='label', data=df)
    plt.title('Class Distribution (0: Normal, 1: Depression/Anxiety)')
    plt.savefig('notebooks/class_distribution.png')
    print("Saved class distribution plot to notebooks/class_distribution.png")

    # Word Cloud for Depression/Anxiety (Label 1)
    depressed_text = " ".join(df[df['label']==1]['text'])
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(depressed_text)
    
    plt.figure(figsize=(10,5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud - Depression/Anxiety')
    plt.savefig('notebooks/wordcloud_label_1.png')
    print("Saved wordcloud to notebooks/wordcloud_label_1.png")

if __name__ == "__main__":
    run_eda()
