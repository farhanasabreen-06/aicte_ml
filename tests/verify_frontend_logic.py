import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import os

def test_inference():
    model_path = "src/models/saved/distilbert"
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return

    print("Loading model and tokenizer...")
    tokenizer = DistilBertTokenizer.from_pretrained(model_path)
    model = DistilBertForSequenceClassification.from_pretrained(model_path)
    
    test_texts = [
        "I am feeling great today! Life is good.",
        "I feel hopeless and I don't want to get out of bed."
    ]
    
    print("Running inference test...")
    for text in test_texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            pred_class = torch.argmax(probs, dim=-1).item()
            
        labels = ["Normal", "Potential Depression/Anxiety"]
        print(f"Input: {text}")
        print(f"Prediction: {labels[pred_class]}")
        print("-" * 20)

if __name__ == "__main__":
    test_inference()
