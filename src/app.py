import streamlit as st
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import numpy as np
import os

# Page Config
st.set_page_config(
    page_title="Mental Health Early Detection",
    page_icon="🧠",
    layout="centered"
)

# Load Model & Tokenizer
@st.cache_resource
def load_model():
    model_path = "src/models/saved/distilbert"
    if not os.path.exists(model_path):
        st.error(f"Model not found at {model_path}. Please run training first.")
        return None, None
    
    tokenizer = DistilBertTokenizer.from_pretrained(model_path)
    model = DistilBertForSequenceClassification.from_pretrained(model_path)
    return tokenizer, model

tokenizer, model = load_model()

# UI Layout
st.title("🧠 AI-powered Mental Health Early Detection")
st.markdown("""
This tool uses a fine-tuned **DistilBERT** model to analyze text for early signs of depression, anxiety, or stress.
Please enter a journal entry, a thought, or a message below.
""")

text_input = st.text_area("Enter your text here:", height=150, placeholder="I'm feeling...")

if st.button("Analyze"):
    if not text_input.strip():
        st.warning("Please enter some text to analyze.")
    elif model is None:
        st.error("Model not loaded.")
    else:
        with st.spinner("Analyzing..."):
            # Tokenize
            inputs = tokenizer(text_input, return_tensors="pt", truncation=True, padding=True, max_length=512)
            
            # Predict
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                probs = torch.nn.functional.softmax(logits, dim=-1)
                
            # Result
            pred_class = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][pred_class].item()
            
            # 0: Normal, 1: Depression/Anxiety (based on our synthetic generation)
            labels = ["Normal", "Potential Depression/Anxiety"]
            result = labels[pred_class]
            
            st.divider()
            
            if pred_class == 1:
                st.error(f"**Prediction:** {result}")
                st.write(f"**Confidence:** {confidence:.2%}")
                st.markdown("### 🛑 Recommendation")
                st.markdown("""
                It seems like you might be going through a tough time. Please consider:
                - Talking to a close friend or family member.
                - seeking professional help.
                - **Helpline**: 988 (Suicide & Crisis Lifeline) or your local emergency number.
                """)
            else:
                st.success(f"**Prediction:** {result}")
                st.write(f"**Confidence:** {confidence:.2%}")
                st.markdown("### ✅ Recommendation")
                st.markdown("Great to hear! Keep maintaining a healthy routine with good sleep, exercise, and mindfulness.")

st.sidebar.title("About")
st.sidebar.info("""
**Project:** AI-powered Mental Health Detection
**Model:** DistilBERT (Fine-tuned)
**Data:** Synthetic Mental Health Dataset
**Disclaimer:** This tool is for educational purposes only and is **NOT** a substitute for professional medical advice.
""")
