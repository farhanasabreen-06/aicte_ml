# AI-powered Mental Health Early Detection System

A machine learning project to detect early signs of depression, anxiety, and stress from text, with an optional prototype for speech analysis.

## Features
-   **Text Analysis**: Uses a fine-tuned **DistilBERT** model to classify text as "Normal" or "Potential Depression/Anxiety".
-   **Web Interface**: User-friendly Streamlit app for real-time analysis.
-   **Admin Dashboard**: Monitoring tool for professionals to view risk statistics.
-   **Speech Analysis**: Prototype script to extract audio features associated with emotional state.

## Project Structure
```
AICTE_ML/
├── data/                   # Data storage
│   ├── raw/                # Synthetic/Original datasets
├── notebooks/              # EDA and experiment plots
├── src/
│   ├── data/               # Scripts for data generation & preprocessing
│   ├── models/             # Training scripts (Baseline & Transformer)
│   ├── utils/              # Helper functions
│   ├── visualization/      # EDA scripts
│   ├── app.py              # Main Streamlit Web App
│   └── dashboard.py        # Admin Dashboard
├── tests/                  # Integrity & logic tests
├── requirements.txt        # Dependencies
└── README.md               # Project documentation
```

## How to Run Locally

### 1. Setup Environment
```bash
pip install -r requirements.txt
python -m nltk.downloader punkt stopwords punkt_tab
```

### 2. Generate Data
Create synthetic training data:
```bash
python src/data/make_dataset.py
```

### 3. Train Models
Train the advanced DistilBERT model (Required for the App):
```bash
python src/models/train_transformer.py
```
*(Optional) Train baseline models:*
```bash
python src/models/train_baseline.py
```

### 4. Run the Web App
Launch the main interface:
```bash
streamlit run src/app.py
```

### 5. Run the Dashboard
Launch the admin dashboard:
```bash
streamlit run src/dashboard.py
```

### 6. Test Speech Analysis
Generate a dummy wav file and run analysis:
```bash
python tests/create_dummy_wav.py
python src/data/speech_analysis.py
```

## Deployment
See [DEPLOYMENT.md](DEPLOYMENT.md) for instructions on how to deploy to Streamlit Cloud.
