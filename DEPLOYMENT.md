# Deployment Guide: Mental Health Detection App

This guide explains how to deploy the **Streamlit** application to the cloud so it can be accessed by others. We recommend **Streamlit Cloud** as it is free and integrates directly with GitHub.

## Prerequisites

1.  **GitHub Account**: You need a GitHub account.
2.  **Code on GitHub**: Push this entire project (`AICTE_ML` folder) to a new GitHub repository.

## Step-by-Step Deployment

### 1. Prepare for Cloud
Ensure your `requirements.txt` is up-to-date. It should look like this:
```text
pandas
numpy
scikit-learn
transformers
torch
streamlit
matplotlib
seaborn
nltk
spacy
wordcloud
accelerate>=0.21.0
librosa
```

### 2. Push to GitHub
If you haven't already:
```bash
git add .
git commit -m "Final version for deployment"
git branch -M main
# Create a repo on GitHub website first, then:
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

### 3. Deploy to Streamlit Cloud
1.  Go to [share.streamlit.io](https://share.streamlit.io/).
2.  Log in with GitHub.
3.  Click **"New app"**.
4.  Select your repository (`YOUR_REPO_NAME`).
5.  Select the branch (`main`).
6.  **Main file path**: Enter `src/app.py`.
7.  Click **"Deploy"**.

### 4. Post-Deployment
- Streamlit Cloud will install dependencies from `requirements.txt`.
- It will then run `src/app.py`.
- **Note on Models**: 
    - The fine-tuned DistilBERT model (`src/models/saved/distilbert`) is approximately 250MB. GitHub has a file size limit of 100MB.
    - **Solution**: You need to use **Git LFS (Large File Storage)** to push the model files, or upload the model to the **Hugging Face Hub** and load it from there in `app.py`.

#### Option A: Using Git LFS (Easiest for now)
1.  Download Git LFS: https://git-lfs.github.com/
2.  In your project folder:
    ```bash
    git lfs install
    git lfs track "src/models/saved/distilbert/model.safetensors"
    git add .gitattributes
    git add src/models/saved/distilbert/model.safetensors
    git commit -m "Add model with LFS"
    git push origin main
    ```

#### Option B: Hugging Face Hub (Professional Way)
1.  Create an account on [Hugging Face](https://huggingface.co/).
2.  Upload your model folder `src/models/saved/distilbert` to a new Model repository.
3.  Change `src/app.py` to load from your Hugging Face repo ID instead of local path:
    ```python
    model_path = "YOUR_HF_USERNAME/YOUR_MODEL_NAME"
    ```

## Deploying the Dashboard
- You can deploy `src/dashboard.py` as a separate app on Streamlit Cloud following the same steps, just changing the **Main file path** to `src/dashboard.py`.
