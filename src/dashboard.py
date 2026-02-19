import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Mental Health Admin Dashboard", layout="wide")

st.title("Admin Dashboard: Mental Health Monitoring")

# Simulated Data
@st.cache_data
def load_data():
    # Simulate user data
    n_users = 1000
    data = {
        'user_id': range(1, n_users + 1),
        'risk_score': np.random.beta(2, 5, n_users), # skewed towards lower risk
        'last_active': pd.date_range(end=pd.Timestamp.now(), periods=n_users).tolist()
    }
    df = pd.DataFrame(data)
    df['risk_level'] = pd.cut(df['risk_score'], bins=[0, 0.3, 0.7, 1.0], labels=['Low', 'Medium', 'High'])
    return df

df = load_data()

# Key Metrics
col1, col2, col3 = st.columns(3)
col1.metric("Total Users", len(df))
col2.metric("High Risk Users", len(df[df['risk_level'] == 'High']))
col3.metric("Avg Risk Score", f"{df['risk_score'].mean():.2f}")

# Visualizations
col1, col2 = st.columns(2)

with col1:
    st.subheader("Risk Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x='risk_level', data=df, order=['Low', 'Medium', 'High'], ax=ax, palette="viridis")
    st.pyplot(fig)

with col2:
    st.subheader("Recent High Risk Activity")
    high_risk = df[df['risk_level'] == 'High'].sort_values('last_active', ascending=False).head(10)
    st.dataframe(high_risk[['user_id', 'risk_score', 'last_active']])

# Data Table
st.subheader("All User Data")
st.dataframe(df)
