import streamlit as st
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix

st.set_page_config(page_title="Shopper Spectrum", layout="wide")

st.markdown("""
    <style>
    .main-title { font-size: 32px; font-weight: bold; color: #1E1E2F; margin-bottom: 20px; }
    .stButton>button { background-color: #FF4B4B; color: white; border-radius: 5px; }
    </style>
""", unsafe_allow_html=True)

# 1. Models aur Similarity Matrix ko dynamic load/calculate karna
@st.cache_resource
def load_all_data():
    # Clustering models load karna
    with open('kmeans_model.pkl', 'rb') as f:
        kmeans = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
        
    # Badi .pkl file ke bajaye seedhe data se dynamic calculation karna
    df = pd.read_csv('online_retail.csv', encoding='ISO-8859-1')
    df_clean = df.dropna(subset=['CustomerID'])
    df_clean = df_clean[~df_clean['InvoiceNo'].astype(str).str.startswith('C')]
    df_clean = df_clean[(df_clean['Quantity'] > 0) & (df_clean['UnitPrice'] > 0)]
    
    # Similarity matrix build karna
    customer_item_matrix = df_clean.pivot_table(index='CustomerID', columns='Description', values='Quantity', aggfunc='sum').fillna(0)
    item_customer_matrix = customer_item_matrix.T
    sparse_item_matrix = csr_matrix(item_customer_matrix.values)
    item_similarity = cosine_similarity(sparse_item_matrix)
    similarity_df = pd.DataFrame(item_similarity, index=item_customer_matrix.index, columns=item_customer_matrix.index)
    
    return kmeans, scaler, similarity_df

try:
    kmeans, scaler, similarity_df = load_all_data()
except FileNotFoundError:
    st.error("Error: Files missing hain! Kripya check karein ki kmeans_model.pkl, scaler.pkl aur online_retail.csv isi folder mein hain.")

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Clustering", "Recommendation"])

if page == "Home":
    st.markdown("<div class='main-title'>🛒 Shopper Spectrum: Customer Segmentation & Recommendations</div>", unsafe_allow_html=True)
    st.write("Welcome! Yeh application data analytics aur machine learning ka use karke customer segmentation aur product recommendations dikhati hai.")
    st.info("Baayein (Left) taraf diye gaye menu se 'Clustering' ya 'Recommendation' choose karein.")

elif page == "Clustering":
    st.markdown("<div class='main-title'>Customer Segmentation</div>", unsafe_allow_html=True)
    st.write("Customer ke purchase behavior ke hisab se unka group/segment predict karein.")
    
    recency = st.number_input("Recency (days since last purchase)", min_value=0, value=325)
    frequency = st.number_input("Frequency (number of purchases)", min_value=1, value=1)
    monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=765322.0)
    
    if st.button("Predict Segment"):
        input_data = np.array([[recency, frequency, monetary]])
        scaled_input = scaler.transform(input_data)
        cluster_pred = kmeans.predict(scaled_input)[0]
        cluster_map = {0: 'Regular', 1: 'Occasional', 2: 'High-Value', 3: 'At-Risk'}
        segment = cluster_map.get(cluster_pred, "Unknown")
        st.success(f"This customer belongs to: **{segment}**")

elif page == "Recommendation":
    st.markdown("<div class='main-title'>Product Recommender</div>", unsafe_allow_html=True)
    prod_name = st.text_input("Enter Product Name", value="WHITE HANGING HEART T-LIGHT HOLDER")
    
    if st.button("Recommend"):
        if prod_name in similarity_df.columns:
            similar_scores = similarity_df[prod_name].sort_values(ascending=False)
            top_products = similar_scores.iloc[1:6].index.tolist()
            st.write("### Recommended Products:")
            for p in top_products:
                st.markdown(f"- **{p}**")
        else:
            st.warning(f"Maaf kijiyega, '{prod_name}' naam ka product nahi mila. Kripya CAPITAL letters mein likhein.")