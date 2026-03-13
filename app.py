import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans

st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

# Background styling
st.markdown("""
<style>
body {
    background-color: #F3E8FF;
}
.metric-box {
    background: linear-gradient(135deg,#7C3AED,#A855F7);
    padding:20px;
    border-radius:12px;
    color:white;
    text-align:center;
}
</style>
""", unsafe_allow_html=True)

st.title("💜 AI Customer Segmentation Dashboard")

st.write("Interactive analytics to understand customer behavior and segments.")

df = pd.read_csv("Mall_Customers.csv")

# Sidebar Filters
st.sidebar.header("Filters")

gender = st.sidebar.multiselect(
    "Select Gender",
    df["Genre"].unique(),
    default=df["Genre"].unique()
)

df = df[df["Genre"].isin(gender)]

# KPIs
total_customers = df.shape[0]
avg_income = df["Annual Income (k$)"].mean()
avg_spending = df["Spending Score (1-100)"].mean()

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", total_customers)
col2.metric("Average Income", round(avg_income,2))
col3.metric("Average Spending Score", round(avg_spending,2))

st.markdown("---")

# Clustering
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

kmeans = KMeans(n_clusters=5, random_state=42)
df["Cluster"] = kmeans.fit_predict(X)

# Chart 1
fig1 = px.scatter(
    df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    color=df["Cluster"].astype(str),
    size="Age",
    hover_data=["Genre"],
    title="Customer Segments"
)

# Chart 2
fig2 = px.histogram(
    df,
    x="Age",
    color="Cluster",
    title="Customer Age Distribution by Segment"
)

st.plotly_chart(fig2, use_container_width=True)

# Chart 3
segment_count = df["Cluster"].value_counts().reset_index()
segment_count.columns = ["Segment","Customers"]

fig3 = px.bar(
    segment_count,
    x="Segment",
    y="Customers",
    color="Segment",
    title="Customers per Segment",
    color_discrete_sequence=px.colors.qualitative.Vivid
)

st.plotly_chart(fig3, use_container_width=True)

# Dataset Table
st.subheader("Customer Dataset")
st.dataframe(df)