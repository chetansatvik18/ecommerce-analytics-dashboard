import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.cluster import KMeans

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="E-Commerce Dashboard", layout="wide")

st.title("🛒 E-Commerce Analytics Dashboard")
st.markdown("### 📊 Business Insights Dashboard")
st.markdown("Analyze sales trends, customer behavior, and product performance.")

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv('data/cleaned_data.csv')

# -----------------------------
# SIDEBAR FILTERS
# -----------------------------
st.sidebar.header("🔍 Filters")

country = st.sidebar.multiselect(
    "Select Country",
    options=sorted(df['Country'].unique()),
    default=sorted(df['Country'].unique())
)

month = st.sidebar.multiselect(
    "Select Month",
    options=sorted(df['Month'].unique()),
    default=sorted(df['Month'].unique())
)

filtered_df = df[
    (df['Country'].isin(country)) &
    (df['Month'].isin(month))
]

# -----------------------------
# KPI SECTION
# -----------------------------
total_revenue = filtered_df['TotalPrice'].sum()
total_orders = filtered_df['InvoiceNo'].nunique()
total_customers = filtered_df['CustomerID'].nunique()

col1, col2, col3 = st.columns(3)

col1.metric("💰 Total Revenue", f"₹{round(total_revenue, 2)}")
col2.metric("📦 Total Orders", total_orders)
col3.metric("👥 Total Customers", total_customers)

# -----------------------------
# MONTHLY SALES TREND
# -----------------------------
st.subheader("📈 Monthly Sales Trend")

monthly_sales = filtered_df.groupby('Month')['TotalPrice'].sum().reset_index()

fig1 = px.line(
    monthly_sales,
    x='Month',
    y='TotalPrice',
    markers=True,
    title="Sales Trend Over Months"
)

st.plotly_chart(fig1, width='stretch')

# -----------------------------
# TOP PRODUCTS
# -----------------------------
st.subheader("🏆 Top 10 Products")

top_products = (
    filtered_df.groupby('Description')['Quantity']
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

fig2 = px.bar(
    top_products,
    x='Description',
    y='Quantity',
    title="Top Selling Products"
)

st.plotly_chart(fig2, width='stretch')

# -----------------------------
# SALES BY COUNTRY
# -----------------------------
st.subheader("🌍 Top Countries by Revenue")

country_sales = (
    filtered_df.groupby('Country')['TotalPrice']
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

fig3 = px.bar(
    country_sales,
    x='Country',
    y='TotalPrice',
    title="Revenue by Country"
)

st.plotly_chart(fig3, width='stretch')

# -----------------------------
# CUSTOMER SEGMENTATION
# -----------------------------
st.subheader("👥 Customer Segmentation")

customer_data = filtered_df.groupby('CustomerID').agg({
    'TotalPrice': 'sum',
    'InvoiceNo': 'nunique'
}).reset_index()

customer_data.columns = ['CustomerID', 'TotalSpending', 'TotalOrders']

X = customer_data[['TotalSpending', 'TotalOrders']]

kmeans = KMeans(n_clusters=3, random_state=42)
customer_data['Cluster'] = kmeans.fit_predict(X)

fig4 = px.scatter(
    customer_data,
    x='TotalSpending',
    y='TotalOrders',
    color=customer_data['Cluster'].astype(str),
    title="Customer Segments"
)

st.plotly_chart(fig4, width='stretch')

# Cluster summary
st.subheader("📌 Customer Insights")

cluster_summary = customer_data.groupby('Cluster').agg({
    'TotalSpending': 'mean',
    'TotalOrders': 'mean',
    'CustomerID': 'count'
}).reset_index()

st.dataframe(cluster_summary)

st.markdown("""
### 🔍 Insights:
- Cluster 0: Low spending customers → Target with discounts  
- Cluster 1: Medium customers → Retain with offers  
- Cluster 2: High value customers → Premium loyalty programs  
""")

# -----------------------------
# RECOMMENDATION SYSTEM (FAST + STABLE)
# -----------------------------
st.subheader("🛍️ Product Recommendation System")

# Top products
top_products = (
    filtered_df.groupby('Description')['Quantity']
    .sum()
    .sort_values(ascending=False)
)

product_list = top_products.head(50).index.tolist()

selected_product = st.selectbox("Select a product", product_list)

# Find related products
product_orders = filtered_df[filtered_df['Description'] == selected_product]['InvoiceNo']

related_products = (
    filtered_df[filtered_df['InvoiceNo'].isin(product_orders)]
    .groupby('Description')['Quantity']
    .sum()
    .sort_values(ascending=False)
)

related_products = related_products.drop(selected_product, errors='ignore')

st.write("### Recommended Products:")

for item in related_products.head(5).index:
    st.write(item)