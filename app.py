import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Mobile Product Segmentation", page_icon="📱", layout="wide")
st.title("📱 Mobile Product Segmentation & Recommendation System")
st.caption("Python • EDA • K-Means clustering • Similarity-based recommendations")

@st.cache_data
def load_csv(file):
    return pd.read_csv(file)

def find_col(columns, candidates):
    lower = {str(c).strip().lower(): c for c in columns}
    for candidate in candidates:
        if candidate in lower:
            return lower[candidate]
    for c in columns:
        cl = str(c).strip().lower().replace("_", " ").replace("-", " ")
        if any(candidate in cl for candidate in candidates):
            return c
    return None

uploaded = st.sidebar.file_uploader("Upload Global Mobile Reviews CSV", type=["csv"])
if uploaded is None:
    st.info("Upload your Global Mobile Reviews CSV file in the left panel to start.")
    st.write("The app will clean the data, explore it, create four example clusters, and recommend similar mobiles.")
    st.stop()

try:
    raw = load_csv(uploaded)
except Exception as e:
    st.error(f"Could not read the CSV: {e}")
    st.stop()

if raw.empty:
    st.error("The uploaded CSV has no rows.")
    st.stop()

df = raw.copy()
df.columns = [str(c).strip() for c in df.columns]
name_col = find_col(df.columns, ["product name", "mobile name", "phone name", "model", "product", "device"])
brand_col = find_col(df.columns, ["brand", "manufacturer"])
price_col = find_col(df.columns, ["price", "cost", "amount"])
rating_col = find_col(df.columns, ["rating", "stars", "review score"])

# Convert object columns that look numeric (e.g. currency symbols and commas removed).
for c in df.columns:
    if df[c].dtype == "object":
        cleaned = df[c].astype(str).str.replace(r"[,₹$€£]", "", regex=True).str.strip()
        numeric = pd.to_numeric(cleaned, errors="coerce")
        if numeric.notna().mean() >= 0.70:
            df[c] = numeric

missing_before = int(df.isna().sum().sum())
duplicates_before = int(df.duplicated().sum())
df = df.drop_duplicates().copy()

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
if not numeric_cols:
    st.error("No numeric columns were detected. The dataset needs numeric product features such as price, rating, RAM, storage, battery, or camera.")
    st.write("Detected columns:", list(df.columns))
    st.stop()

# Remove columns that are entirely missing or constant.
numeric_cols = [c for c in numeric_cols if df[c].notna().any() and df[c].nunique(dropna=True) > 1]
if not numeric_cols:
    st.error("No useful numeric feature columns remain after checking missing and constant values.")
    st.stop()

default_features = numeric_cols[:]
features = st.sidebar.multiselect("Numeric features for clustering/recommendations", numeric_cols, default=default_features)
if not features:
    st.warning("Select at least one numeric feature in the sidebar.")
    st.stop()

imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(df[features])
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

n_clusters = min(4, len(df))
if n_clusters < 2:
    st.error("At least two product rows are needed for clustering.")
    st.stop()

kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# Describe clusters by their average price when available; otherwise use feature averages.
if price_col and price_col in df.columns and pd.api.types.is_numeric_dtype(df[price_col]):
    medians = df.groupby("Cluster")[price_col].median().sort_values()
    segment_names = {}
    labels = ["Budget", "Mid-range", "Premium", "High-end"]
    for rank, cluster_id in enumerate(medians.index):
        segment_names[cluster_id] = labels[min(rank, len(labels)-1)]
    df["Segment"] = df["Cluster"].map(segment_names)
else:
    df["Segment"] = df["Cluster"].apply(lambda x: f"Segment {x + 1}")

st.subheader("1. Dataset overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows after duplicate removal", f"{len(df):,}")
c2.metric("Columns", len(df.columns))
c3.metric("Missing cells before cleaning", f"{missing_before:,}")
c4.metric("Duplicate rows removed", f"{duplicates_before:,}")
st.dataframe(df.head(10), use_container_width=True)

with st.expander("Data quality and summary"):
    st.write("Missing values by column (after duplicate removal)")
    st.dataframe(df.isna().sum().rename("Missing values").to_frame())
    st.write("Numeric summary")
    st.dataframe(df[features].describe().T, use_container_width=True)

st.subheader("2. Exploratory data analysis")
left, right = st.columns(2)
with left:
    if brand_col:
        brand_counts = df[brand_col].fillna("Unknown").astype(str).value_counts().head(15).reset_index()
        brand_counts.columns = ["Brand", "Products"]
        st.plotly_chart(px.bar(brand_counts, x="Brand", y="Products", title="Top brands by product count"), use_container_width=True)
    else:
        st.plotly_chart(px.histogram(df, x=features[0], title=f"Distribution of {features[0]}"), use_container_width=True)
with right:
    if price_col and rating_col and price_col in df and rating_col in df:
        st.plotly_chart(px.scatter(df, x=price_col, y=rating_col, color="Segment",
                                  hover_name=name_col if name_col else None,
                                  title="Price vs rating by segment"), use_container_width=True)
    else:
        st.plotly_chart(px.histogram(df, x=features[-1], title=f"Distribution of {features[-1]}"), use_container_width=True)

st.subheader("3. Product segmentation using K-Means")
cluster_summary = df.groupby(["Cluster", "Segment"])[features].mean().round(2).reset_index()
st.dataframe(cluster_summary, use_container_width=True)
if len(features) >= 2:
    st.plotly_chart(px.scatter(df, x=features[0], y=features[1], color="Segment",
                              hover_name=name_col if name_col else None,
                              title="Product clusters (first two selected features)"), use_container_width=True)
else:
    st.plotly_chart(px.histogram(df, x=features[0], color="Segment", title="Product clusters"), use_container_width=True)

st.subheader("4. Similar product recommendations")
display_col = name_col or df.columns[0]
product_labels = df[display_col].fillna("Unknown").astype(str)
# Make duplicate names distinguishable in the dropdown.
options = [f"{i} | {product_labels.iloc[i]}" for i in range(len(df))]
selected = st.selectbox("Choose a mobile product", options)
selected_idx = int(selected.split(" | ", 1)[0])
similarities = cosine_similarity(X_scaled[selected_idx:selected_idx+1], X_scaled).flatten()
ranked = np.argsort(similarities)[::-1]
ranked = [i for i in ranked if i != selected_idx][:5]
recommendations = df.iloc[ranked].copy()
recommendations["Similarity score"] = np.round(similarities[ranked], 3)
show_cols = [c for c in [display_col, brand_col, price_col, rating_col, "Segment", "Similarity score"] if c and c in recommendations.columns]
show_cols = list(dict.fromkeys(show_cols))
st.write(f"Products similar to **{product_labels.iloc[selected_idx]}**")
st.dataframe(recommendations[show_cols], use_container_width=True)

st.subheader("5. Business insights")
st.write(f"- The analysis grouped {len(df)} products into {n_clusters} clusters using {len(features)} selected numeric features.")
st.write(f"- The numeric features used were: {', '.join(map(str, features))}.")
if price_col and price_col in df:
    st.write("- Segment names are assigned by median price within each cluster; they are indicative labels, not official market categories.")
st.write("- Recommendations are based on cosine similarity across the selected, imputed and scaled numeric features.")
st.caption("This is an educational structured-data recommendation system. It does not use review text or true user-item interaction history.")
