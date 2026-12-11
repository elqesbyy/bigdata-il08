import os

import pandas as pd
import pyarrow.parquet as pq
import streamlit as st
from pyarrow import fs

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_USER = os.getenv("MINIO_ROOT_USER", "minioadmin")
MINIO_PASSWORD = os.getenv("MINIO_ROOT_PASSWORD", "minioadmin123")
EXPORT_PATH = "lakehouse/gold/_export"

st.set_page_config(page_title="IL-08 Product Recommendations", layout="wide")


@st.cache_resource
def get_fs():
    return fs.S3FileSystem(
        access_key=MINIO_USER,
        secret_key=MINIO_PASSWORD,
        endpoint_override=MINIO_ENDPOINT,
        scheme="http",
    )


@st.cache_data(ttl=60)
def load(table):
    return pq.read_table(f"{EXPORT_PATH}/{table}", filesystem=get_fs()).to_pandas()


try:
    recs = load("gold_recommendations")
    rules = load("gold_association_rules")
    popular = load("gold_popular_products")
    names = load("gold_product_names")
except Exception as exc:
    st.error("Cannot read the Gold data from MinIO. Is the stack running and the pipeline executed?")
    st.exception(exc)
    st.stop()

name_map = dict(zip(names["product_id"], names["description"]))


def label(pid):
    return f"{name_map.get(pid, 'Unknown product')} ({pid})"


st.title("Product Recommendations - IL-08")
st.caption("Source: Gold layer (MinIO, lakehouse/gold/_export). Data is refreshed every 60 seconds.")

c1, c2, c3 = st.columns(3)
c1.metric("Customers with recommendations", f"{recs['customer_id'].nunique():,}")
c2.metric("Products", f"{len(popular):,}")
c3.metric("Association rules", f"{len(rules):,}")

tab1, tab2, tab3 = st.tabs(
    ["Recommendations per customer", "Frequently bought together", "Popular products"]
)

# ---------------- Tab 1: recommendations per customer ----------------
with tab1:
    st.subheader("Recommendations per customer")
    customers = sorted(recs["customer_id"].unique())
    cid = st.text_input("Customer ID", value=customers[0]).strip()
    st.caption(f"Try a known ID such as {customers[0]}, or an unknown one such as 99999 to see the cold-start fallback.")

    if cid in set(customers):
        r = recs[recs["customer_id"] == cid].sort_values("rank").copy()
        r["Product"] = r["product_id"].map(label)
        r["Score"] = r["score"].round(3)
        st.success(f"Top {len(r)} recommendations for customer {cid} (model: {r['source'].iloc[0]})")
        st.dataframe(
            r[["rank", "Product", "Score"]].rename(columns={"rank": "Rank"}),
            hide_index=True,
        )
    else:
        st.warning(f"Customer {cid} is unknown (cold start). Showing the most popular products instead.")
        top = popular.sort_values("popularity_rank").head(5).copy()
        top["Product"] = top["product_id"].map(label)
        st.dataframe(
            top[["popularity_rank", "Product", "total_quantity"]].rename(
                columns={"popularity_rank": "Rank", "total_quantity": "Quantity sold"}
            ),
            hide_index=True,
        )

# ---------------- Tab 2: frequently bought together ----------------
with tab2:
    st.subheader("Frequently bought together")
    antecedents = sorted(rules["antecedent"].unique(), key=label)
    choice = st.selectbox(
        "Product",
        options=["ALL"] + antecedents,
        format_func=lambda p: "All products (strongest rules)" if p == "ALL" else label(p),
    )
    min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.3, 0.05)

    view = rules[rules["confidence"] >= min_conf]
    if choice != "ALL":
        view = view[view["antecedent"] == choice]
    view = view.sort_values("lift", ascending=False).head(20).copy()

    if view.empty:
        st.info("No rule matches these filters.")
    else:
        view["If a customer buys"] = view["antecedent"].map(label)
        view["They often also buy"] = view["consequent"].map(label)
        view["Support"] = view["support"].round(4)
        view["Confidence"] = view["confidence"].round(2)
        view["Lift"] = view["lift"].round(1)
        st.dataframe(
            view[["If a customer buys", "They often also buy", "Support", "Confidence", "Lift"]],
            hide_index=True,
        )
    st.caption("Confidence: share of baskets with the first product that also contain the second. Lift above 1: bought together more often than by chance.")

# ---------------- Tab 3: popular products ----------------
with tab3:
    st.subheader("Popular products")
    metrics = {
        "Quantity sold": "total_quantity",
        "Revenue": "revenue",
        "Number of purchases": "nb_purchases",
        "Number of customers": "nb_customers",
    }
    m_label = st.selectbox("Rank by", list(metrics))
    top_n = st.slider("Number of products", 5, 30, 10)
    col = metrics[m_label]

    top = popular.sort_values(col, ascending=False).head(top_n).copy()
    top["Product"] = top["product_id"].map(label)
    st.bar_chart(top, x="Product", y=col, horizontal=True, sort=f"-{col}")
    st.dataframe(
        top[["Product", "total_quantity", "nb_purchases", "nb_customers", "revenue"]],
        hide_index=True,
    )
