#!/usr/bin/env python
"""Streamlit dashboard: customer churn predictor + top risk factors."""
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")

st.title("Customer Churn Predictor")
st.write("Baseline model predicting which subscription customers will cancel, "
         "and the top risk factors driving churn.")

# ---------- Load model ----------
@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl")

art = load_model()
model = art["model"]
numeric_features = art["numeric_features"]
categorical_features = art["categorical_features"]
feature_columns = art["feature_columns"]

# ---------- Sidebar: single customer prediction ----------
st.sidebar.header("Predict for a customer")
inputs = {}
for col in numeric_features:
    inputs[col] = st.sidebar.number_input(col, value=0.0)
for col in categorical_features:
    vals = ["DSL", "Fiber optic", "No"] if col == "internet_service" else ["Yes", "No"]
    if col == "contract":
        vals = ["month-to-month", "one-year", "two-year"]
    if col == "payment_method":
        vals = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    if col == "gender":
        vals = ["Male", "Female"]
    inputs[col] = st.sidebar.selectbox(col, vals)

if st.sidebar.button("Predict churn"):
    row = pd.DataFrame([inputs])[feature_columns]
    prob = model.predict_proba(row)[0, 1]
    st.sidebar.metric("Churn probability", f"{prob:.1%}")
    st.sidebar.write("High risk" if prob > 0.5 else "Low risk")

# ---------- Load data for global insights ----------
@st.cache_data
def load_data():
    return pd.read_csv("churn_data.csv")

df = load_data()

# ---------- Top risk factors ----------
st.subheader("Top risk factors")

logreg = model.named_steps["model"]
prep = model.named_steps["prep"]

# Feature names after one-hot encoding
ohe = prep.named_transformers_["cat"]
cat_feature_names = ohe.get_feature_names_out(categorical_features).tolist()
all_feature_names = numeric_features + cat_feature_names

coefs = pd.Series(logreg.coef_[0], index=all_feature_names).sort_values(ascending=False)

top_pos = coefs.head(10).sort_values()
top_neg = coefs.tail(10).sort_values(ascending=True)

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Increases churn risk**")
    fig1 = px.bar(top_pos, x=top_pos.values, y=top_pos.index, orientation="h",
                  color=top_pos.values, color_continuous_scale="Reds")
    fig1.update_layout(showlegend=False, height=400)
    st.plotly_chart(fig1, use_container_width=True)
with col2:
    st.markdown("**Decreases churn risk**")
    fig2 = px.bar(top_neg, x=top_neg.values, y=top_neg.index, orientation="h",
                  color=top_neg.values, color_continuous_scale="Greens")
    fig2.update_layout(showlegend=False, height=400)
    st.plotly_chart(fig2, use_container_width=True)

# ---------- Churn by key categorical ----------
st.subheader("Churn rate by contract type")
contract_churn = df.groupby("contract")["churn"].mean().reset_index()
fig3 = px.bar(contract_churn, x="contract", y="churn", text_auto=".1%",
              color="churn", color_continuous_scale="Reds",
              labels={"churn": "Churn rate"})
fig3.update_layout(showlegend=False)
st.plotly_chart(fig3, use_container_width=True)

st.subheader("Churn rate by tech support")
ts_churn = df.groupby("tech_support")["churn"].mean().reset_index()
fig4 = px.bar(ts_churn, x="tech_support", y="churn", text_auto=".1%",
              color="churn", color_continuous_scale="Reds",
              labels={"churn": "Churn rate"})
fig4.update_layout(showlegend=False)
st.plotly_chart(fig4, use_container_width=True)

st.subheader("Dataset preview")
st.dataframe(df.head())
