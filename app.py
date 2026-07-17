import streamlit as st
import pandas as pd
import plotly.express as px

# ==============================
# Konfigurasi Halaman
# ==============================
st.set_page_config(
    page_title="HR Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

# ==============================
# Membaca Dataset
# ==============================
df = pd.read_csv("HR_Analytics.csv")

# ==============================
# Judul Dashboard
# ==============================
st.title("HR Analytics Dashboard")
st.markdown("### Dashboard Analisis Data Karyawan")

st.markdown("---")

# ==============================
# KPI
# ==============================
total_employee = len(df)
total_attrition = len(df[df["Attrition"] == "Yes"])
attrition_rate = (total_attrition / total_employee) * 100
average_age = df["Age"].mean()
average_income = df["MonthlyIncome"].mean()

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Total Employee", total_employee)
col2.metric("Total Attrition", total_attrition)
col3.metric("Attrition Rate", f"{attrition_rate:.2f}%")
col4.metric("Average Age", f"{average_age:.1f}")
col5.metric("Average Income", f"${average_income:,.0f}")

st.markdown("---")

st.success("Dashboard berhasil dibuat. Selanjutnya kita akan menambahkan visualisasi data.")