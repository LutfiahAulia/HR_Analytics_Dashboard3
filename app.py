import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

# ==========================
# KONFIGURASI HALAMAN
# ==========================
st.set_page_config(
    page_title="HR Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

# ==========================
# LOAD DATA
# ==========================
df = pd.read_csv("HR_Analytics.csv")

# ==========================
# LOAD MODEL
# ==========================
model = joblib.load("decision_tree.pkl")
encoders = joblib.load("label_encoders.pkl")

# ==========================
# SIDEBAR
# ==========================
st.sidebar.title("📊 HR Analytics")

menu = st.sidebar.radio(
    "Pilih Menu",
    [
        "🏠 Home",
        "📂 Dataset",
        "📈 Visualisasi",
        "🤖 Prediksi",
        "ℹ️ Tentang"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
"""
Dashboard HR Analytics

Python + Streamlit

Decision Tree Classifier
"""
)

# =====================================================
# HOME
# =====================================================

if menu == "🏠 Home":

    st.title("📊 HR Analytics Dashboard")

    st.markdown(
    """
    Dashboard ini digunakan untuk menganalisis data karyawan
    serta memprediksi kemungkinan seorang karyawan mengalami
    **Attrition (Resign)** menggunakan algoritma
    **Decision Tree Classifier**.
    """
    )

    st.markdown("---")

    total_employee = len(df)

    total_attrition = len(df[df["Attrition"]=="Yes"])

    attrition_rate = total_attrition/total_employee*100

    average_age = df["Age"].mean()

    average_income = df["MonthlyIncome"].mean()

    c1,c2,c3,c4,c5 = st.columns(5)

    c1.metric("Total Employee",total_employee)

    c2.metric("Total Attrition",total_attrition)

    c3.metric("Attrition Rate",f"{attrition_rate:.2f}%")

    c4.metric("Average Age",f"{average_age:.1f}")

    c5.metric("Average Income",f"${average_income:,.0f}")

    st.markdown("---")

    st.subheader("Tentang Dashboard")

    st.write("""
Dashboard ini dibuat untuk membantu bagian Human Resource (HR)
dalam menganalisis kondisi karyawan berdasarkan data historis.

Melalui dashboard ini pengguna dapat:

- Melihat kondisi umum perusahaan
- Melihat visualisasi data
- Menganalisis faktor penyebab Attrition
- Melakukan prediksi kemungkinan resign
""")

    st.success("Silakan pilih menu di sebelah kiri untuk mulai menggunakan dashboard.")

# =====================================================
# DATASET
# =====================================================

elif menu == "📂 Dataset":

    st.title("📂 Dataset HR Analytics")

    st.write("""
Halaman ini menampilkan informasi lengkap mengenai dataset
yang digunakan dalam proses analisis dan prediksi attrition
karyawan.
""")

    st.markdown("---")

    # ==========================
    # Informasi Dataset
    # ==========================

    col1, col2, col3 = st.columns(3)

    col1.metric("Jumlah Baris", df.shape[0])

    col2.metric("Jumlah Kolom", df.shape[1])

    col3.metric("Missing Value", int(df.isnull().sum().sum()))

    st.markdown("---")

    # ==========================
    # Preview Dataset
    # ==========================

    st.subheader("Preview Dataset")

    st.dataframe(df.head(10), use_container_width=True)

    st.markdown("---")

    # ==========================
    # Informasi Tipe Data
    # ==========================

    st.subheader("Informasi Dataset")

    info_df = pd.DataFrame({
        "Kolom": df.columns,
        "Tipe Data": df.dtypes.astype(str),
        "Missing Value": df.isnull().sum().values
    })

    st.dataframe(info_df, use_container_width=True)

    st.markdown("---")

    # ==========================
    # Statistik Deskriptif
    # ==========================

    st.subheader("Statistik Deskriptif")

    st.dataframe(df.describe(), use_container_width=True)

    st.markdown("---")

    # ==========================
    # Distribusi Attrition
    # ==========================

    st.subheader("Distribusi Attrition")

    attrition_count = df["Attrition"].value_counts().reset_index()

    attrition_count.columns = ["Attrition", "Jumlah"]

    fig = px.pie(
        attrition_count,
        names="Attrition",
        values="Jumlah",
        title="Distribusi Attrition"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.info("""
Dataset HR Analytics digunakan sebagai data utama dalam
pembuatan dashboard serta pelatihan model Decision Tree
untuk memprediksi kemungkinan seorang karyawan mengalami
attrition.
""")

# =====================================================
# VISUALISASI
# =====================================================

elif menu == "📈 Visualisasi":

    st.title("📈 Visualisasi Data HR Analytics")

    st.write("""
Halaman ini menampilkan berbagai visualisasi untuk membantu
menganalisis faktor-faktor yang berhubungan dengan attrition
karyawan.
""")

    st.markdown("---")

    # ==========================
    # Pie Chart Attrition
    # ==========================

    st.subheader("1. Persentase Attrition")

    attrition = df["Attrition"].value_counts().reset_index()
    attrition.columns = ["Attrition", "Jumlah"]

    fig = px.pie(
        attrition,
        names="Attrition",
        values="Jumlah",
        hole=0.4,
        title="Persentase Attrition"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ==========================
    # Distribusi Usia
    # ==========================

    st.subheader("2. Distribusi Usia Karyawan")

    fig = px.histogram(
        df,
        x="Age",
        nbins=20,
        title="Distribusi Usia"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ==========================
    # Department
    # ==========================

    st.subheader("3. Jumlah Karyawan Berdasarkan Department")

    dept = df["Department"].value_counts().reset_index()
    dept.columns = ["Department", "Jumlah"]

    fig = px.bar(
        dept,
        x="Department",
        y="Jumlah",
        text="Jumlah",
        title="Jumlah Karyawan per Department"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ==========================
    # Job Role
    # ==========================

    st.subheader("4. Jumlah Karyawan Berdasarkan Job Role")

    job = df["JobRole"].value_counts().reset_index()
    job.columns = ["JobRole", "Jumlah"]

    fig = px.bar(
        job,
        x="JobRole",
        y="Jumlah",
        text="Jumlah",
        title="Jumlah Karyawan per Job Role"
    )

    fig.update_layout(xaxis_tickangle=-45)

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ==========================
    # OverTime vs Attrition
    # ==========================

    st.subheader("5. Hubungan OverTime terhadap Attrition")

    fig = px.histogram(
        df,
        x="OverTime",
        color="Attrition",
        barmode="group",
        title="OverTime vs Attrition"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ==========================
    # Gender vs Attrition
    # ==========================

    st.subheader("6. Hubungan Gender terhadap Attrition")

    fig = px.histogram(
        df,
        x="Gender",
        color="Attrition",
        barmode="group",
        title="Gender vs Attrition"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ==========================
    # Monthly Income
    # ==========================

    st.subheader("7. Distribusi Monthly Income")

    fig = px.histogram(
        df,
        x="MonthlyIncome",
        nbins=30,
        title="Distribusi Monthly Income"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ==========================
    # Heatmap Korelasi
    # ==========================

    st.subheader("8. Heatmap Korelasi")

    numeric_df = df.select_dtypes(include="number")

    corr = numeric_df.corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        title="Heatmap Korelasi"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.success("""
Visualisasi ini membantu HR mengetahui pola-pola yang
berhubungan dengan attrition sehingga dapat digunakan
sebagai dasar pengambilan keputusan.
""")

# =====================================================
# PREDIKSI
# =====================================================

elif menu == "🤖 Prediksi":

    st.title("🤖 Prediksi Attrition Karyawan")

    st.write("""
Masukkan data karyawan di bawah ini untuk mengetahui
prediksi apakah karyawan tersebut berpotensi mengalami
**Attrition (Resign)** atau **Tidak Resign**
menggunakan model **Decision Tree Classifier**.
""")

    st.markdown("---")

    col1, col2 = st.columns(2)

    # ==========================
    # INPUT DATA
    # ==========================

    with col1:

        age = st.number_input(
            "Age",
            min_value=int(df["Age"].min()),
            max_value=int(df["Age"].max()),
            value=30
        )

        monthly_income = st.number_input(
            "Monthly Income",
            min_value=int(df["MonthlyIncome"].min()),
            max_value=int(df["MonthlyIncome"].max()),
            value=5000
        )

        department = st.selectbox(
            "Department",
            sorted(df["Department"].unique())
        )

        jobrole = st.selectbox(
            "Job Role",
            sorted(df["JobRole"].unique())
        )

    with col2:

        gender = st.selectbox(
            "Gender",
            sorted(df["Gender"].unique())
        )

        marital = st.selectbox(
            "Marital Status",
            sorted(df["MaritalStatus"].unique())
        )

        business = st.selectbox(
            "Business Travel",
            sorted(df["BusinessTravel"].unique())
        )

        overtime = st.selectbox(
            "OverTime",
            sorted(df["OverTime"].unique())
        )

    st.markdown("---")

    # ==========================
    # PREDIKSI
    # ==========================

    if st.button("🔍 Prediksi"):

        input_data = pd.DataFrame([{
    "Department": encoders["Department"].transform([department])[0],
    "JobRole": encoders["JobRole"].transform([jobrole])[0],
    "Gender": encoders["Gender"].transform([gender])[0],
    "MaritalStatus": encoders["MaritalStatus"].transform([marital])[0],
    "OverTime": encoders["OverTime"].transform([overtime])[0],
    "BusinessTravel": encoders["BusinessTravel"].transform([business])[0],
    "Age": age,
    "MonthlyIncome": monthly_income
    }])

        prediction = model.predict(input_data)

        st.markdown("---")

        st.subheader("Hasil Prediksi")

        if prediction[0] == 1:

            st.error("⚠️ Karyawan diprediksi **BERPOTENSI RESIGN**")

            st.write("""
### Rekomendasi

HR sebaiknya melakukan evaluasi lebih lanjut terhadap
karyawan tersebut, misalnya:

- Melakukan sesi diskusi (one-on-one)
- Mengevaluasi beban kerja
- Memberikan peluang pengembangan karier
- Meningkatkan kesejahteraan atau benefit
- Meninjau kembali work-life balance
""")

        else:

            st.success("✅ Karyawan diprediksi **TIDAK RESIGN**")

            st.write("""
### Rekomendasi

Karyawan diperkirakan akan tetap bertahan di perusahaan.

Perusahaan tetap perlu menjaga kepuasan kerja,
memberikan kesempatan pengembangan karier,
serta mempertahankan lingkungan kerja yang baik.
""")

    st.markdown("---")

    st.info("""
Model yang digunakan adalah **Decision Tree Classifier**
yang telah dilatih menggunakan dataset HR Analytics.
Prediksi ini bersifat sebagai **alat bantu pengambilan keputusan**
dan bukan sebagai keputusan akhir.
""")

# =====================================================
# TENTANG
# =====================================================

elif menu == "ℹ️ Tentang":

    st.title("ℹ️ Tentang Project")

    st.markdown("""
## 📊 HR Analytics Dashboard

HR Analytics Dashboard merupakan aplikasi yang dikembangkan
untuk membantu proses analisis data karyawan serta
memprediksi kemungkinan terjadinya **Attrition (Resign)** menggunakan
metode **Machine Learning**.

Melalui dashboard ini pengguna dapat:

- Mengeksplorasi dataset HR Analytics
- Melihat visualisasi data secara interaktif
- Melakukan analisis faktor penyebab attrition
- Melakukan prediksi kemungkinan resign menggunakan Decision Tree
""")

    st.markdown("---")

    # ============================================
    # Informasi Dataset & Algoritma
    # ============================================

    col1, col2 = st.columns(2)

    with col1:

        st.info("""
### 📂 Dataset

Dataset yang digunakan merupakan **HR Analytics Dataset**
yang berisi informasi mengenai karyawan.

Kolom yang digunakan pada model prediksi:

- Age
- Department
- Job Role
- Gender
- Marital Status
- Business Travel
- OverTime
- Monthly Income

Target yang diprediksi:

**Attrition**
""")

    with col2:

        st.success("""
### 🤖 Algoritma

Algoritma yang digunakan adalah

**Decision Tree Classifier**

Decision Tree bekerja dengan membentuk pohon keputusan
berdasarkan pola pada data historis.

Setiap percabangan digunakan untuk menentukan apakah
karyawan diprediksi akan resign atau tidak.
""")

    st.markdown("---")

    # ============================================
    # Cara Kerja Sistem
    # ============================================

    st.subheader("⚙️ Cara Kerja Sistem")

    st.write("""
1. Dataset HR Analytics dibaca menggunakan Pandas.

2. Data kategorikal dikonversi menjadi numerik
menggunakan Label Encoder.

3. Dataset dibagi menjadi data latih dan data uji.

4. Model Decision Tree dilatih menggunakan data latih.

5. Model kemudian digunakan untuk memprediksi
kemungkinan Attrition berdasarkan data yang diinput pengguna.

6. Hasil prediksi ditampilkan pada halaman Prediksi.
""")

    st.markdown("---")

    # ============================================
    # Fungsi Dashboard
    # ============================================

    st.subheader("🎯 Fungsi Dashboard")

    st.write("""
Dashboard ini membantu Human Resource dalam:

✅ Memantau kondisi karyawan

✅ Mengetahui tingkat Attrition

✅ Melihat faktor-faktor penyebab Attrition

✅ Mendukung pengambilan keputusan berbasis data

✅ Membantu strategi retensi karyawan

✅ Mengidentifikasi karyawan yang berpotensi resign
""")

    st.markdown("---")

    # ============================================
    # Kelebihan Decision Tree
    # ============================================

    st.subheader("⭐ Alasan Menggunakan Decision Tree")

    st.write("""

Decision Tree dipilih karena:

- Mudah dipahami

- Mudah divisualisasikan

- Cepat diproses

- Cocok untuk klasifikasi

- Hasil prediksi mudah dijelaskan

- Akurasi cukup baik untuk dataset HR Analytics
""")

    st.markdown("---")

    # ============================================
    # Tools
    # ============================================

    st.subheader("🛠 Tools")

    st.table(pd.DataFrame({
        "Tools":[
            "Python",
            "Streamlit",
            "Pandas",
            "Plotly",
            "Scikit-Learn",
            "Joblib"
        ],
        "Fungsi":[
            "Bahasa Pemrograman",
            "Dashboard",
            "Pengolahan Data",
            "Visualisasi",
            "Machine Learning",
            "Menyimpan Model"
        ]
    }))

    st.markdown("---")

    # ============================================
    # Tim
    # ============================================

    st.subheader("👨‍💻 Tim Pengembang")

    st.table(pd.DataFrame({
        "Nama":[
            "Lutfiah Aulia",
            "Rohmah Mufidah",
            "Nafisah Fathimatuz Zahra"
        ],
        "NIM":[
            "2300016093",
            "2300016079",
            "2300016080"
        ]
    }))

    st.markdown("---")

    st.success("Terima kasih telah menggunakan HR Analytics Dashboard.")

    st.caption(
        "HR Analytics Dashboard | Decision Tree | Streamlit | Universitas Ahmad Dahlan"
    )