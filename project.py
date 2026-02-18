import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

import os

st.set_page_config(page_title="COVID-19 Advanced Dashboard", layout="wide")
st.markdown("""
<style>
.big-font {
    font-size:22px !important;
    font-weight:600;
}
.section-title {
    font-size:20px;
    font-weight:600;
    margin-top:30px;
}
</style>
""", unsafe_allow_html=True)


st.title("🌍 Exploratory Data Analysis on Global COVID-19 dataset ")

# =====================================================
# 1. LOAD DATA (Your Original Dataset)
# =====================================================
@st.cache_data
def load_data():
    df = pd.read_csv('covid19_data.csv')
    return df

df = load_data()

st.subheader("Initial Dataset Preview")
st.dataframe(df.head())

# =====================================================
# 2. DATA CLEANING (YOUR ORIGINAL LOGIC)
# =====================================================
st.header("🧹 Data Cleaning")

df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(by=['date', 'location']).reset_index(drop=True)
df = df.drop_duplicates()

numeric_cols = [
    'total_cases', 'new_cases', 'total_deaths', 'new_deaths',
    'total_tests', 'new_tests', 'positive_rate', 'total_vaccinations'
]

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

st.success("Data Cleaned Successfully")

df.to_csv("cleaned_covid19_data.csv", index=False)

# =====================================================
# SIDEBAR CONTROLS
# =====================================================

st.sidebar.header("🔎 Dashboard Controls")

selected_countries = st.sidebar.multiselect(
    "Select Countries",
    sorted(df['location'].dropna().unique()),
    default=sorted(df['location'].dropna().unique())[:3]
)

start_date = st.sidebar.date_input("Start Date", df['date'].min())
end_date = st.sidebar.date_input("End Date", df['date'].max())

filtered_df = df[
    (df['location'].isin(selected_countries)) &
    (df['date'] >= pd.to_datetime(start_date)) &
    (df['date'] <= pd.to_datetime(end_date))
]

st.markdown("## 📊 Global Overview")

col1, col2, col3, col4 = st.columns(4)

total_cases = int(filtered_df['total_cases'].max())
total_deaths = int(filtered_df['total_deaths'].max())
total_vacc = int(filtered_df['total_vaccinations'].max()) if 'total_vaccinations' in filtered_df.columns else 0
avg_new_cases = int(filtered_df['new_cases'].mean())

col1.metric("Total Cases", f"{total_cases:,}")
col2.metric("Total Deaths", f"{total_deaths:,}")
col3.metric("Total Vaccinations", f"{total_vacc:,}")
col4.metric("Avg Daily Cases", f"{avg_new_cases:,}")


# =====================================================
# 3. MISSING VALUES
# =====================================================
st.header("📌 Missing Values Analysis")
st.dataframe(df.isnull().sum())

# =====================================================
# 4. DISTRIBUTION ANALYSIS
# =====================================================
st.header("📊 Distribution Analysis")

dist_cols = ['total_cases', 'new_cases', 'diabetes_prevalence', 'gdp_per_capita']
available_cols = [c for c in dist_cols if c in df.columns]

selected_dist = st.selectbox("Select Column for Distribution", available_cols)

fig1, ax1 = plt.subplots(figsize=(8,5))
sns.histplot(df[selected_dist], kde=True, ax=ax1)
ax1.set_title(f"Distribution of {selected_dist}")
st.pyplot(fig1)

# =====================================================
# 5. GLOBAL DAILY TRENDS
# =====================================================
st.header("📈 Global Trend")

global_daily = df.groupby('date')[['new_cases','new_deaths']].sum().reset_index()

fig2, ax2 = plt.subplots(figsize=(12,6))
sns.lineplot(data=global_daily, x='date', y='new_cases', ax=ax2)
ax2.set_title("Global Daily New Cases")
ax2.set_xlabel("Date")
ax2.set_ylabel("New Cases")
plt.xticks(rotation=45)
st.pyplot(fig2)


# =====================================================
# 6. SPIKE DETECTION
# =====================================================
st.header("🚨 Top 10 Global Case Spikes")

top_spikes = global_daily.sort_values(by='new_cases', ascending=False).head(10)
st.dataframe(top_spikes[['date', 'new_cases']])

# =====================================================
# 7. COUNTRY COMPARISON
# =====================================================
st.markdown("## 🌎 Country Trends")

fig_country, ax_country = plt.subplots(figsize=(12,6))

sns.lineplot(
    data=filtered_df,
    x='date',
    y='total_cases',
    hue='location',
    ax=ax_country
)

ax_country.set_title("Total Cases Over Time")
ax_country.set_xlabel("Date")
ax_country.set_ylabel("Total Cases")
plt.xticks(rotation=45)

st.pyplot(fig_country)


# =====================================================
# 8. CONTINENT COMPARISON
# =====================================================
st.markdown("## 🌍 Continent Comparison")

if 'continent' in df.columns:
    continent_data = df.groupby('continent')[['total_cases']].max().reset_index()

    fig_cont, ax_cont = plt.subplots(figsize=(10,6))
    sns.barplot(data=continent_data, x='continent', y='total_cases', ax=ax_cont)
    ax_cont.set_title("Total Cases by Continent")
    plt.xticks(rotation=45)

    st.pyplot(fig_cont)



# =====================================================
# 9. RECOVERIES (If Available)
# =====================================================
if 'total_recoveries' in df.columns:
    st.header("🩺 Recoveries by Country")

    recovery_df = df.groupby('location')['total_recoveries'].max().reset_index()

    fig_rec = sns.bar(recovery_df,
                     x='location',
                     y='total_recoveries',
                     title="Total Recoveries by Country")
    st.plotly_chart(fig_rec, use_container_width=True)

# =====================================================
# 10. CASE FATALITY RATE (CFR)
# =====================================================
st.header("⚰ Case Fatality Rate (CFR)")

cfr_df = df.groupby('location')[['total_cases','total_deaths']].max().reset_index()
cfr_df['CFR (%)'] = (cfr_df['total_deaths'] / cfr_df['total_cases']) * 100

st.dataframe(cfr_df.sort_values(by='CFR (%)', ascending=False).head(10))

# =====================================================
# 11. VACCINATION ANALYSIS
# =====================================================
if 'total_vaccinations' in df.columns:

    st.header("💉 Vaccination Trend")

    vacc_df = df.groupby('date')[['new_cases','total_vaccinations']].sum().reset_index()

    fig_vacc, ax_vacc = plt.subplots(figsize=(12,6))

    sns.lineplot(data=vacc_df, x='date', y='new_cases', label='New Cases', ax=ax_vacc)
    sns.lineplot(data=vacc_df, x='date', y='total_vaccinations', label='Total Vaccinations', ax=ax_vacc)

    ax_vacc.set_title("Cases vs Vaccinations Over Time")
    plt.xticks(rotation=45)

    st.pyplot(fig_vacc)


# =====================================================
# 12. CORRELATION HEATMAP
# =====================================================
st.header("🔬 Correlation Heatmap ")

numeric_df = df.select_dtypes(include='number')
corr = numeric_df.corr()

fig3, ax3 = plt.subplots(figsize=(10,8))
sns.heatmap(corr, cmap='coolwarm', annot=False, ax=ax3)
ax3.set_title("Correlation Matrix")
st.pyplot(fig3)

# =====================================================
# 13. DOWNLOAD CLEANED DATA
# =====================================================
st.header("⬇ Download Cleaned Dataset")

st.download_button(
    label="Download Cleaned CSV",
    data=df.to_csv(index=False),
    file_name="cleaned_covid19_data.csv",
    mime="text/csv"
)

st.success("✅ Dashboard Ready - Advanced Analysis Complete")
