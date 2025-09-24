import streamlit as st
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances_argmin


with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("centroids.pkl", "rb") as f:
    centroids = pickle.load(f)


st.title("🌍 Country Data Clustering App")

st.write("Enter the details about a country to predict its cluster.")

features = [
    'birth_rate', 'co2_emissions', 'days_to_start_business',
    'energy_usage', 'gdp', 'health_exp_pct_gdp', 'health_exp_capita',
    'infant_mortality_rate', 'internet_usage', 'lending_interest',
    'life_expectancy_female', 'life_expectancy_male', 'mobile_phone_usage',
    'number_of_records', 'population_014', 'population_1564',
    'population_65', 'population_total', 'population_urban',
    'tourism_inbound', 'tourism_outbound'
]

user_input = {}
for feature in features:
    value = st.text_input(f"{feature}", "", placeholder="Enter a number")
    
    if value.strip() == "":  
        user_input[feature] = 0.0
    else:
        try:
            user_input[feature] = float(value)
        except ValueError:
            st.error(f"⚠️ Invalid input for {feature}, defaulting to 0.0")
            user_input[feature] = 0.0

input_df = pd.DataFrame([user_input])


if st.button("Predict Cluster"):

    scaled_data = scaler.transform(input_df)

    cluster = pairwise_distances_argmin(scaled_data, centroids)

    st.success(f"✅ Predicted Cluster: {cluster[0]}")

    cluster_descriptions = {
        0: "🌟 **Developed countries** → High GDP, high life expectancy, low birth rate.",
        1: "🌍 **Developing/low-income countries** → Low GDP, high infant mortality, low life expectancy.",
        2: "📈 **Emerging economies** → Medium GDP, moderate life expectancy, growing internet use."
    }

    if cluster[0] in cluster_descriptions:
        st.info(cluster_descriptions[cluster[0]])
