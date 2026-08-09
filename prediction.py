# importing necessary libraries
import streamlit as st
import pandas as pd
import joblib

# Load Model and Scaler
model = joblib.load("./model/weather_model.pkl")
scaler = joblib.load("./model/scaler.pkl")


# Page Configuration
st.set_page_config(
    page_title="Weather Type Predictor",
    page_icon="🌦️",
    layout="wide"
)


# Header
st.title("🌦️ Weather Type Predictor")
st.subheader("Weather Classification")

st.write(
    "Enter the weather conditions below and the Random Forest "
    "model will predict the expected weather type."
)

st.divider()


# Information Cards
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("📊 Dataset Rows", "13,200")

with col2:
    st.metric("🎯 Target", "Weather Type")

with col3:
    st.metric("🤖 Model", "Random Forest")


st.divider()


# Input Section
st.header("🌤️ Enter Weather Conditions")

st.write("Provide the following weather information:")

col1, col2 = st.columns(2)

with col1:

    temperature = st.number_input(
        "🌡️ Temperature",
        min_value=-25.0,
        max_value=109.0,
        value=21.0,
        step=0.5
    )

    humidity = st.number_input(
        "💧 Humidity",
        min_value=20.0,
        max_value=109.0,
        value=70.0,
        step=1.0
    )

    wind_speed = st.number_input(
        "💨 Wind Speed",
        min_value=0.0,
        max_value=48.5,
        value=9.0,
        step=0.5
    )

    precipitation = st.number_input(
        "🌧️ Precipitation (%)",
        min_value=0.0,
        max_value=109.0,
        value=58.0,
        step=1.0
    )

    cloud_cover = st.selectbox(
        "☁️ Cloud Cover",
        [
            "clear",
            "cloudy",
            "overcast",
            "partly cloudy"
        ]
    )


with col2:

    pressure = st.number_input(
        "🌬️ Atmospheric Pressure",
        min_value=800.12,
        max_value=1199.21,
        value=1007.65,
        step=0.01
    )

    uv_index = st.number_input(
        "☀️ UV Index",
        min_value=0.0,
        max_value=14.0,
        value=3.0,
        step=1.0
    )

    season = st.selectbox(
        "🍂 Season",
        [
            "Autumn",
            "Spring",
            "Summer",
            "Winter"
        ]
    )

    visibility = st.number_input(
        "👁️ Visibility (km)",
        min_value=0.0,
        max_value=20.0,
        value=5.0,
        step=0.5
    )

    location = st.selectbox(
        "📍 Location",
        [
            "coastal",
            "inland",
            "mountain"
        ]
    )


st.divider()


# Prediction Button
if st.button("🔮 Predict Weather", use_container_width=True):

    # Create input dataframe
    input_data = pd.DataFrame({
        "Temperature": [temperature],
        "Humidity": [humidity],
        "Wind Speed": [wind_speed],
        "Precipitation (%)": [precipitation],
        "Cloud Cover": [cloud_cover],
        "Atmospheric Pressure": [pressure],
        "UV Index": [uv_index],
        "Season": [season],
        "Visibility (km)": [visibility],
        "Location": [location]
    })


    # One Hot Encoding
    input_data = pd.get_dummies(
        input_data,
        drop_first=True
    )


    # Create the same columns used during training
    training_columns = [
        "Temperature",
        "Humidity",
        "Wind Speed",
        "Precipitation (%)",
        "Atmospheric Pressure",
        "UV Index",
        "Visibility (km)",

        "Cloud Cover_cloudy",
        "Cloud Cover_overcast",
        "Cloud Cover_partly cloudy",

        "Season_Spring",
        "Season_Summer",
        "Season_Winter",

        "Location_inland",
        "Location_mountain"
    ]


    # Add missing columns
    for column in training_columns:

        if column not in input_data.columns:
            input_data[column] = 0


    # Keep columns in exact training order
    input_data = input_data[training_columns]


    # Scaling
    input_scaled = scaler.transform(input_data)


    # Prediction
    prediction = model.predict(input_scaled)[0]


    # Result
    st.success("Prediction Completed Successfully!")

    st.header("🌈 Weather Prediction")

    if prediction == "Sunny":
        st.balloons()
        st.success("☀️ Predicted Weather: SUNNY")

    elif prediction == "Rainy":
        st.warning("🌧️ Predicted Weather: RAINY")

    elif prediction == "Cloudy":
        st.info("☁️ Predicted Weather: CLOUDY")

    elif prediction == "Snowy":
        st.info("❄️ Predicted Weather: SNOWY")

    else:
        st.success(f"🌦️ Predicted Weather: {prediction}")


# Footer Information
st.divider()

with st.expander("ℹ️ About This Project"):

    st.write(
        """
        This application uses a Random Forest Classification model
        to predict the weather type.

        The model was trained using weather information including:

        • Temperature
        • Humidity
        • Wind Speed
        • Precipitation
        • Cloud Cover
        • Atmospheric Pressure
        • UV Index
        • Season
        • Visibility
        • Location

        The possible weather types are:

        ☀️ Sunny
        ☁️ Cloudy
        🌧️ Rainy
        ❄️ Snowy
        """
    )
 

