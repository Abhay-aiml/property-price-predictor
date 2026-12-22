
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/random_forest_model.pkl")

# Page configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# Title
st.title("🏠 House Price Prediction System")
st.write("Enter the property details to estimate its sale price.")

st.divider()

# Input section
st.subheader("Property Details")

col1, col2 = st.columns(2)

with col1:
    overall_qual = st.slider(
        "Overall Quality (1-10)",
        1, 10, 5
    )

    living_area = st.number_input(
        "Above Ground Living Area (sq ft)",
        min_value=100,
        max_value=10000,
        value=1500
    )

    bedrooms = st.number_input(
        "Number of Bedrooms",
        min_value=0,
        max_value=10,
        value=3
    )

    full_bath = st.number_input(
        "Full Bathrooms",
        min_value=0,
        max_value=5,
        value=2
    )

with col2:
    garage_cars = st.number_input(
        "Garage Capacity (cars)",
        min_value=0,
        max_value=5,
        value=2
    )

    year_built = st.number_input(
        "Year Built",
        min_value=1800,
        max_value=2026,
        value=2000
    )

    total_basement = st.number_input(
        "Basement Area (sq ft)",
        min_value=0,
        max_value=5000,
        value=800
    )

    first_floor = st.number_input(
        "First Floor Area (sq ft)",
        min_value=100,
        max_value=5000,
        value=1000
    )


# Prediction button
if st.button("Predict House Price", type="primary"):

    # Create input dataframe using original feature names
    input_data = pd.DataFrame([{
        "OverallQual": overall_qual,
        "GrLivArea": living_area,
        "BedroomAbvGr": bedrooms,
        "FullBath": full_bath,
        "GarageCars": garage_cars,
        "YearBuilt": year_built,
        "TotalBsmtSF": total_basement,
        "1stFlrSF": first_floor
    }])

    # The trained model expects all 79 original columns.
    # Start with a complete row of missing values.
    # The pipeline will impute missing values.
    all_features = model.named_steps["preprocessor"].feature_names_in_

    complete_input = pd.DataFrame(
        [[None] * len(all_features)],
        columns=all_features
    )

    # Fill the fields entered by the user
    for column in input_data.columns:
        complete_input[column] = input_data[column].iloc[0]

    # Predict
    prediction = model.predict(complete_input)[0]

    st.success("Prediction completed!")

    st.metric(
        "Estimated House Price",
        f"${prediction:,.2f}"
    )

    st.caption(
        "This estimate is based on the Ames Housing dataset "
        "and is not a current market valuation."
    )
