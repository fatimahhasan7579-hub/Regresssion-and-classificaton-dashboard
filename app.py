import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# =====================================================
# HOUSE PRICE PREDICTION
# =====================================================

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
CURRENT_YEAR = 2026

# ---------------- THEME ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

.stApp {
    background-color: #171F1D;
    color: #F0EBDD;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background-color: #111916;
    border-right: 1px solid #3A4941;
}

[data-testid="stSidebar"] * {
    color: #F0EBDD;
}

h1, h2, h3 {
    color: #F0EBDD !important;
    font-family: 'Playfair Display', serif !important;
}

p, label {
    color: #D1D5CC;
}

div[data-testid="stMetric"] {
    background-color: #202B27;
    border: 1px solid #3A4941;
    padding: 16px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #A9B2A8;
}

div[data-testid="stMetricValue"] {
    color: #F0EBDD;
}

.stButton button,
.stFormSubmitButton button {
    background-color: #D3BC8E;
    color: #18211D;
    border-radius: 8px;
    border: none;
    font-weight: 700;
}

hr {
    border-color: #3A4941;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD DATA AND MODEL
# =====================================================

@st.cache_data
def load_data():

    file_path = BASE_DIR / "cleaned_house_prices.csv"

    data = pd.read_csv(file_path)

    data.columns = (
        data.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    data["price"] = pd.to_numeric(
        data["price"], errors="coerce"
    )

    data = data.dropna(subset=["price"])
    data = data[data["price"] > 0].copy()

    return data


@st.cache_resource
def load_model_files():

    model = joblib.load(
        BASE_DIR / "house_prediction_model.pkl"
    )

    scaler = joblib.load(
        BASE_DIR / "feature_scaler.pkl"
    )

    saved_features = joblib.load(
        BASE_DIR / "house_features.pkl"
    )

    # Actual model and scaler feature names
    if hasattr(model, "feature_names_in_"):
        model_features = list(model.feature_names_in_)

    else:
        raise ValueError(
            "Model ke saved feature names available nahi hain."
        )

    if hasattr(scaler, "feature_names_in_"):
        scaler_features = list(scaler.feature_names_in_)

    else:
        raise ValueError(
            "Scaler ke saved feature names available nahi hain."
        )

    if model_features != scaler_features:
        raise ValueError(
            "Model aur scaler ke feature names ya order match nahi karte."
        )

    if len(model_features) != scaler.n_features_in_:
        raise ValueError(
            "Scaler ke feature count mein mismatch hai."
        )

    if len(model_features) != model.n_features_in_:
        raise ValueError(
            "Model ke feature count mein mismatch hai."
        )

    return model, scaler, model_features


try:
    df = load_data()
    model, scaler, feature_columns = load_model_files()

except Exception as error:
    st.error(f"Project files load nahi ho sakin: {error}")
    st.info(
        "Check karein ke CSV, model aur scaler files "
        "app.py ke same folder mein hain."
    )
    st.stop()


# ---------------- VALIDATION ----------------

required_columns = [
    "price",
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "city",
    "statezip"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(
        "Dataset mein columns missing hain: "
        + ", ".join(missing_columns)
    )
    st.stop()

if df.empty:
    st.error("Dataset mein valid records nahi hain.")
    st.stop()


# ---------------- FEATURE FUNCTION ----------------

def create_features(values):

    values = values.copy()

    values["property_age"] = CURRENT_YEAR - values["yr_built"]

    values["has_renovation"] = int(
        values["yr_renovated"] > 0
    )

    input_df = pd.DataFrame(
        [[values.get(col, 0) for col in feature_columns]],
        columns=feature_columns
    )

    return input_df


def money(value):
    return f"${value:,.2f}"


def page_header(subtitle, heading, description):

    st.caption(subtitle)
    st.title(heading)
    st.write(description)
    st.markdown("---")


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🏠 House Price")

    st.caption("MACHINE LEARNING | REGRESSION")

    st.markdown("---")

    page = st.radio(
        "DASHBOARD MENU",
        [
            "Overview",
            "House Price Prediction",
            "Market Insights",
            "Model Performance",
            "About Project"
        ]
    )

    st.markdown("---")

    st.caption("HOUSE PRICE PREDICTION PROJECT")


# =====================================================
# PAGE 1: OVERVIEW
# =====================================================

if page == "Overview":

    page_header(
        "REGRESSION PROJECT",
        "House Price Prediction",
        "Explore housing records and understand the factors "
        "related to residential property prices."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Houses",
        f"{len(df):,}"
    )

    col2.metric(
        "Average Price",
        money(df["price"].mean())
    )

    col3.metric(
        "Median Price",
        money(df["price"].median())
    )

    col4.metric(
        "Highest Price",
        money(df["price"].max())
    )

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.subheader("House Price Distribution")

        counts, edges = np.histogram(
            df["price"].dropna(),
            bins=15
        )

        distribution = pd.DataFrame({
            "Price Range": [
                f"${edges[i]:,.0f} - ${edges[i + 1]:,.0f}"
                for i in range(len(counts))
            ],
            "Number of Houses": counts
        })

        st.bar_chart(
            distribution,
            x="Price Range",
            y="Number of Houses",
            height=300
        )

    with right:

        st.subheader("Average Price by Bedrooms")

        bedroom_prices = (
            df.groupby("bedrooms")["price"]
            .mean()
            .sort_index()
        )

        st.bar_chart(
            bedroom_prices,
            height=300
        )

    st.markdown("---")

    st.subheader("House Dataset Preview")

    st.dataframe(
        df.head(10),
        width="stretch",
        hide_index=True
    )


# =====================================================
# PAGE 2: HOUSE PRICE PREDICTION
# =====================================================

elif page == "House Price Prediction":

    page_header(
        "PROPERTY ESTIMATION",
        "Predict House Price",
        "Enter the property details below to estimate its price "
        "using the trained Linear Regression model."
    )

    with st.form("prediction_form"):

        st.subheader("Property Information")

        c1, c2, c3 = st.columns(3)

        with c1:

            bedrooms = st.number_input(
                "Bedrooms",
                min_value=0,
                max_value=20,
                value=3
            )

            bathrooms = st.number_input(
                "Bathrooms",
                min_value=0.0,
                value=2.0,
                step=0.5
            )

            floors = st.number_input(
                "Floors",
                min_value=0.5,
                value=1.0,
                step=0.5
            )

            condition = st.selectbox(
                "Condition",
                [1, 2, 3, 4, 5],
                index=2
            )

        with c2:

            sqft_living = st.number_input(
                "Living Area (sqft)",
                min_value=100,
                value=1800
            )

            sqft_lot = st.number_input(
                "Lot Area (sqft)",
                min_value=100,
                value=5000
            )

            sqft_above = st.number_input(
                "Above Ground Area",
                min_value=0,
                value=1500
            )

            sqft_basement = st.number_input(
                "Basement Area",
                min_value=0,
                value=300
            )

        with c3:

            yr_built = st.number_input(
                "Year Built",
                min_value=1800,
                max_value=CURRENT_YEAR,
                value=2000
            )

            yr_renovated = st.number_input(
                "Year Renovated (0 if never)",
                min_value=0,
                max_value=CURRENT_YEAR,
                value=0
            )

            waterfront = st.selectbox(
                "Waterfront",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            view = st.selectbox(
                "View Rating",
                [0, 1, 2, 3, 4]
            )

        st.markdown("---")

        st.subheader("Property Location")

        city_options = sorted(
            df["city"].dropna().astype(str).unique()
        )

        zip_options = sorted(
            df["statezip"].dropna().astype(str).unique()
        )

        loc1, loc2 = st.columns(2)

        with loc1:
            city = st.selectbox("City", city_options)

        with loc2:
            statezip = st.selectbox("State ZIP", zip_options)

        st.caption(
            "Note: Location is displayed for reference. "
            "The saved model was trained without city and statezip."
        )

        submit = st.form_submit_button(
            "Predict House Price",
            width="stretch"
        )

    if submit:

        if sqft_above + sqft_basement > sqft_living:

            st.error(
                "Above-ground area aur basement area ka total "
                "living area se zyada nahi hona chahiye."
            )

        else:

            try:

                values = {
                    "bedrooms": bedrooms,
                    "bathrooms": bathrooms,
                    "sqft_living": sqft_living,
                    "sqft_lot": sqft_lot,
                    "floors": floors,
                    "waterfront": waterfront,
                    "view": view,
                    "condition": condition,
                    "sqft_above": sqft_above,
                    "sqft_basement": sqft_basement,
                    "yr_built": yr_built,
                    "yr_renovated": yr_renovated
                }

                input_data = create_features(values)

                scaled_input = scaler.transform(input_data)

                prediction = float(
                    model.predict(scaled_input)[0]
                )

                st.markdown("---")

                if prediction > 0:

                    st.success(
                        "Prediction Generated Successfully!"
                    )

                    st.metric(
                        "Predicted House Price",
                        money(prediction)
                    )

                    st.caption(
                        "This is a machine learning estimate, "
                        "not a guaranteed market price."
                    )

                else:

                    st.warning(
                        "Model ne non-positive estimate diya hai. "
                        "Different property details try karein."
                    )

            except Exception as error:

                st.error(
                    f"Prediction Error: {error}"
                )


# =====================================================
# PAGE 3: MARKET INSIGHTS
# =====================================================

elif page == "Market Insights":

    page_header(
        "HOUSING DATA EXPLORATION",
        "House Price Insights",
        "Explore relationships between house prices, property "
        "features and location."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Average Price by City")

        city_prices = (
            df.groupby("city")["price"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
        )

        st.bar_chart(city_prices)

    with col2:

        st.subheader("Average Price by Bedrooms")

        bedroom_prices = (
            df.groupby("bedrooms")["price"]
            .mean()
            .sort_index()
        )

        st.bar_chart(bedroom_prices)

    st.markdown("---")

    col3, col4 = st.columns(2)

    with col3:

        st.subheader("Living Area vs House Price")

        st.scatter_chart(
            df[["sqft_living", "price"]].dropna(),
            x="sqft_living",
            y="price"
        )

    with col4:

        st.subheader("Bathrooms vs House Price")

        bathroom_prices = (
            df.groupby("bathrooms")["price"]
            .mean()
            .sort_index()
        )

        st.bar_chart(bathroom_prices)

    st.markdown("---")

    st.subheader("House Price Statistical Summary")

    st.dataframe(
        df["price"].describe(),
        width="stretch"
    )


# =====================================================
# PAGE 4: MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    page_header(
        "REGRESSION MODEL EVALUATION",
        "Model Performance",
        "Review the regression algorithms evaluated "
        "during the project."
    )

    st.subheader("Algorithms Evaluated")

    st.markdown("""
    - Linear Regression
    - Decision Tree Regressor
    - Random Forest Regressor
    - K-Nearest Neighbors Regressor
    """)

    st.markdown("---")

    st.subheader("Selected Model")

    st.success("Linear Regression")

    st.write(
        "Linear Regression is the saved model used by this "
        "dashboard for house price predictions."
    )

    st.markdown("---")

    st.subheader("Model Evaluation Metrics")

    st.write(
        "**MAE:** Mean Absolute Error measures the average "
        "absolute difference between actual and predicted values."
    )

    st.write(
        "**RMSE:** Root Mean Squared Error measures prediction "
        "errors while giving more weight to larger errors."
    )

    st.write(
        "**R² Score:** Explains how much variation in house prices "
        "is explained by the model."
    )

    st.info(
        "Evaluation scores are not displayed because the uploaded "
        "model files do not include the original test predictions."
    )


# =====================================================
# PAGE 5: ABOUT PROJECT
# =====================================================

elif page == "About Project":

    page_header(
        "PROJECT INFORMATION",
        "About House Price Prediction",
        "A Machine Learning regression project developed "
        "to estimate residential property prices."
    )

    st.subheader("Project Objective")

    st.write(
        "The objective of this project is to predict house prices "
        "using property characteristics such as bedrooms, "
        "bathrooms, living area, lot area and property condition."
    )

    st.markdown("---")

    st.subheader("Machine Learning Algorithms")

    st.markdown("""
    - Linear Regression
    - Decision Tree Regressor
    - Random Forest Regressor
    - K-Nearest Neighbors Regressor
    """)

    st.markdown("---")

    st.subheader("Data Preprocessing")

    st.markdown("""
    - Data Cleaning
    - Feature Engineering
    - Train-Test Split
    - Standard Scaling
    """)

    st.markdown("---")

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Joblib
    - Streamlit
    """)

    st.markdown("---")

    st.caption(
        "HOUSE PRICE PREDICTION | MACHINE LEARNING REGRESSION PROJECT"
    )


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "HOUSE PRICE PREDICTION | REGRESSION PROJECT"
)