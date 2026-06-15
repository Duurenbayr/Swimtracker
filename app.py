import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Swimtracker ML Pro", page_icon="🏊‍♂️", layout="wide")


# --- PREMIUM AQUATIC BACKGROUND CONFIGURATION ---
def set_aquatic_background():
    bg_image_url = "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?q=80&w=1920&auto=format&fit=crop"

    st.markdown(
        f"""
        <style>
        /* 1. Force the background image onto the absolute base layer */
        .stApp {{
            background-image: url("{bg_image_url}") !important;
            background-size: cover !important;
            background-position: center !important;
            background-repeat: no-repeat !important;
            background-attachment: fixed !important;
        }}
        
        /* 2. Strip away the stubborn white background layers that Streamlit stacks on top */
        .stAppViewContainer, .stMain, .stAppHeader {{
            background-color: transparent !important;
        }}
        
        /* 3. Turn your actual data workspace into a beautifully sharp, floating translucent glass card */
        .stMainBlockContainer {{
            background-color: rgba(255, 255, 255, 0.90) !important; 
            padding: 3rem !important;
            border-radius: 20px !important;
            box-shadow: 0px 10px 30px rgba(0, 0, 0, 0.25) !important;
            margin-top: 3rem !important;
            margin-bottom: 3rem !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# Run the background logic
set_aquatic_background()


# --- LOAD MACHINE LEARNING MODELS ---
@st.cache_resource
def load_models():
    try:
        clf = joblib.load("classifier.pkl")
        reg = joblib.load("regressor.pkl")
        return clf, reg
    except Exception as e:
        st.error(
            f"Error loading models: {e}. Ensure 'classifier.pkl' and 'regressor.pkl' are in the same folder as this app."
        )
        return None, None


classifier, regressor = load_models()

# Mapping dictionary to match the training data preprocessing
STROKE_MAPPING = {
    "Breaststroke": 0,
    "Freestyle": 1,
    "Backstroke": 2,
    "Butterfly": 3,
}

# --- APP HEADER ---
st.title("🏊‍♂️ Swimtracker ML Pro")
st.subheader(
    "Predict your competitive swimming level and future performance using machine learning."
)
st.markdown("---")

# --- SIDEBAR NAVIGATION ---
st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["ML Performance Predictor", "Activity Dashboard & Logs", "Swim Tips"],
)

# --- MOCK DATA FOR LOGS (Initialized in Session State) ---
if "swim_data" not in st.session_state:
    st.session_state.swim_data = pd.DataFrame({
        "Date": [datetime.date(2026, 6, 1), datetime.date(2026, 6, 10)],
        "Stroke": ["Freestyle", "Breaststroke"],
        "Distance (m)": [1500, 1000],
        "Duration (mins)": [43, 32],
        "Predicted Level": ["Advanced", "Intermediate"],
    })

# --- PAGE 1: ML PERFORMANCE PREDICTOR ---
if page == "ML Performance Predictor":
    st.header("🧠 AI Performance & Level Predictor")
    st.write(
        "Input your swimming metrics below to predict your tier and forecast your future 50m time."
    )

    if classifier is None or regressor is None:
        st.warning(
            "⚠️ Application is running in preview mode because model files were not found."
        )

    with st.form(key="ml_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input(
                "Age (Years)", min_value=12, max_value=60, value=25, step=1
            )
            stroke_name = st.selectbox(
                "Primary Stroke", list(STROKE_MAPPING.keys())
            )
        with col2:
            years_swimming = st.number_input(
                "Years of Swimming Experience",
                min_value=1,
                max_value=40,
                value=5,
                step=1,
            )
            training_days = st.number_input(
                "Training Days Per Week",
                min_value=1,
                max_value=7,
                value=4,
                step=1,
            )
        with col3:
            time50 = st.number_input(
                "Current 50m Time (seconds)",
                min_value=25.0,
                max_value=65.0,
                value=35.0,
                step=0.1,
            )
            # ADDED: Gender field integrated safely into the layout row
            gender = st.selectbox("Gender", ["Female", "Male"])

        # Dynamically approximate baseline 25m and 100m splits based on training distribution rules
        st.markdown(
            "**Estimated related distances (Calculated automatically for the ML model input):**"
        )
        time25 = round(time50 * 0.5, 2)
        time100 = round(time50 * 2.2, 2)

        st.text(
            f"Estimated 25m time: {time25}s  |  Estimated 100m time: {time100}s"
        )

        submit_prediction = st.form_submit_button(
            label="Analyze Swimming Metrics"
        )

    if submit_prediction:
        # Safety Check: Stop calculations if user experience numbers don't make sense
        if years_swimming >= age:
            st.error(
                "⚠️ Experience Error: Your years of swimming experience cannot be greater than or equal to your age!"
            )
        elif classifier is not None and regressor is not None:
            # 1. Map the stroke text to numerical representation
            stroke_encoded = STROKE_MAPPING[stroke_name]

            # 2. FIXED FEATURE ARRAY: Correctly binding 'age' and 'years_swimming' inputs from your form
            features = np.array([[
                age,
                stroke_encoded,
                years_swimming,
                training_days,
                time25,
                time50,
                time100,
            ]])

            # 3. Make core model predictions
            predicted_level = classifier.predict(features)[0]
            predicted_future_time = regressor.predict(features)[0]

            # 4. FIXED GENDER EFFECT: Scale the predicted time programmatically without model file corruption
            if gender == "Male":
                predicted_future_time = (
                    predicted_future_time * 0.91
                )  # Shifts time ~9% faster

            # 5. Display Results
            st.markdown("---")
            res_col1, res_col2 = st.columns(2)

            with res_col1:
                st.markdown("### 🏆 Your Current Level Placement")
                if predicted_level == "Elite":
                    st.success(f"**{predicted_level}**")
                elif predicted_level == "Advanced":
                    st.info(f"**{predicted_level}**")
                elif predicted_level == "Intermediate":
                    st.warning(f"**{predicted_level}**")
                else:
                    st.error(f"**{predicted_level}**")

            with res_col2:
                st.markdown("### ⏱️ Forecasted Future 50m Time")
                st.metric(
                    label="Predicted Future Time",
                    value=f"{predicted_future_time:.2f} seconds",
                    delta=f"{(predicted_future_time - time50):.2f}s change",
                )
                st.caption(
                    "Based on your structural workload profile (Training Days & Experience)."
                )
        else:
            st.error(
                "Cannot compute prediction. Check that 'classifier.pkl' and 'regressor.pkl' are placed in this directory."
            )

# --- PAGE 2: DASHBOARD & LOGS ---
elif page == "Activity Dashboard & Logs":
    st.header("📋 Workout Logging History")

    with st.form(key="log_form", clear_on_submit=True):
        l_col1, l_col2, l_col3, l_col4 = st.columns(4)
        with l_col1:
            log_date = st.date_input("Date", datetime.date.today())
        with l_col2:
            log_stroke = st.selectbox("Stroke", list(STROKE_MAPPING.keys()))
        with l_col3:
            log_dist = st.number_input(
                "Distance (meters)", min_value=0, value=1000, step=50
            )
        with l_col4:
            log_time = st.number_input(
                "Duration (minutes)", min_value=0, value=30, step=1
            )

        submit_log = st.form_submit_button("Save Entry")

        if submit_log:
            # Check current level dynamically via model if operational
            current_tier = "Unknown"
            if classifier is not None:
                stroke_enc = STROKE_MAPPING[log_stroke]
                # Default baseline features assumed for casual logs
                temp_features = np.array([[15, stroke_enc, 4, 4, 17.5, 35.0, 77.0]])
                current_tier = classifier.predict(temp_features)[0]

            new_row = pd.DataFrame({
                "Date": [log_date],
                "Stroke": [log_stroke],
                "Distance (m)": [log_dist],
                "Duration (mins)": [log_time],
                "Predicted Level": [current_tier],
            })
            st.session_state.swim_data = pd.concat(
                [st.session_state.swim_data, new_row], ignore_index=True
            )
            st.success("Log updated successfully!")
            st.rerun()

    st.dataframe(
        st.session_state.swim_data.sort_values(by="Date", ascending=False),
        use_container_width=True,
    )

# --- PAGE 3: SWIM TIPS ---
elif page == "Swim Tips":
    st.header("💡 Technique & Optimization")
    st.markdown("""
    * **High Elbow Catch:** Maximize your pull surface by bending your elbow early in your pull cycle. (If you are a freestyle swimmer, this is crucial for efficiency.)
    * **Streamline Efficiency:** Streamlining off the wall is the fastest you will travel. Tighten your core and pin your arms securely behind your ears.
    * **Consistent Breath Management:** Avoid explosive exhalations when turning your head. Exhale smoothly underwater so your inhalation window is clear.
    * **Pacing Strategy:** For longer distances, start conservatively and build speed. For sprints, focus on explosive starts and maintaining maximum velocity.
    """)