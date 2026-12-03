import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from textwrap import dedent

# ==========================================================
# CUSTOMER IQ - CUSTOMER SEGMENTATION PLATFORM
# ==========================================================

st.set_page_config(
    page_title="Customer IQ | Intelligence Platform",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent


# ==========================================================
# 1. LOAD TRAINED MODEL
# ==========================================================

@st.cache_resource
def load_model():

    model = joblib.load(BASE_DIR / "customer_gmm_model.pkl")
    scaler = joblib.load(BASE_DIR / "customer_scaler.pkl")
    columns = joblib.load(BASE_DIR / "feature_columns.pkl")

    if len(columns) != scaler.n_features_in_:
        raise ValueError("Feature columns do not match scaler.")

    if len(columns) != model.means_.shape[1]:
        raise ValueError("Feature columns do not match GMM model.")

    return model, scaler, list(columns)


try:
    gmm, scaler, feature_columns = load_model()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.info(
        "Make sure all three model files are in "
        "the same folder as streamlit_app.py."
    )
    st.stop()


# ==========================================================
# 2. CUSTOMER SEGMENTS
# ==========================================================

SEGMENTS = {
    0: "Mature, Budget-Conscious",
    1: "Older, High-Value",
    2: "Younger, Low-Spending",
    3: "Middle-Aged, Moderate Spenders",
    4: "Young, Low-Spending",
    5: "Older, Premium-Spending"
}

DESCRIPTIONS = {
    0: "Mature customers who generally demonstrate low or average spending.",
    1: "Older customers with a stronger tendency toward high spending.",
    2: "Younger customers who generally demonstrate low spending.",
    3: "Middle-aged customers with mostly low or average spending.",
    4: "Younger customers with consistently low spending.",
    5: "Older customers with relatively higher premium spending."
}


# Existing cluster summaries from your previous dashboard
profiles = pd.DataFrame({
    "Cluster": [f"Cluster {i}" for i in range(6)],
    "Average Age": [43.01, 51.10, 37.23, 41.75, 34.95, 55.98],
    "Work Experience": [2.59, 2.17, 2.49, 2.43, 2.83, 2.02],
    "Family Size": [2.80, 3.42, 2.89, 2.98, 2.83, 2.71],
    "Low Spending (%)": [62, 21, 70, 60, 100, 13],
    "Average Spending (%)": [34, 13, 26, 32, 0, 55],
    "High Spending (%)": [5, 66, 5, 9, 0, 32]
})

cluster_counts = [949, 599, 688, 699, 2989, 2144]


# ==========================================================
# 3. FEATURE ENCODING
# ==========================================================

# Matches your saved 22 model features.
# Reference categories are represented by all-zero dummy values.

CATEGORY_MAP = {

    "Gender": {
        "Female": None,
        "Male": "Gender_Male"
    },

    "Ever_Married": {
        "No": None,
        "Yes": "Ever_Married_Yes"
    },

    "Graduated": {
        "No": None,
        "Yes": "Graduated_Yes"
    },

    "Profession": {
        "Artist": None,
        "Doctor": "Profession_Doctor",
        "Engineer": "Profession_Engineer",
        "Entertainment": "Profession_Entertainment",
        "Executive": "Profession_Executive",
        "Healthcare": "Profession_Healthcare",
        "Homemaker": "Profession_Homemaker",
        "Lawyer": "Profession_Lawyer",
        "Marketing": "Profession_Marketing"
    },

    "Spending_Score": {
        "Average": None,
        "High": "Spending_Score_High",
        "Low": "Spending_Score_Low"
    },

    "Var_1": {
        "Cat_1": None,
        "Cat_2": "Var_1_Cat_2",
        "Cat_3": "Var_1_Cat_3",
        "Cat_4": "Var_1_Cat_4",
        "Cat_5": "Var_1_Cat_5",
        "Cat_6": "Var_1_Cat_6",
        "Cat_7": "Var_1_Cat_7"
    }
}


# ==========================================================
# 4. PREMIUM DESIGN / CUSTOM CSS
# ==========================================================

st.markdown("""
<style>


@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --black: #050709;
    --dark: #090E13;
    --panel: #101820;
    --panel2: #131F29;
    --green: #00E676;
    --blue: #168BFF;
    --teal: #00D6C9;
    --white: #F1F5F9;
    --muted: #8999A8;
    --border: rgba(0, 214, 201, 0.18);
}

.stApp {
    background:
        radial-gradient(circle at 85% 5%,
        rgba(0, 230, 118, 0.08), transparent 25%),
        radial-gradient(circle at 10% 90%,
        rgba(22, 139, 255, 0.07), transparent 28%),
        #050709;
    color: var(--white);
    font-family: 'Inter', sans-serif;
}

[data-testid="stHeader"] {
    background: rgba(5, 7, 9, 0.95);
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #080D12;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * {
    color: #DCE5EB;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 10px 12px;
    border-radius: 9px;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #14232B;
}

/* HEADINGS */

h1, h2, h3, h4 {
    color: #F1F5F9 !important;
}

p, li {
    color: #A7B5C2;
    line-height: 1.7;
}

/* HERO */

.hero {
    background: linear-gradient(
        120deg,
        #0B1117,
        #10251F,
        #0C2630
    );
    border: 1px solid rgba(0, 214, 201, 0.3);
    border-radius: 20px;
    padding: 38px;
    margin-bottom: 25px;
    box-shadow: 0 15px 45px rgba(0,0,0,0.35);
}

.hero-kicker {
    color: #00E676;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2.5px;
    margin-bottom: 13px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: clamp(28px, 3.5vw, 44px);
    font-weight: 800;
    margin: 0 0 10px 0;
}

.hero p {
    color: #A9BAC7 !important;
    font-size: 14px;
}

/* KPI CARDS */

.kpi {
    background: linear-gradient(145deg, #111B23, #0B1117);
    border: 1px solid rgba(22, 139, 255, 0.2);
    border-radius: 15px;
    padding: 20px;
    min-height: 115px;
    transition: all 0.25s ease;
}

.kpi:hover {
    border-color: #00E676;
    box-shadow: 0 0 20px rgba(0,230,118,0.08);
    transform: translateY(-3px);
}

.kpi-label {
    color: #8FA3B3;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.4px;
}

.kpi-value {
    color: #00E676;
    font-size: 29px;
    font-weight: 800;
    margin-top: 10px;
}

.kpi-note {
    color: #168BFF;
    font-size: 11px;
    margin-top: 4px;
}

/* GENERAL PANELS */

.panel {
    background: #0D151C;
    border: 1px solid rgba(0,214,201,0.15);
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 14px;
}

/* SEGMENT CARDS */

.segment-card {
    background: linear-gradient(145deg, #111D24, #0A1117);
    border: 1px solid rgba(0,214,201,0.18);
    border-radius: 15px;
    padding: 21px;
    min-height: 160px;
    margin-bottom: 12px;
    transition: all 0.25s ease;
}

.segment-card:hover {
    border-color: #00E676;
    box-shadow: 0 0 20px rgba(0,230,118,0.09);
    transform: translateY(-3px);
}

.segment-tag {
    color: #168BFF;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.segment-name {
    color: #FFFFFF;
    font-size: 17px;
    font-weight: 700;
    margin: 12px 0 8px;
}

.segment-desc {
    color: #9AAAB7;
    font-size: 12px;
    line-height: 1.7;
}

/* PREDICTION RESULT */

.result {
    background: linear-gradient(110deg, #0D241A, #0B202A);
    border: 1px solid rgba(0,230,118,0.4);
    border-left: 5px solid #00E676;
    border-radius: 16px;
    padding: 26px;
    margin: 16px 0;
    box-shadow: 0 0 25px rgba(0,230,118,0.06);
}

.result-label {
    color: #00E676;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
}

.result-name {
    color: #FFFFFF;
    font-size: 28px;
    font-weight: 800;
    margin-top: 9px;
}

/* NOTICE */

.note {
    background: rgba(22,139,255,0.07);
    border: 1px solid rgba(22,139,255,0.3);
    border-radius: 12px;
    padding: 15px;
    color: #A9D4FF;
    font-size: 13px;
}

/* METRICS */

[data-testid="stMetric"] {
    background: #101820;
    border: 1px solid var(--border);
    padding: 16px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #A0B0BD !important;
}

[data-testid="stMetricValue"] {
    color: #00E676 !important;
}

/* BUTTONS */

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(100deg, #00B96B, #00D6C9);
    color: #030907;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 800;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #00E676;
    color: #000000;
    box-shadow: 0 0 18px rgba(0,230,118,0.25);
    transform: translateY(-2px);
}

/* INPUTS */

[data-testid="stTextInput"] label,
[data-testid="stSelectbox"] label,
[data-testid="stNumberInput"] label {
    color: #C5D1DC !important;
}

[data-baseweb="select"] > div,
[data-testid="stNumberInput"] input {
    background: #101820;
    border-color: #263D49;
    color: #FFFFFF;
}

/* DATA TABLES */

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
}

hr {
    border-color: rgba(0,214,201,0.2);
}

footer {
    visibility: hidden;
}


</style>
""", unsafe_allow_html=True)


# ==========================================================
# 5. REUSABLE FUNCTIONS
# ==========================================================

def render_html(content):
    st.html(dedent(content).strip())


def show_hero(kicker, title, subtitle):

    render_html(f"""
    <div class="hero">

        <div class="hero-kicker">
            {kicker}
        </div>

        <h1>{title}</h1>

        <p>{subtitle}</p>

    </div>
    """)


def show_kpi(label, value, note=""):

    render_html(f"""
    <div class="kpi">

        <div class="kpi-label">
            {label}
        </div>

        <div class="kpi-value">
            {value}
        </div>

        <div class="kpi-note">
            {note}
        </div>

    </div>
    """)


def show_segment_card(cluster):

    render_html(f"""
    <div class="segment-card">

        <div class="segment-tag">
            CUSTOMER GROUP · 0{cluster + 1}
        </div>

        <div class="segment-name">
            {SEGMENTS[cluster]}
        </div>

        <div class="segment-desc">
            {DESCRIPTIONS[cluster]}
        </div>

    </div>
    """)


# ==========================================================
# 6. CUSTOMER PREDICTION FUNCTION
# ==========================================================

def predict_customer(customer):

    encoded = pd.DataFrame(
        0.0,
        index=[0],
        columns=feature_columns
    )

    # Numerical features

    numerical_values = {
        "Age": float(customer["Age"]),
        "Work_Experience": float(customer["Work_Experience"]),
        "Family_Size": float(customer["Family_Size"])
    }

    for column, value in numerical_values.items():

        if column not in encoded.columns:
            raise ValueError(f"Missing feature: {column}")

        encoded.at[0, column] = value

    # Categorical encoding

    for feature, mapping in CATEGORY_MAP.items():

        value = customer[feature]

        if value not in mapping:
            raise ValueError(f"Unsupported value: {value}")

        dummy_column = mapping[value]

        if dummy_column is not None:

            if dummy_column not in encoded.columns:
                raise ValueError(
                    f"Missing model feature: {dummy_column}"
                )

            encoded.at[0, dummy_column] = 1.0

    # Scaling

    scaled = scaler.transform(encoded)

    # GMM probability prediction

    probabilities = gmm.predict_proba(scaled)[0]

    cluster = int(np.argmax(probabilities))

    return cluster, probabilities


# ==========================================================
# 7. SIDEBAR NAVIGATION
# ==========================================================

with st.sidebar:

    render_html("""
    <div style="padding:15px 4px 24px">

        <div style="
            font-size:25px;
            font-weight:800;
            color:#F1F7F3;
        ">
            ◈ CUSTOMER <span style="color:#62D6BA">IQ</span>
        </div>

        <div style="
            font-size:9px;
            letter-spacing:2px;
            color:#91B7B1;
            margin-top:7px;
        ">
            CUSTOMER INTELLIGENCE PLATFORM
        </div>

    </div>

    <div style="
        height:1px;
        background:rgba(128,183,177,.2);
        margin-bottom:20px;
    "></div>

    <div style="
        font-size:10px;
        letter-spacing:1.8px;
        color:#8BBEB2;
        font-weight:700;
        margin-bottom:8px;
    ">
        WORKSPACE
    </div>
    """)

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Customer Prediction",
            "Segment Explorer",
            "Model Insights",
            "Model Performance",
            "Dataset Explorer",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    render_html(f"""
    <div class="panel" style="padding:15px;margin-top:10px">

        <div style="
            font-size:9px;
            letter-spacing:1.5px;
            color:#91BDB3;
        ">
            MODEL STATUS
        </div>

        <div style="
            font-size:14px;
            font-weight:700;
            color:#75E0BE;
            margin-top:9px;
        ">
            ● GMM MODEL ACTIVE
        </div>

        <div style="
            font-size:11px;
            color:#AFC4C2;
            margin-top:5px;
        ">
            {gmm.n_components} Gaussian components · {len(feature_columns)} features
        </div>

    </div>

    <div style="
        font-size:9px;
        letter-spacing:1.4px;
        color:#769B98;
        margin:22px 4px;
    ">
        UNSUPERVISED MACHINE LEARNING
    </div>
    """)


# ==========================================================
# 8. DASHBOARD
# ==========================================================

if page == "Dashboard":

    show_hero(
        "CUSTOMER INTELLIGENCE · OVERVIEW",
        "Know Your Customers Better.",
        "A data-driven workspace to discover customer behaviour, explore segments and generate intelligent predictions."
    )

    # KPI CARDS

    cols = st.columns(4)

    kpis = [
        ("TOTAL CUSTOMERS", "8,068", "Dataset records"),
        ("CUSTOMER SEGMENTS", "06", "GMM components"),
        ("MODEL FEATURES", str(len(feature_columns)), "Encoded inputs"),
        ("ALGORITHM", "GMM", "Unsupervised learning")
    ]

    for col, (label, value, note) in zip(cols, kpis):

        with col:
            show_kpi(label, value, note)

    st.write("")

    left, right = st.columns([1.45, 1], gap="large")

    with left:

        st.markdown("### Customer Segment Distribution")

        distribution = pd.DataFrame({
            "Segment": [
                f"Cluster {i}" for i in range(6)
            ],
            "Customers": cluster_counts
        })

        st.bar_chart(
            distribution.set_index("Segment"),
            color="#20B99A"
        )

        st.caption(
            "Cluster counts carried over from your previous dashboard."
        )

    with right:

        st.markdown("### Intelligence Engine")

        render_html("""
        <div class="panel">

            <div style="
                font-size:11px;
                color:#62D6BA;
                letter-spacing:1.5px;
                font-weight:700;
            ">
                GAUSSIAN MIXTURE MODEL
            </div>

            <div style="
                font-size:23px;
                color:#F0F6F2;
                font-weight:700;
                margin:12px 0 8px;
            ">
                Probability-Based Clustering
            </div>

            <div style="
                font-size:13px;
                color:#AFC4C2;
                line-height:1.8;
            ">
                GMM estimates how likely a customer is
                to belong to each segment.
            </div>

        </div>
        """)

        st.metric(
            "Model Convergence",
            "Successful" if gmm.converged_ else "Not converged"
        )

        st.metric(
            "Covariance Type",
            gmm.covariance_type
        )

    st.divider()

    st.markdown("### Explore Customer Segments")

    c1, c2, c3 = st.columns(3)

    for col, cluster in zip(
        [c1, c2, c3],
        [0, 1, 2]
    ):

        with col:
            show_segment_card(cluster)

    c4, c5, c6 = st.columns(3)

    for col, cluster in zip(
        [c4, c5, c6],
        [3, 4, 5]
    ):

        with col:
            show_segment_card(cluster)

    st.markdown(
        '<div class="note">Start with <b>Customer Prediction</b> '
        'to enter a new customer profile and discover their '
        'most likely segment.</div>',
        unsafe_allow_html=True
    )


# ==========================================================
# 9. CUSTOMER PREDICTION
# ==========================================================

elif page == "Customer Prediction":

    show_hero(
        "PREDICTIVE CUSTOMER INTELLIGENCE",
        "Discover a Customer's Segment.",
        "Enter a customer profile and let the trained GMM estimate the most likely segment."
    )

    st.markdown("### Customer Profile")

    st.caption(
        "Complete all fields to generate a customer prediction."
    )

    with st.form("customer_prediction_form"):

        left, right = st.columns(2, gap="large")

        with left:

            gender = st.selectbox(
                "Gender",
                ["Female", "Male"]
            )

            married = st.selectbox(
                "Ever Married",
                ["No", "Yes"]
            )

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30
            )

            graduated = st.selectbox(
                "Graduated",
                ["No", "Yes"]
            )

            profession = st.selectbox(
                "Profession",
                [
                    "Artist",
                    "Doctor",
                    "Engineer",
                    "Entertainment",
                    "Executive",
                    "Healthcare",
                    "Homemaker",
                    "Lawyer",
                    "Marketing"
                ]
            )

        with right:

            experience = st.number_input(
                "Work Experience (Years)",
                min_value=0.0,
                max_value=50.0,
                value=2.0,
                step=1.0
            )

            spending = st.selectbox(
                "Spending Score",
                ["Average", "High", "Low"]
            )

            family = st.number_input(
                "Family Size",
                min_value=1,
                max_value=15,
                value=3
            )

            var1 = st.selectbox(
                "Customer Category",
                [
                    "Cat_1",
                    "Cat_2",
                    "Cat_3",
                    "Cat_4",
                    "Cat_5",
                    "Cat_6",
                    "Cat_7"
                ]
            )

        submitted = st.form_submit_button(
            "✦ Generate Customer Intelligence",
            use_container_width=True
        )

    if submitted:

        customer = {
            "Gender": gender,
            "Ever_Married": married,
            "Age": age,
            "Graduated": graduated,
            "Profession": profession,
            "Work_Experience": experience,
            "Spending_Score": spending,
            "Family_Size": family,
            "Var_1": var1
        }

        try:

            cluster, probabilities = predict_customer(customer)

            confidence = probabilities[cluster] * 100

            st.divider()

            render_html(f"""
            <div class="result">

                <div class="result-label">
                    MOST LIKELY CUSTOMER SEGMENT
                </div>

                <div class="result-name">
                    {SEGMENTS[cluster]}
                </div>

                <div style="
                    color:#C2E5D9;
                    font-size:13px;
                    margin-top:8px;
                ">
                    Cluster {cluster} · {DESCRIPTIONS[cluster]}
                </div>

            </div>
            """)

            a, b, c = st.columns(3)

            a.metric(
                "Assigned Cluster",
                f"Cluster {cluster}"
            )

            b.metric(
                "Membership Probability",
                f"{confidence:.2f}%"
            )

            c.metric(
                "Model Components",
                gmm.n_components
            )

            st.markdown("### Customer Profile Summary")

            st.dataframe(
                pd.DataFrame([customer]),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Probability Across All Segments")

            probability_df = pd.DataFrame({
                "Segment": [
                    f"Cluster {i}"
                    for i in range(len(probabilities))
                ],
                "Membership Probability (%)": probabilities * 100
            }).sort_values(
                "Membership Probability (%)",
                ascending=False
            )

            st.bar_chart(
                probability_df.set_index("Segment"),
                color="#62D6BA"
            )

            st.dataframe(
                probability_df.style.format({
                    "Membership Probability (%)": "{:.2f}%"
                }),
                use_container_width=True,
                hide_index=True
            )

            st.success(DESCRIPTIONS[cluster])

            st.caption(
                "GMM membership probability is not model accuracy "
                "or a guarantee of customer behaviour."
            )

        except Exception as e:

            st.error(f"Prediction error: {e}")


# ==========================================================
# 10. SEGMENT EXPLORER
# ==========================================================

elif page == "Segment Explorer":

    show_hero(
        "CUSTOMER GROUP INTELLIGENCE",
        "Explore the Six Segments.",
        "Compare customer profiles and understand spending behaviour across groups."
    )

    st.markdown("### Customer Segment Profiles")

    st.dataframe(
        profiles,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("### Spending Behaviour Comparison")

    spending_df = profiles.set_index("Cluster")[
        [
            "Low Spending (%)",
            "Average Spending (%)",
            "High Spending (%)"
        ]
    ]

    st.bar_chart(
        spending_df,
        color=["#D6B56D", "#62B8B1", "#20B99A"]
    )

    st.divider()

    st.markdown("### Explore Individual Segment")

    selected = st.selectbox(
        "Select a customer group",
        range(6),
        format_func=lambda x: (
            f"Cluster {x} — {SEGMENTS[x]}"
        )
    )

    show_segment_card(selected)

    row = profiles.iloc[selected]

    a, b, c = st.columns(3)

    a.metric(
        "Average Age",
        f"{row['Average Age']:.1f} years"
    )

    b.metric(
        "Work Experience",
        f"{row['Work Experience']:.1f} years"
    )

    c.metric(
        "Family Size",
        f"{row['Family Size']:.1f}"
    )

    st.markdown("### Spending Mix")

    mix = pd.DataFrame({
        "Spending Category": ["Low", "Average", "High"],
        "Customers (%)": [
            row["Low Spending (%)"],
            row["Average Spending (%)"],
            row["High Spending (%)"]
        ]
    })

    st.bar_chart(
        mix.set_index("Spending Category"),
        color="#20B99A"
    )


# ==========================================================
# 11. MODEL INSIGHTS
# ==========================================================

elif page == "Model Insights":

    show_hero(
        "UNDER THE HOOD",
        "The Model Behind the Segments.",
        "Technical details of your saved Gaussian Mixture Model and preprocessing structure."
    )

    a, b, c = st.columns(3)

    a.metric("Algorithm", "GMM")
    b.metric("Components", gmm.n_components)
    c.metric("Input Features", len(feature_columns))

    st.markdown("### What is Gaussian Mixture Model?")

    with st.container(border=True):

        st.write(
            "Gaussian Mixture Model is an unsupervised machine "
            "learning algorithm that represents data as a mixture "
            "of Gaussian probability distributions."
        )

        st.write(
            "Each Gaussian component represents a potential "
            "customer cluster."
        )

        st.write(
            "For a new customer, GMM calculates membership "
            "probabilities for all components and assigns the "
            "customer to the most likely cluster."
        )

    st.markdown("### Saved Model Configuration")

    configuration = pd.DataFrame({
        "Property": [
            "Algorithm",
            "Learning Type",
            "Number of Components",
            "Covariance Type",
            "Convergence",
            "Encoded Features",
            "Scaling Method"
        ],

        "Value": [
            "Gaussian Mixture Model",
            "Unsupervised Learning",
            gmm.n_components,
            gmm.covariance_type,
            "Successful" if gmm.converged_ else "Not converged",
            len(feature_columns),
            type(scaler).__name__
        ]
    })

    st.dataframe(
        configuration,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Features Used by the Model")

    st.code(
        ", ".join(feature_columns),
        language="text"
    )

    st.markdown("### Prediction Pipeline")

    steps = [
        ("01", "Customer Input", "Collect demographic and behavioural details."),
        ("02", "One-Hot Encoding", "Create the same 22-feature structure used during training."),
        ("03", "Feature Scaling", "Apply the saved StandardScaler."),
        ("04", "GMM Prediction", "Calculate probabilities for six components."),
        ("05", "Segment Assignment", "Choose the component with the highest probability.")
    ]

    for number, title, description in steps:

        render_html(f"""
        <div class="panel" style="
            padding:14px 18px;
            display:flex;
            gap:17px;
            align-items:center;
        ">

            <div style="
                font-size:17px;
                font-weight:800;
                color:#D6B56D;
            ">
                {number}
            </div>

            <div>

                <div style="
                    font-weight:700;
                    color:#EAF1ED;
                ">
                    {title}
                </div>

                <div style="
                    font-size:12px;
                    color:#AFC4C2;
                ">
                    {description}
                </div>

            </div>

        </div>
        """)


# ==========================================================
# 12. MODEL PERFORMANCE
# ==========================================================

elif page == "Model Performance":

    show_hero(
        "EVALUATION & VALIDATION",
        "Measure the Clustering Results.",
        "Review the recorded silhouette scores and the rationale for selecting six customer segments."
    )

    a, b, c = st.columns(3)

    a.metric("Selected Components", "6")

    b.metric("Silhouette Score", "0.1731")

    c.metric(
        "GMM Convergence",
        "Successful" if gmm.converged_ else "Not converged"
    )

    st.divider()

    silhouette_df = pd.DataFrame({

        "Number of Clusters": [
            "2",
            "3",
            "4",
            "5",
            "6"
        ],

        "Silhouette Score": [
            0.2327,
            0.1109,
            0.1421,
            0.1584,
            0.1731
        ]
    })

    st.markdown("### Silhouette Score Comparison")

    st.bar_chart(
        silhouette_df.set_index("Number of Clusters"),
        color="#20B99A"
    )

    st.dataframe(
        silhouette_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        '<div class="note">'
        'Two clusters achieved the highest recorded silhouette score. '
        'Six clusters were selected as a more detailed practical '
        'segmentation. The relatively low six-cluster score indicates '
        'that some customer groups overlap.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Understanding the Evaluation")

    with st.container(border=True):

        st.markdown("**Silhouette Score**")

        st.write(
            "Measures how similar a customer is to their "
            "assigned cluster compared with other clusters."
        )

        st.markdown("**GMM Convergence**")

        st.write(
            "Indicates whether the model fitting process "
            "reached its convergence condition."
        )

        st.markdown("**Cluster Balance**")

        st.write(
            "Helps understand how customer records are "
            "distributed across different groups."
        )

    st.caption(
        "These are the evaluation values recorded in your previous "
        "dashboard. They are not recalculated during this session."
    )


# ==========================================================
# 13. DATASET EXPLORER
# ==========================================================

elif page == "Dataset Explorer":

    show_hero(
        "DATA UNDERSTANDING",
        "Explore the Customer Dataset.",
        "Review dataset features, preprocessing and a preview of your original data."
    )

    a, b, c = st.columns(3)

    a.metric("Dataset Records", "8,068")
    b.metric("Original Columns", "11")
    c.metric("Encoded Features", len(feature_columns))

    feature_info = pd.DataFrame({

        "Feature": [
            "ID",
            "Gender",
            "Ever_Married",
            "Age",
            "Graduated",
            "Profession",
            "Work_Experience",
            "Spending_Score",
            "Family_Size",
            "Var_1",
            "Segmentation"
        ],

        "Description": [
            "Customer identification number",
            "Customer gender",
            "Marital status",
            "Customer age",
            "Graduation status",
            "Customer profession",
            "Years of work experience",
            "Customer spending category",
            "Number of family members",
            "Customer category",
            "Original customer segment label"
        ]
    })

    st.markdown("### Dataset Feature Dictionary")

    st.dataframe(
        feature_info,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("### Preprocessing Workflow")

    preprocessing = [
        "Removed ID because it does not describe customer behaviour.",
        "Excluded the original Segmentation label from unsupervised model inputs.",
        "Handled missing numerical and categorical values during preprocessing.",
        "Applied one-hot encoding to categorical features.",
        "Applied StandardScaler to model inputs."
    ]

    for i, step in enumerate(preprocessing, 1):

        st.markdown(f"**{i:02d}.** {step}")

    st.divider()

    st.markdown("### Original Dataset Preview")

    csv_candidates = [
        BASE_DIR / "Train.csv",
        BASE_DIR / "data" / "Train.csv"
    ]

    available_csv = next(
        (path for path in csv_candidates if path.exists()),
        None
    )

    if available_csv:

        try:

            dataset = pd.read_csv(available_csv)

            st.caption(
                f"{len(dataset):,} records · "
                f"{len(dataset.columns)} columns"
            )

            st.dataframe(
                dataset.head(30),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Missing Values")

            missing = (
                dataset.isnull()
                .sum()
                .sort_values(ascending=False)
            )

            missing = missing[missing > 0]

            if len(missing) > 0:

                missing_df = missing.rename(
                    "Missing Values"
                ).to_frame()

                st.dataframe(
                    missing_df,
                    use_container_width=True
                )

                st.bar_chart(missing_df)

            else:

                st.success("No missing values found.")

        except Exception as e:

            st.warning(f"Dataset reading error: {e}")

    else:

        st.info(
            "Place Train.csv in the same folder as "
            "streamlit_app.py to enable the live dataset preview."
        )


# ==========================================================
# 14. ABOUT PROJECT
# ==========================================================

elif page == "About Project":

    show_hero(
        "PROJECT OVERVIEW",
        "Customer IQ · Segmentation System.",
        "An unsupervised machine learning project for discovering patterns in customer demographics and spending behaviour."
    )

    st.markdown("### Project Overview")

    with st.container(border=True):

        st.markdown("#### Customer Segmentation System")

        st.write(
            "Customer IQ is an unsupervised machine learning "
            "project designed to analyze customer demographics "
            "and spending behaviour."
        )

        st.write(
            "The project uses clustering algorithms to "
            "identify customer patterns and groups."
        )

        st.write(
            "Gaussian Mixture Model was selected to create "
            "six customer segments."
        )

        st.write(
            "Users can explore customer groups, analyze "
            "their characteristics and predict the segment "
            "of a new customer."
        )

    st.divider()

    st.markdown("### Machine Learning Workflow")

    workflow = [
        "Dataset Collection",
        "Exploratory Data Analysis",
        "Missing Value Treatment",
        "Categorical Encoding",
        "Feature Scaling",
        "Clustering Model Training",
        "Model Evaluation",
        "Customer Segment Interpretation",
        "Model Saving",
        "Streamlit Application Development"
    ]

    with st.container(border=True):

        for i, step in enumerate(workflow, 1):

            st.markdown(f"**{i:02d}.** {step}")

    st.divider()

    st.markdown("### Technologies Used")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:

        with st.container(border=True):

            st.markdown("#### Programming")

            st.write("Python")
            st.write("Pandas")
            st.write("NumPy")

    with tech2:

        with st.container(border=True):

            st.markdown("#### Machine Learning")

            st.write("Scikit-learn")
            st.write("Gaussian Mixture Model")
            st.write("StandardScaler")

    with tech3:

        with st.container(border=True):

            st.markdown("#### Application")

            st.write("Streamlit")
            st.write("Joblib")
            st.write("VS Code")

    st.divider()

    render_html("""
    <div style="
        text-align:center;
        padding:20px;
        color:#789D99;
        font-size:10px;
        letter-spacing:2px;
    ">
        CUSTOMER IQ · CUSTOMER INTELLIGENCE PLATFORM
    </div>
    """)