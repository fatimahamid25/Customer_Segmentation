
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from textwrap import dedent

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Customer IQ | Customer Analytics",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent


# =====================================================
# 2. LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    model = joblib.load(BASE_DIR / "customer_gmm_model.pkl")
    scaler = joblib.load(BASE_DIR / "customer_scaler.pkl")
    columns = joblib.load(BASE_DIR / "feature_columns.pkl")

    if len(columns) != scaler.n_features_in_:
        raise ValueError("Feature columns do not match scaler.")

    if len(columns) != model.means_.shape[1]:
        raise ValueError("Feature columns do not match GMM model.")

    return model, scaler, columns


try:
    gmm, scaler, feature_columns = load_model()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# =====================================================
# 3. CUSTOMER SEGMENT INFORMATION
# =====================================================

segments = {
    0: "Mature, Budget-Conscious",
    1: "Older, High-Value",
    2: "Younger, Low-Spending",
    3: "Middle-Aged, Moderate Spenders",
    4: "Young, Low-Spending",
    5: "Older, Premium-Spending"
}

descriptions = {
    0: "Mature customers who generally demonstrate low or average spending.",
    1: "Older customers with a strong preference for high spending.",
    2: "Younger customers who generally demonstrate low spending.",
    3: "Middle-aged customers with mostly low or average spending.",
    4: "Younger customers with consistently low spending.",
    5: "Older customers with a relatively higher proportion of premium spending."
}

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


# =====================================================
# 4. MODEL ENCODING
# =====================================================

CATEGORICAL_FEATURES = {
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


# =====================================================
# 5. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* MAIN APP */

.stApp {
    background: #E0F2EC;
    color: #183E40;
    font-family: "Segoe UI", sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1550px;
    padding: 2rem 2rem 3rem 2rem;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #103A3C;
    border-right: 1px solid #28585A;
}

[data-testid="stSidebar"] * {
    color: #E9F6F1;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 10px 12px;
    border-radius: 10px;
    margin-bottom: 5px;
    transition: background 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #194D4D;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    color: #E9F6F1 !important;
    font-weight: 600;
}

/* HEADINGS */

h1, h2, h3, h4 {
    color: #183E40 !important;
    font-weight: 750 !important;
}

p {
    color: #64817C;
    line-height: 1.7;
}

/* HERO */

.hero {
    background: linear-gradient(
        120deg,
        #103A3C,
        #176B66,
        #269786
    );
    padding: 34px;
    border-radius: 19px;
    margin-bottom: 26px;
    box-shadow: 0 8px 24px rgba(16,58,60,0.12);
}

.hero .eyebrow {
    color: #A5E5CE;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 14px;
}

.hero h1 {
    color: white !important;
    font-size: 34px;
    margin: 0 0 10px 0;
}

.hero p {
    color: #D2EDE4 !important;
    font-size: 15px;
}

/* METRICS */

[data-testid="stMetric"] {
    background: #F0F9F5;
    border: 1px solid #C8E5D9;
    border-radius: 15px;
    padding: 19px;
    box-shadow: 0 4px 14px rgba(16,58,60,0.04);
}

[data-testid="stMetricLabel"] {
    color: #64817C !important;
}

[data-testid="stMetricValue"] {
    color: #16796E !important;
    font-weight: 750;
}

/* PANELS */

.panel {
    background: #F0F9F5;
    border: 1px solid #C8E5D9;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 14px;
    box-shadow: 0 5px 18px rgba(16,58,60,0.04);
}

.panel-title {
    color: #183E40;
    font-size: 16px;
    font-weight: 750;
    margin-bottom: 8px;
}

.panel-description {
    color: #64817C;
    font-size: 13px;
    line-height: 1.8;
}

/* STREAMLIT BORDERED CONTAINERS */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #F0F9F5;
    border: 1px solid #C8E5D9 !important;
    border-radius: 16px !important;
    box-shadow: 0 5px 18px rgba(16,58,60,0.04);
}

[data-testid="stVerticalBlockBorderWrapper"] p {
    color: #527872 !important;
    font-size: 14px;
    line-height: 1.8;
}

[data-testid="stVerticalBlockBorderWrapper"] h3,
[data-testid="stVerticalBlockBorderWrapper"] h4 {
    color: #183E40 !important;
    font-weight: 750 !important;
}

/* SEGMENT CARDS */

.segment-card {
    background: #F0F9F5;
    border: 1px solid #C8E5D9;
    border-radius: 15px;
    padding: 20px;
    min-height: 155px;
    margin-bottom: 12px;
    box-shadow: 0 5px 18px rgba(16,58,60,0.04);
}

.segment-number {
    color: #239782;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-bottom: 10px;
}

.segment-name {
    color: #183E40;
    font-size: 16px;
    font-weight: 750;
    margin-bottom: 9px;
}

.segment-description {
    color: #64817C;
    font-size: 12px;
    line-height: 1.7;
}

/* PREDICTION RESULT */

.result-card {
    background: linear-gradient(
        120deg,
        #D0EEE2,
        #EAF8F1
    );
    border: 1px solid #A8DCC7;
    border-left: 5px solid #269782;
    padding: 25px;
    border-radius: 14px;
    margin: 20px 0;
}

.result-label {
    color: #438477;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.result-title {
    color: #155E55;
    font-size: 25px;
    font-weight: 750;
    margin-top: 8px;
}

/* NOTICE BAR */

.notice {
    background: #F0F9F5;
    border: 1px solid #C8E5D9;
    border-left: 5px solid #239782;
    border-radius: 13px;
    padding: 18px 22px;
    margin-top: 18px;
    color: #285B55;
    font-size: 15px;
    font-weight: 600;
    line-height: 1.7;
    box-shadow: 0 4px 14px rgba(16,58,60,0.04);
}

.notice p {
    color: #285B55 !important;
    margin: 0 !important;
}

/* BUTTONS */

.stButton > button,
.stFormSubmitButton > button {
    background: #177D70;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 44px;
    font-weight: 700;
    transition: all 0.2s ease-in-out;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #105F58;
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 5px 14px rgba(23,125,112,0.18);
}

/* INPUTS */

[data-testid="stSelectbox"] label,
[data-testid="stNumberInput"] label {
    color: #285B55 !important;
    font-weight: 650;
}

/* DATAFRAMES */

[data-testid="stDataFrame"] {
    border: 1px solid #C8E5D9;
    border-radius: 12px;
    overflow: hidden;
}

/* DIVIDERS */

hr {
    border-color: #C8E5D9;
}

/* ALERTS */

[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 6. REUSABLE FUNCTIONS
# =====================================================

def render_html(html):
    """
    Remove Python indentation before rendering HTML.
    This prevents HTML from appearing as a black code block.
    """
    st.markdown(
        dedent(html).strip(),
        unsafe_allow_html=True
    )


def show_hero(eyebrow, heading, subtitle):

    render_html(f"""
    <div class="hero">
        <div class="eyebrow">{eyebrow}</div>
        <h1>{heading}</h1>
        <p>{subtitle}</p>
    </div>
    """)


def show_segment_card(cluster):

    render_html(f"""
    <div class="segment-card">
        <div class="segment-number">
            CUSTOMER GROUP 0{cluster + 1}
        </div>
        <div class="segment-name">
            {segments[cluster]}
        </div>
        <div class="segment-description">
            {descriptions[cluster]}
        </div>
    </div>
    """)


# =====================================================
# 7. CUSTOMER PREDICTION FUNCTION
# =====================================================

def predict_customer(customer):

    encoded = pd.DataFrame(
        0.0,
        index=[0],
        columns=feature_columns
    )

    numerical = [
        "Age",
        "Work_Experience",
        "Family_Size"
    ]

    for column in numerical:

        if column not in encoded.columns:
            raise ValueError(f"Missing feature: {column}")

        encoded.at[0, column] = float(customer[column])

    for feature, mapping in CATEGORICAL_FEATURES.items():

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

    scaled = scaler.transform(encoded)

    probabilities = gmm.predict_proba(scaled)[0]

    cluster = int(probabilities.argmax())

    return cluster, probabilities


# =====================================================
# 8. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    render_html("""
    <div style="padding:18px 5px 25px 5px;">
        <div style="font-size:25px;font-weight:850;color:white;">
            ◈ CUSTOMER IQ
        </div>
        <div style="color:#A5D9C9;font-size:10px;
        letter-spacing:2px;margin-top:6px;">
            CUSTOMER INTELLIGENCE
        </div>
    </div>
    """)

    render_html("""
    <div style="color:#9ACDBD;font-size:10px;
    letter-spacing:1.5px;margin-bottom:10px;">
        MAIN MENU
    </div>
    """)

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Customer Prediction",
            "Segment Explorer",
            "Model Details",
            "Model Performance",
            "Dataset Explorer",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    render_html("""
    <div style="background:#194D4D;padding:16px;border-radius:12px;">
        <div style="font-size:10px;color:#A5D9C9;letter-spacing:1px;">
            MODEL STATUS
        </div>
        <div style="font-size:15px;font-weight:700;color:white;margin-top:9px;">
            ● GMM Model Active
        </div>
        <div style="font-size:11px;color:#C2DED6;margin-top:5px;">
            Six customer components
        </div>
    </div>
    """)

    render_html("""
    <div style="margin-top:30px;color:#9ACDBD;
    font-size:10px;letter-spacing:1px;">
        UNSUPERVISED MACHINE LEARNING
    </div>
    """)


# =====================================================
# 9. DASHBOARD
# =====================================================

if page == "Dashboard":

    show_hero(
        "CUSTOMER INTELLIGENCE PLATFORM",
        "Customer Analytics Dashboard",
        "Understand customer behaviour, discover patterns "
        "and explore meaningful customer segments."
    )

    # Dashboard metrics

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Total Customers", "8,068")
    c2.metric("Customer Segments", "06")
    c3.metric("Original Features", "09")
    c4.metric("Encoded Features", len(feature_columns))
    c5.metric("ML Algorithm", "GMM")

    st.write("")

    # Distribution and model overview

    left, right = st.columns([1.5, 1])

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
            color="#239782"
        )

        st.caption(
            "Number of customers assigned to each final cluster."
        )

    with right:

        st.markdown("### Model Overview")

        with st.container(border=True):

            st.markdown("#### Gaussian Mixture Model")

            st.write(
                "GMM is an unsupervised learning algorithm "
                "that identifies customer groups using "
                "probability distributions."
            )

        st.metric(
            "Model Components",
            gmm.n_components
        )

        st.metric(
            "Model Convergence",
            "Successful" if gmm.converged_ else "Not converged"
        )

    st.divider()

    # Customer segment cards

    st.markdown("### Explore Customer Groups")

    for start in [0, 3]:

        cols = st.columns(3)

        for i, col in enumerate(cols):

            with col:
                show_segment_card(start + i)

    # Readable dashboard notice

    render_html("""
    <div class="notice">
        Use Customer Prediction in the sidebar to enter a new customer
        and identify their most likely segment.
    </div>
    """)


# =====================================================
# 10. CUSTOMER PREDICTION
# =====================================================

elif page == "Customer Prediction":

    show_hero(
        "INTELLIGENT CUSTOMER SEGMENTATION",
        "Predict Customer Segment",
        "Enter customer details to discover which customer group "
        "the trained model assigns."
    )

    st.markdown("### Enter Customer Information")

    st.caption(
        "Complete all fields to generate a customer prediction."
    )

    with st.form("customer_prediction_form"):

        left, right = st.columns(2)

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
                18,
                100,
                25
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
                "Work Experience",
                0.0,
                50.0,
                2.0,
                step=1.0
            )

            spending = st.selectbox(
                "Spending Score",
                ["Average", "High", "Low"]
            )

            family = st.number_input(
                "Family Size",
                1,
                15,
                3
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
            "Generate Customer Prediction",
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

            probability = probabilities[cluster] * 100

            st.divider()

            render_html(f"""
            <div class="result-card">
                <div class="result-label">
                    PREDICTED CUSTOMER SEGMENT
                </div>
                <div class="result-title">
                    {segments[cluster]}
                </div>
                <p style="color:#47786C;">
                    Assigned to Customer Cluster {cluster}
                </p>
            </div>
            """)

            a, b = st.columns(2)

            a.metric(
                "Assigned Cluster",
                cluster
            )

            b.metric(
                "Posterior Probability",
                f"{probability:.2f}%"
            )

            st.markdown("### Customer Profile")

            st.dataframe(
                pd.DataFrame([customer]),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Cluster Probability Distribution")

            probability_df = pd.DataFrame({
                "Cluster": [
                    f"Cluster {i}" for i in range(6)
                ],
                "Probability (%)": probabilities * 100
            })

            st.bar_chart(
                probability_df.set_index("Cluster"),
                color="#239782"
            )

            st.success(descriptions[cluster])

            st.caption(
                "Posterior probability is the model's estimated "
                "membership probability. It is not prediction accuracy."
            )

        except Exception as e:

            st.error(f"Prediction error: {e}")


# =====================================================
# 11. SEGMENT EXPLORER
# =====================================================

elif page == "Segment Explorer":

    show_hero(
        "CUSTOMER GROUP ANALYSIS",
        "Explore Customer Segments",
        "Compare the demographic and spending characteristics "
        "of the six customer groups."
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
        color=["#368BA6", "#32A889", "#75B9A5"]
    )

    st.divider()

    st.markdown("### Explore Individual Segment")

    selected = st.selectbox(
        "Select a customer group",
        range(6),
        format_func=lambda x: (
            f"Cluster {x} — {segments[x]}"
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


# =====================================================
# 12. MODEL DETAILS
# =====================================================

elif page == "Model Details":

    show_hero(
        "MACHINE LEARNING MODEL",
        "Model Details",
        "Technical information about the trained "
        "customer segmentation model."
    )

    a, b, c = st.columns(3)

    a.metric("Algorithm", "GMM")
    b.metric("Components", gmm.n_components)
    c.metric("Encoded Features", len(feature_columns))

    st.divider()

    st.markdown("### What is Gaussian Mixture Model?")

    with st.container(border=True):

        st.markdown("#### Gaussian Mixture Model (GMM)")

        st.write(
            "GMM is an unsupervised machine learning algorithm. "
            "It assumes that data is generated from a mixture "
            "of several Gaussian distributions."
        )

        st.write(
            "It estimates the probability that each customer "
            "belongs to each cluster and assigns the customer "
            "to the most likely cluster."
        )

    st.markdown("### Model Configuration")

    configuration = pd.DataFrame({
        "Parameter": [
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
            gmm.converged_,
            len(feature_columns),
            "StandardScaler"
        ]
    })

    st.dataframe(
        configuration,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Features Used by the Model")

    st.write(feature_columns)


# =====================================================
# 13. MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    show_hero(
        "MODEL EVALUATION",
        "Model Performance",
        "Review the clustering evaluation and understand "
        "how the final number of groups was selected."
    )

    st.markdown("### GMM Evaluation")

    a, b, c = st.columns(3)

    a.metric("Selected Clusters", "6")
    b.metric("Silhouette Score", "0.1731")

    c.metric(
        "Convergence",
        "Successful" if gmm.converged_ else "Not converged"
    )

    st.divider()

    st.markdown("### Silhouette Score Comparison")

    silhouette_df = pd.DataFrame({
        "Number of Clusters": [
            "2 Clusters",
            "3 Clusters",
            "4 Clusters",
            "5 Clusters",
            "6 Clusters"
        ],
        "Silhouette Score": [
            0.2327,
            0.1109,
            0.1421,
            0.1584,
            0.1731
        ]
    })

    st.bar_chart(
        silhouette_df.set_index("Number of Clusters"),
        color="#239782"
    )

    st.dataframe(
        silhouette_df,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Two clusters achieved the highest silhouette score, "
        "but produced a highly imbalanced grouping. Six clusters "
        "were selected as a practical choice for more detailed "
        "customer segmentation. The relatively low silhouette "
        "score indicates that some customer groups overlap."
    )

    st.markdown("### Understanding the Evaluation")

    st.markdown("""
    - **Silhouette Score:** Measures how well-separated clusters are.
    - **GMM Convergence:** Indicates whether the model fitting process converged.
    - **Cluster Balance:** Helps understand the distribution of customers.
    """)


# =====================================================
# 14. DATASET EXPLORER
# =====================================================

elif page == "Dataset Explorer":

    show_hero(
        "DATASET INFORMATION",
        "Explore the Customer Dataset",
        "Understand the dataset structure, features and "
        "preprocessing performed before model training."
    )

    a, b, c = st.columns(3)

    a.metric("Total Records", "8,068")
    b.metric("Original Columns", "11")
    c.metric("Encoded Features", len(feature_columns))

    st.divider()

    st.markdown("### Dataset Features")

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

    st.dataframe(
        feature_info,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("### Missing Values Before Preprocessing")

    missing_df = pd.DataFrame({
        "Feature": [
            "Ever_Married",
            "Graduated",
            "Profession",
            "Work_Experience",
            "Family_Size",
            "Var_1"
        ],
        "Missing Values": [
            140,
            78,
            124,
            829,
            335,
            76
        ]
    })

    st.bar_chart(
        missing_df.set_index("Feature"),
        color="#239782"
    )

    st.dataframe(
        missing_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("### Preprocessing Summary")

    preprocessing = [
        "Removed the ID column because it does not describe customer behaviour.",
        "Removed the Segmentation target label for unsupervised learning.",
        "Filled missing numerical values using median imputation.",
        "Filled missing categorical values using mode imputation.",
        "Applied one-hot encoding to categorical features.",
        "Applied StandardScaler to model inputs."
    ]

    with st.container(border=True):

        for i, step in enumerate(preprocessing, 1):

            st.markdown(
                f"**{i}.** {step}"
            )

    # Dataset preview if Train.csv exists

    csv_paths = [
        BASE_DIR / "Train.csv",
        BASE_DIR / "data" / "Train.csv"
    ]

    available_csv = next(
        (path for path in csv_paths if path.exists()),
        None
    )

    if available_csv:

        st.divider()

        st.markdown("### Dataset Preview")

        try:

            dataset = pd.read_csv(available_csv)

            st.dataframe(
                dataset.head(20),
                use_container_width=True,
                hide_index=True
            )

        except Exception as e:

            st.warning(f"Could not read dataset: {e}")

    else:

        st.info(
            "Place Train.csv in your project folder "
            "to enable dataset preview."
        )


# =====================================================
# 15. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    show_hero(
        "PROJECT INFORMATION",
        "About Customer IQ",
        "An unsupervised machine learning application "
        "for understanding customer behaviour."
    )

    # Project overview

    st.markdown("### Project Overview")

    with st.container(border=True):

        st.markdown("#### Customer Segmentation System")

        st.write(
            "Customer IQ is an unsupervised machine learning project "
            "designed to analyze customer demographics and spending behaviour."
        )

        st.write(
            "The project uses K-Means, Hierarchical Clustering, DBSCAN "
            "and Gaussian Mixture Model (GMM) to identify customer patterns."
        )

        st.write(
            "After comparing the clustering results, GMM was selected "
            "to create six customer segments."
        )

        st.write(
            "Users can explore customer groups, analyze their "
            "characteristics and predict the segment of a new customer."
        )

    st.divider()

    # Machine learning workflow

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

            st.markdown(
                f"**{i:02d}.** {step}"
            )

    st.divider()

    # Technologies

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

    # Footer

    render_html("""
    <div style="
        text-align:center;
        color:#64817C;
        font-size:12px;
        padding:20px;
        letter-spacing:1px;
    ">
        CUSTOMER IQ · CUSTOMER SEGMENTATION PROJECT
    </div>
    """)
