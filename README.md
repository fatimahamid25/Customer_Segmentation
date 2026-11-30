# Customer Segmentation
### Unsupervised Machine Learning | Python | Streamlit

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Unsupervised-purple" />
  <img src="https://img.shields.io/badge/Scikit--learn-Modeling-orange?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit&logoColor=white" />
</p>

<p align="center">
  <b>Discovering meaningful customer groups through data-driven clustering.</b>
</p>

---

## Overview

Customer Segmentation is an end-to-end unsupervised machine learning project developed to identify distinct customer groups based on demographic and behavioral characteristics.

The project explores multiple clustering algorithms, compares their performance using clustering evaluation metrics, and applies dimensionality reduction to visualize customer segments.

An interactive Streamlit application is also included to present the project through a user-friendly interface.

The primary objective is to understand customer patterns and demonstrate how unsupervised learning can support customer analysis and segmentation.

## Project Objectives

- Explore and understand customer data through Exploratory Data Analysis (EDA).
- Prepare numerical and categorical features for machine learning.
- Apply multiple unsupervised clustering algorithms.
- Determine suitable cluster configurations.
- Compare clustering performance using evaluation metrics.
- Visualize clusters using Principal Component Analysis (PCA).
- Analyze customer characteristics within the generated clusters.
- Integrate the trained model into a Streamlit application.

## Dataset

**Dataset:** Customer Segmentation

**Source:** [Kaggle – Customer Segmentation](https://www.kaggle.com/datasets/vetrirah/customer)

| Dataset Information | Value |
|---|---:|
| Total records | 8,068 |
| Original columns | 11 |
| Encoded features | 22 |
| Learning type | Unsupervised |

The dataset contains customer attributes such as age, gender, profession, marital status, spending score, work experience, and family size.

The original `ID` and `Segmentation` columns are excluded from the clustering input to prevent identifiers and existing labels from influencing the unsupervised learning process.

## Tech Stack

| Category | Tools |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Web Application | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |

## Machine Learning Methodology

The project follows a structured machine learning workflow.

### 1. Data Preprocessing

The dataset is inspected and prepared before applying clustering algorithms.

- Dataset inspection and data type analysis
- Handling missing values
- Removing unnecessary features
- Separating original segmentation labels
- Encoding categorical variables using One-Hot Encoding
- Feature scaling using `StandardScaler`

The encoded dataset contains 22 features, which are scaled before clustering.

### 2. Clustering Algorithms

#### K-Means Clustering

K-Means partitions customers into a predefined number of clusters by minimizing the within-cluster sum of squares.

The Elbow Method and Silhouette Score are used to investigate suitable cluster counts.

#### Agglomerative Hierarchical Clustering

Agglomerative clustering builds a hierarchy of customer groups by repeatedly merging clusters.

It is implemented to compare hierarchical clustering results with K-Means.

#### DBSCAN

DBSCAN identifies dense regions in the feature space and separates points that do not belong to sufficiently dense regions as noise.

It is explored using parameters such as `eps` and `min_samples`.

#### Gaussian Mixture Model (GMM)

GMM models the data as a mixture of Gaussian distributions and assigns customers to clusters based on estimated probabilities.

Different component counts are explored, and the final saved GMM model uses **6 components**.

## Model Evaluation

Clustering performance is explored using the following techniques:

| Method | Purpose |
|---|---|
| Elbow Method | Examines WCSS to help select a suitable number of clusters |
| Silhouette Score | Measures cluster separation and cohesion |
| PCA | Reduces feature dimensions for 2D visualization |
| Cluster Profiling | Examines characteristics of customers in each cluster |

The Silhouette Score is used to compare clustering configurations. A higher score generally indicates better-defined clusters, although the best model should also be considered in terms of interpretability and the resulting customer groups.

## Dimensionality Reduction & Visualization

Principal Component Analysis (PCA) is applied to the scaled feature matrix to transform the high-dimensional customer data into two principal components.

The resulting 2D representation is used to visualize cluster assignments from different algorithms.

The project includes visual analysis of:

- Customer distributions
- Cluster assignments
- K-Means cluster visualization
- Hierarchical clustering visualization
- DBSCAN clustering visualization
- GMM cluster analysis
- Customer characteristics across clusters

## Final Model

The final saved clustering model is a **Gaussian Mixture Model with 6 components**.

The model and preprocessing artifacts are saved using Joblib for use in the Streamlit application.

| Artifact | Description |
|---|---|
| `customer_gmm_model.pkl` | Trained GMM clustering model |
| `customer_scaler.pkl` | Fitted feature scaler |
| `feature_columns.pkl` | Encoded feature column names |

The saved scaler and feature columns help maintain consistent preprocessing when preparing new customer records for model inference.

## Streamlit Application

The project includes a Streamlit-based application that provides an interactive interface for exploring the customer segmentation system.

The application presents dataset information, preprocessing details, clustering methodology, and model-related information through a dashboard.

### Run the Application

```bash
streamlit run streamlit_app.py
```

## Project Structure

```text
Customer_Segmentation/
│
├── src/
│
├── app.py
├── streamlit_app.py
│
├── Customer_segmentation.ipynb
│
├── customer_gmm_model.pkl
├── customer_scaler.pkl
├── feature_columns.pkl
│
├── requirements.txt
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

## Installation & Setup

### Prerequisites

- Python 3.11 or compatible Python version
- Git
- pip

### 1. Clone the repository

```bash
git clone https://github.com/fatimahamid25/Customer_Segmentation.git
```

### 2. Navigate to the project directory

```bash
cd Customer_Segmentation
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the application

```bash
streamlit run streamlit_app.py
```

The application will be available locally in your browser.

## Key Learnings

Through this project, the following concepts were explored and implemented:

- Unsupervised machine learning
- Feature engineering and preprocessing
- One-Hot Encoding
- Feature scaling
- K-Means clustering
- Hierarchical clustering
- Density-based clustering
- Gaussian Mixture Models
- Clustering evaluation
- PCA and dimensionality reduction
- Model persistence and deployment with Streamlit

## Future Enhancements

- Improve cluster interpretation with detailed customer personas.
- Explore additional clustering algorithms and parameter optimization.
- Add interactive cluster exploration and customer profile visualizations.
- Enhance the dashboard with more business-oriented insights.
- Improve the deployment workflow and application accessibility.

## Author

**Fatima Hamid**

AI/ML Student | Python Developer

[GitHub Profile](https://github.com/fatimahamid25)

---

<p align="center">
  <i>Developed as a practical implementation of unsupervised machine learning and customer segmentation.</i>
</p>