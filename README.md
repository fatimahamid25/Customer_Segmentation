# Customer IQ – AI-Powered Customer Segmentation

An interactive Machine Learning application that analyzes customer data, identifies hidden customer groups, and provides meaningful insights into customer behavior using unsupervised learning techniques.

## 📌 Project Overview

**Customer IQ** is a Machine Learning-based customer segmentation system designed to transform raw customer data into meaningful customer groups.

The project uses a **Gaussian Mixture Model (GMM)**, an unsupervised learning algorithm that identifies customer segments by modeling probability distributions. It helps explore customer patterns, understand behavioral differences, and support data-driven business decisions.

The application provides an interactive Streamlit dashboard where users can explore customer segments, generate predictions, visualize patterns, and evaluate model performance.

## 🎯 Project Objectives

- Analyze customer data to discover meaningful patterns.
- Identify distinct customer segments using unsupervised learning.
- Apply data preprocessing and feature encoding techniques.
- Implement Gaussian Mixture Model (GMM) for clustering.
- Visualize customer groups and their characteristics.
- Provide an interactive dashboard for exploring segmentation results.
- Evaluate model performance using relevant clustering metrics.

## 🧠 Machine Learning Approach

**Primary Algorithm: Gaussian Mixture Model (GMM)**

GMM is a probabilistic clustering algorithm that assumes data is generated from a mixture of multiple Gaussian distributions.

Unlike hard-clustering approaches, GMM assigns probabilities to data points belonging to different clusters, allowing more flexible customer segmentation.

### Techniques Used

- Data Cleaning and Preprocessing
- Exploratory Data Analysis (EDA)
- Feature Encoding
- Feature Scaling
- Unsupervised Learning
- Gaussian Mixture Model (GMM)
- Cluster Analysis
- Data Visualization
- Model Evaluation

## ✨ Key Features

- **Interactive Dashboard:** Overview of customer data and segmentation insights.
- **Customer Prediction:** Assign customer records to learned segments.
- **Segment Explorer:** Explore and analyze individual customer groups.
- **Customer Details:** Examine customer-level information.
- **Model Performance:** Review clustering performance and evaluation results.
- **Dataset Explorer:** Explore the dataset and its features.
- **Visual Analytics:** Understand customer distributions and segment patterns.

## 🛠️ Technologies & Tools

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning and preprocessing |
| Gaussian Mixture Model | Customer clustering |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Interactive web application |
| Git & GitHub | Version control and project hosting |

## 📂 Project Structure

```text
Customer-Segmentation/
│
├── streamlit_app.py       # Main Streamlit application
├── model.pkl              # Trained model (if applicable)
├── requirements.txt       # Project dependencies
├── dataset/               # Customer dataset (if included)
├── README.md              # Project documentation
└── .gitignore             # Git ignored files
```

*Adjust the structure according to the actual files in your repository.*

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Customer-Segmentation.git
```

### 2. Navigate to the Project Directory

```bash
cd Customer-Segmentation
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run streamlit_app.py
```

The application will open in your browser at:

`http://localhost:8501`

## 📊 Model Overview

The project implements Gaussian Mixture Model (GMM) to discover customer segments based on similarities in their feature distributions.

The model helps identify underlying customer patterns and provides a foundation for understanding different customer groups.

**Learning Type:** Unsupervised Learning

**Model:** Gaussian Mixture Model (GMM)

**Application:** Customer Segmentation and Behavioral Analysis

## 💡 Practical Applications

Customer segmentation can support businesses in:

- Developing targeted marketing campaigns.
- Understanding customer purchasing patterns.
- Identifying valuable customer groups.
- Improving customer engagement strategies.
- Supporting personalized business decisions.
- Optimizing customer retention strategies.

## 🚀 Future Improvements

- Integrate additional clustering algorithms for comparison.
- Introduce advanced customer behavior analytics.
- Add automated segment profiling.
- Integrate a database for storing customer records.
- Develop an AI-powered chatbot for customer insights.
- Enhance predictive analytics and reporting capabilities.

## 👩‍💻 Author

**Fatima Hamid**

Machine Learning | Python | Data Science | AI Development

GitHub: https://github.com/fat imahamid25

---

⭐ If you find this project interesting, consider giving the repository a star!

**Built with Python, Machine Learning, and Streamlit.**