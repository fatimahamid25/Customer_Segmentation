
import pandas as pd
import joblib

# Load saved files
gmm = joblib.load("customer_gmm_model.pkl")
scaler = joblib.load("customer_scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

print("\n================================")
print("   CUSTOMER SEGMENTATION SYSTEM")
print("================================")

# Get customer information
gender = input("Gender (Male/Female): ").title()
married = input("Ever Married (Yes/No): ").title()
age = int(input("Age: "))
graduated = input("Graduated (Yes/No): ").title()
profession = input("Profession: ").title()
experience = float(input("Work Experience: "))
spending = input("Spending Score (Low/Average/High): ").title()
family = int(input("Family Size: "))
var1 = input("Var_1 (Cat_1 to Cat_7): ").title()

# Create customer dataframe
customer = pd.DataFrame([{
    "Gender": gender,
    "Ever_Married": married,
    "Age": age,
    "Graduated": graduated,
    "Profession": profession,
    "Work_Experience": experience,
    "Spending_Score": spending,
    "Family_Size": family,
    "Var_1": var1
}])

# Encode customer data
customer_encoded = pd.get_dummies(customer)

# Match training columns
customer_encoded = customer_encoded.reindex(
    columns=feature_columns,
    fill_value=0
)

# Scale customer data
customer_scaled = scaler.transform(customer_encoded)

# Predict cluster
cluster = gmm.predict(customer_scaled)[0]

# Segment names
segments = {
    0: "Mature, Budget-Conscious Customers",
    1: "Older, High-Value Customers",
    2: "Younger, Low-Spending Customers",
    3: "Middle-Aged, Moderate Spenders",
    4: "Young, Low-Spending Customers",
    5: "Older, Premium-Spending Customers"
}

print("\n================================")
print("       PREDICTION RESULT")
print("================================")
print("Customer Cluster:", cluster)
print("Customer Segment:", segments[cluster])
print("================================")
