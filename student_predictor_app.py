import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import streamlit as st
from sklearn.linear_model import LogisticRegression

# Configure the page
st.set_page_config(
    page_title="Student Performance Predictor", 
    page_icon=":dart:", 
    layout="centered",)

# Add custom css to the app
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F28C28;
        color: #333333;
        font-family: Arial, sans-serif;
        .stButton>button {
            background-color: #7393B3;
            color: #0047AB;
            border-radius: 5px;
            padding: 10px 20px;
            font-size: 16px;
            font-weight: bold;
            cursor: pointer;
        }
        
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Application title
st.markdown("<h1 style='text-align: center; color: #D22B2B;'>Student Performance Predictor</h1>", unsafe_allow_html=True)
st.write("predicting student performance using study hours and attendance")

# create a sample dataset of student performance
student_data = pd.DataFrame({
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 2, 4, 1, 9, 2, 8, 3, 9],
    "attendance": [40, 50, 55, 65, 90, 75, 60, 70, 45, 35, 95, 45, 80, 45, 75, 90],
    "result": ["fail", "fail", "fail", "pass", "pass", "pass", "fail", "pass", "fail", "fail", "pass", "fail", "pass", "fail", "pass", "pass"]
})
print(student_data)

# separate the features and target variable.
x = student_data[["study_hours", "attendance"]]
y = student_data["result"]

# split the dataset into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# train the model using Decision Tree Classifier
model = DecisionTreeClassifier()
model.fit(x_train, y_train)

# evaluate the model
predictions = model.predict(x_test)
accuracy = accuracy_score(y_test, predictions)
st.write(f"Model Accuracy: {accuracy:.2f}")

# Create slider for user to enter study hours and attendance
st.subheader("Enter Student Details")
study_hours = st.slider("Study Hours", 0, 10, 5)
attendance = st.slider("Attendance", 0, 100, 50)

# Make prediction based on user input
if st.button("Predict Performance"):
    student = pd.DataFrame({
        "study_hours": [study_hours],
        "attendance": [attendance]})
    prediction = model.predict(student)
    st.write(f"The predicted performance is: {prediction[0]}")
st.caption("Note: This is a simple model and may not be accurate for all cases. Please use it for educational purposes only.")

