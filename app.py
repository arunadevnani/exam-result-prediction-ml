import streamlit as st
import pandas as pd 
from sklearn.linear_model import LogisticRegression

st.title("Exam Result Prediction App")

# Read CSV
df = pd.read_csv("student_data.csv")

st.subheader("Student Exam Dataset")
st.dataframe(df)

# model
model = LogisticRegression()
X = df[["StudyHours", "Attendance", "InternalMarks"]]
Y = df["Result"]

model.fit(X,Y)

# Input
study_hours = st.number_input("Study Hours per day:", 0, 12)
attendance = st.number_input("Attendance (%):", 0, 100)
internal_marks = st.number_input("Internal Marks:", 0, 50)


# prediction
pred = model.predict([[study_hours, attendance, internal_marks]])

st.write("Study Hours:", study_hours)
st.write("Attendance:", attendance)
st.write("Internal Marks:", internal_marks)

st.write("Exam Result:", "Pass ✅" if pred[0] == 1 else "Fail ❌")
