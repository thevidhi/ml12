import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# 1. Load Dataset
# Replace 'data.csv' with the file given in exam.
# Replace column names with actual dataset columns.
df = pd.read_csv("data1.csv")   # example columns: YearsExperience, Salary

# 2. Preprocess
X = df[["YearsExperience"]]   # input feature(s)
y = df["Salary"]              # target column

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Evaluate Model
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# 5. Streamlit UI
st.title("Salary Prediction App (Regression)")
st.write("Model Performance -> MSE:", round(mse, 2), " | R2 Score:", round(r2, 2))

st.subheader("Enter Input to Predict")
years_exp = st.number_input("Years of Experience", min_value=0.0, max_value=50.0, step=0.5)

if st.button("Predict Salary"):
    result = model.predict([[years_exp]])
    st.success(f"Predicted Salary: {result[0]:.2f}")



fig, ax = plt.subplots()
ax.scatter(y_test, y_pred)
ax.set_xlabel("Actual")
ax.set_ylabel("Predicted")
st.pyplot(fig)

st.line_chart(df)
