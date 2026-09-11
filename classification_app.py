import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load Dataset
# Replace 'data.csv' with the file given in exam.
# Replace column names with actual dataset columns.
df = pd.read_csv("data.csv")   # example columns: sepal_length, sepal_width, petal_length, petal_width, species

# 2. Preprocess
X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]  # input features
y = df["species"]              # target column (categorical)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train Model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 4. Evaluate Model
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

# 5. Streamlit UI
st.title("Species Prediction App (Classification)")
st.write("Model Accuracy:", round(acc, 2))

st.subheader("Enter Input to Predict")
sl = st.number_input("Sepal Length", min_value=0.0, max_value=10.0, step=0.1)
sw = st.number_input("Sepal Width", min_value=0.0, max_value=10.0, step=0.1)
pl = st.number_input("Petal Length", min_value=0.0, max_value=10.0, step=0.1)
pw = st.number_input("Petal Width", min_value=0.0, max_value=10.0, step=0.1)

if st.button("Predict Species"):
    result = model.predict([[sl, sw, pl, pw]])
    st.success(f"Predicted Species: {result[0]}")


st.bar_chart(df["species"].value_counts())
st.line_chart(df)
