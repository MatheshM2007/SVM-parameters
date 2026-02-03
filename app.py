import streamlit as st
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# App title
st.title("SVM on Digits Dataset")

# Load dataset
digits = load_digits()
X = digits.data
y = digits.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Sidebar inputs
st.sidebar.header("SVM Parameters")

C_value = st.sidebar.selectbox("Regularization (C)", [0.1, 1, 10])
gamma_value = st.sidebar.selectbox("Gamma", ["scale", 0.01, 1, 10])
kernel_value = st.sidebar.selectbox("Kernel", ["linear", "rbf", "poly"])

# Train model
model = SVC(C=C_value, gamma=gamma_value, kernel=kernel_value)
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)

# Display result
st.subheader("Model Result")
st.write("Regularization (C):", C_value)
st.write("Gamma:", gamma_value)
st.write("Kernel:", kernel_value)
st.write("Accuracy:", accuracy)
