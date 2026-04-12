import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Student Social Media Analyzer", layout="wide")

st.title("📊 Student Social Media Behavior Analyzer")

# -------------------------------
# 📂 Load Dataset
# -------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("global_student_digital_behavior_data.csv")

df = load_data()

# -------------------------------
# 🎯 Target
# -------------------------------
target = "brain_rot_level"

X = df.drop(columns=[target])
y = df[target]

# -------------------------------
# 🔍 Column Types
# -------------------------------
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(exclude=['object']).columns.tolist()

# -------------------------------
# ⚙️ Preprocessing + Model
# -------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown='ignore'), categorical_cols),
        ("num", "passthrough", numerical_cols)
    ]
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

# Train model
model.fit(X, y)

# -------------------------------
# 🧾 USER INPUT UI
# -------------------------------
st.sidebar.header("📝 Enter Student Details")

input_data = {}

for col in X.columns:
    if col in categorical_cols:
        input_data[col] = st.sidebar.selectbox(col, df[col].dropna().unique())
    else:
        input_data[col] = st.sidebar.number_input(col, float(df[col].min()), float(df[col].max()), float(df[col].mean()))

input_df = pd.DataFrame([input_data])

# -------------------------------
# 🔮 Prediction
# -------------------------------
if st.button("Predict Brain Rot Level"):
    prediction = model.predict(input_df)[0]

    st.subheader("🧠 Prediction Result")
    st.success(f"Predicted Brain Rot Level: {prediction}")

# -------------------------------
# 📊 Optional: Show Data
# -------------------------------
if st.checkbox("Show Dataset"):
    st.write(df.head())