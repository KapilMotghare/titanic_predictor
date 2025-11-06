import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model and scaler
model = joblib.load('titanic_model.pkl')
try:
    scaler = joblib.load('scaler.pkl')
except:
    scaler = None

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")
st.title("🚢 Titanic Survival Prediction App")
st.write("Enter passenger details below to predict whether they survived or not:")

# Input fields
pclass = st.selectbox("Passenger Class (1 = First, 2 = Second, 3 = Third)", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=0, max_value=100, value=25)
sibsp = st.number_input("Number of Siblings/Spouses Aboard (SibSp)", min_value=0, max_value=10, value=0)
parch = st.number_input("Number of Parents/Children Aboard (Parch)", min_value=0, max_value=10, value=0)
fare = st.number_input("Fare", min_value=0.0, max_value=600.0, value=32.2)
embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])
title = st.selectbox("Title", ["Mr", "Miss", "Mrs", "Master", "Rare"])

# Preprocess like training
sex = 1 if sex == "female" else 0
embarked_map = {"S": 0, "C": 1, "Q": 2}
embarked = embarked_map[embarked]

# Family features
family_size = sibsp + parch + 1
is_alone = 1 if family_size == 1 else 0

# One-hot encode titles (ensure exact alignment with training)
all_title_cols = [
    'Title_Master', 'Title_Miss', 'Title_Mr', 'Title_Mrs',
    'Title_Rare', 'Title_the Countess'
]

# Initialize all title columns to 0
title_data = {col: [0] for col in all_title_cols}

# Set the selected title to 1 (if exists)
selected_col = f"Title_{title}"
if selected_col in title_data:
    title_data[selected_col] = [1]

# Build full feature dictionary
data = {
    "Pclass": [pclass],
    "Sex": [sex],
    "Age": [age],
    "SibSp": [sibsp],
    "Parch": [parch],
    "Fare": [fare],
    "Embarked": [embarked],
    "FamilySize": [family_size],
    "IsAlone": [is_alone],
}
data.update(title_data)

df = pd.DataFrame(data)

# Reindex to exactly match model’s training columns
df = df.reindex(columns=model.feature_names_in_, fill_value=0)

# Apply scaler if available
if scaler is not None:
    df = pd.DataFrame(scaler.transform(df), columns=df.columns)

# Prediction
if st.button("Predict"):
    prediction = model.predict(df)
    result = "✅ Survived" if prediction[0] == 1 else "❌ Did Not Survive"
    st.subheader(f"Prediction: {result}")
