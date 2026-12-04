from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / 'best_breast_cancer_model.joblib'
DATA_PATH = PROJECT_DIR / 'data (2).csv'

def get_prediction_probabilities(model, input_df):
    try:
        return model.predict_proba(input_df)[0]
    except AttributeError:
        if hasattr(model, 'decision_function'):
            score = float(model.decision_function(input_df)[0])
            positive_prob = 1 / (1 + np.exp(-score))
            return np.array([1 - positive_prob, positive_prob], dtype=float)
        return np.array([0.5, 0.5], dtype=float)


st.set_page_config(page_title='Breast Cancer Predictor', page_icon='🧪', layout='wide')
st.title('Breast Cancer Cell Classifier')
st.write('Adjust the feature values below to see how the model classifies the sample as benign or malignant.')

if not MODEL_PATH.exists():
    st.error('The trained model file was not found. Please run breast_cancer_model.py first.')
    st.stop()

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)

target_column = 'diagnosis'
feature_columns = [col for col in df.columns if col not in {'id', target_column}]
df[feature_columns] = df[feature_columns].apply(pd.to_numeric, errors='coerce')

selected_features = [
    'radius_mean',
    'texture_mean',
    'perimeter_mean',
    'area_mean',
    'smoothness_mean',
    'compactness_mean',
    'concavity_mean',
    'symmetry_mean',
]

median_values = df[feature_columns].median()
class_profiles = df.assign(target=df[target_column].map({'M': 1, 'B': 0})).groupby('target')[selected_features].median()

st.sidebar.header('Input Controls')
sample_id = st.sidebar.selectbox('Load example sample', options=[None] + list(df['id']))

if sample_id is not None:
    sample_row = df.loc[df['id'] == sample_id].iloc[0]
    initial_values = {feature: float(sample_row[feature]) for feature in selected_features}
else:
    initial_values = {feature: float(median_values[feature]) for feature in selected_features}

inputs = {}
for feature in selected_features:
    min_value = float(df[feature].min())
    max_value = float(df[feature].max())
    value = initial_values.get(feature, float(median_values[feature]))
    inputs[feature] = st.sidebar.slider(
        feature,
        min_value=min_value,
        max_value=max_value,
        value=value,
        step=0.01,
    )

feature_row = {
    feature: float(inputs[feature]) if feature in inputs else float(median_values[feature])
    for feature in feature_columns
}

input_df = pd.DataFrame([feature_row])
prediction = int(model.predict(input_df)[0])
probabilities = get_prediction_probabilities(model, input_df)

label = 'malignant' if prediction == 1 else 'benign'
confidence = float(max(probabilities))
class_names = ['benign', 'malignant']
probability_values = {name: float(probabilities[index]) for index, name in enumerate(class_names)}

st.subheader('Prediction')
col1, col2 = st.columns([1, 1])
with col1:
    st.metric('Prediction', label.upper(), delta=f'Confidence: {confidence:.2%}')
with col2:
    st.metric('Probability', f"{probability_values[label]:.2%}", delta=f'Benign: {probability_values["benign"]:.2%}')

st.subheader('Radar chart')
current_profile = [inputs[feature] for feature in selected_features]
benign_profile = [float(class_profiles.loc[0, feature]) for feature in selected_features]
malignant_profile = [float(class_profiles.loc[1, feature]) for feature in selected_features]

fig = go.Figure()
fig.add_trace(go.Scatterpolar(r=current_profile + [current_profile[0]], theta=selected_features + [selected_features[0]], fill='toself', name='Current input'))
fig.add_trace(go.Scatterpolar(r=benign_profile + [benign_profile[0]], theta=selected_features + [selected_features[0]], fill='toself', name='Typical benign'))
fig.add_trace(go.Scatterpolar(r=malignant_profile + [malignant_profile[0]], theta=selected_features + [selected_features[0]], fill='toself', name='Typical malignant'))
fig.update_layout(polar=dict(radialaxis=dict(visible=True)), showlegend=True)
st.plotly_chart(fig, use_container_width=True)

st.subheader('How to interpret this')
st.info('The radar chart compares your current input profile with typical benign and malignant profiles. A profile that moves closer to the malignant shape usually increases the chance of a malignant prediction.')
