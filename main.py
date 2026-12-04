import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import plotly.graph_objects as go


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / 'best_breast_cancer_model.joblib'
DATA_PATH = PROJECT_DIR / 'data (2).csv'

app = FastAPI(title='Breast Cancer Prediction API', version='1.0.0')

# Enable CORS so browser clients can call the API from other origins during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

if not MODEL_PATH.exists():
    raise FileNotFoundError('The trained model file was not found. Please run breast_cancer_model.py first.')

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

median_values = df[feature_columns].median().to_dict()


def get_prediction_probabilities(input_df):
    try:
        return model.predict_proba(input_df)[0]
    except AttributeError:
        if hasattr(model, 'decision_function'):
            score = float(model.decision_function(input_df)[0])
            positive_prob = 1 / (1 + np.exp(-score))
            return np.array([1 - positive_prob, positive_prob], dtype=float)
        return np.array([0.5, 0.5], dtype=float)


@app.get('/')
def read_root():
    return {'message': 'Breast cancer prediction API is running'}


@app.get('/features')
def list_features():
    """Return the available input features and median defaults."""
    return {
        'features': selected_features,
        'median_values': {k: float(v) for k, v in median_values.items()},
        'sample_count': int(len(df)),
    }


@app.post('/predict')
def predict(payload: dict):
    input_data = {}
    for feature in selected_features:
        value = payload.get(feature)
        if value is None:
            value = median_values.get(feature)
        input_data[feature] = float(value)

    input_df = pd.DataFrame([input_data])
    prediction = int(model.predict(input_df)[0])
    probabilities = get_prediction_probabilities(input_df)

    label = 'malignant' if prediction == 1 else 'benign'
    confidence = float(max(probabilities))
    class_names = ['benign', 'malignant']
    probability_values = {name: float(probabilities[index]) for index, name in enumerate(class_names)}

    trend_df = pd.DataFrame({
        'feature': selected_features,
        'value': [input_data[feature] for feature in selected_features],
    })

    fig = go.Figure(data=[go.Scatter(x=trend_df['feature'], y=trend_df['value'], mode='lines+markers')])
    fig.update_layout(title='Cancer Feature Trend', xaxis_title='Feature', yaxis_title='Value')
    chart_json = fig.to_json()

    return JSONResponse(content={
        'prediction': label,
        'confidence': confidence,
        'probabilities': probability_values,
        'chart': chart_json,
    })


@app.get('/predict')
def predict_get(request: Request):
    """Predict using query parameters for features. Example: /predict?radius_mean=17&texture_mean=10
    If a feature is missing it will use the median value from the dataset."""
    input_data = {}
    for feature in selected_features:
        raw = request.query_params.get(feature)
        if raw is None:
            value = median_values.get(feature)
        else:
            try:
                value = float(raw)
            except ValueError:
                value = median_values.get(feature)
        input_data[feature] = float(value)

    input_df = pd.DataFrame([input_data])
    prediction = int(model.predict(input_df)[0])
    probabilities = get_prediction_probabilities(input_df)

    label = 'malignant' if prediction == 1 else 'benign'
    confidence = float(max(probabilities))
    class_names = ['benign', 'malignant']
    probability_values = {name: float(probabilities[index]) for index, name in enumerate(class_names)}

    trend_df = pd.DataFrame({
        'feature': selected_features,
        'value': [input_data[feature] for feature in selected_features],
    })

    fig = go.Figure(data=[go.Scatter(x=trend_df['feature'], y=trend_df['value'], mode='lines+markers')])
    fig.update_layout(title='Cancer Feature Trend', xaxis_title='Feature', yaxis_title='Value')
    chart_json = fig.to_json()

    return JSONResponse(content={
        'prediction': label,
        'confidence': confidence,
        'probabilities': probability_values,
        'chart': chart_json,
        'used_inputs': input_data,
    })


if __name__ == '__main__':
    import uvicorn

    host = os.getenv('HOST', '127.0.0.1')
    port = int(os.getenv('PORT', '8001'))
    reload_enabled = os.getenv('RELOAD', '0').lower() in {'1', 'true', 'yes'}
    uvicorn.run('main:app', host=host, port=port, reload=reload_enabled)
