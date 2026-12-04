import joblib
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


DATA_PATH = Path(__file__).resolve().parent / 'data (2).csv'
df = pd.read_csv(DATA_PATH)

TARGET_COLUMN = 'diagnosis'
FEATURE_COLUMNS = [col for col in df.columns if col not in {'id', TARGET_COLUMN}]

# Convert feature columns to numeric values and coerce any non-numeric entries to NaN.
df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors='coerce')

X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN].map({'M': 1, 'B': 0}).rename('target')

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

models = {
    'logistic_regression': Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42)),
    ]),
    'random_forest': Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('classifier', RandomForestClassifier(n_estimators=200, random_state=42)),
    ]),
    'support_vector_machine': Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', SVC(kernel='rbf', probability=True, random_state=42)),
    ]),
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    report = classification_report(y_test, predictions, target_names=['benign', 'malignant'], zero_division=0)

    results.append((name, accuracy, model, cm, report))
    print(f'\n{name}:')
    print(f'Accuracy: {accuracy:.4f}')
    print('Confusion Matrix:')
    print(cm)
    print('Classification Report:')
    print(report)

best_name, best_accuracy, best_model, _, _ = max(results, key=lambda item: item[1])

output_dir = Path(__file__).resolve().parent
model_path = output_dir / 'best_breast_cancer_model.joblib'
joblib.dump(best_model, model_path)

print(f'\nBest model: {best_name} with accuracy {best_accuracy:.4f}')
print(f'Saved model to: {model_path}')

# Example prediction using the saved model on the first test sample.
example_features = X_test.iloc[[0]].copy()
example_pred = best_model.predict(example_features)[0]
example_label = 'malignant' if example_pred == 1 else 'benign'
print(f'Example prediction for the first test sample: {example_label}')
