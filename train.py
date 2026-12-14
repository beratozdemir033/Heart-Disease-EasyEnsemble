"""Heart Disease sınıflandırması: sade EasyEnsemble örneği."""
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.ensemble import EasyEnsembleClassifier
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path(__file__).resolve().parent / "heart_disease.csv"
TARGET = "Heart Disease Status"
RANDOM_STATE = 42

# "None" yazısı kategoridir; yalnızca boş hücreler eksik sayılır.
data = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])
X = data.drop(columns=[TARGET])
y = (data[TARGET] == "Yes").astype(int)  # Yes=1, No=0

# Sınıf oranını koruyarak %80 eğitim, %20 test ayır.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)

# Sütun türlerini eğitim verisinden bul.
numeric_columns = X_train.select_dtypes(include=np.number).columns.tolist()
categorical_columns = [column for column in X_train.columns
                       if column not in numeric_columns]

# Eksik değer doldurma ve kodlama sadece modelin eğitim adımında fit edilir.
preprocessing = ColumnTransformer([
    ("sayisal", SimpleImputer(strategy="median"), numeric_columns),
    ("kategorik", Pipeline([
        ("eksik", SimpleImputer(strategy="most_frequent")),
        ("kodlama", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_columns)
])

# Model ayarlarını tek bir sözlükte tut.
model_params = {
    "n_estimators": 10,
    "sampling_strategy": "auto",
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}

# Ön işleme ve model tek akışta; model yalnızca eğitim verisinde öğrenir.
model = Pipeline([
    ("on_isleme", preprocessing),
    ("siniflandirici", EasyEnsembleClassifier(**model_params))
])
model.fit(X_train, y_train)

# Varsayılan 0.50 eşiği ile Yes olasılığını sınıfa çevir.
yes_probabilities = model.predict_proba(X_test)[:, 1]
predictions = (yes_probabilities >= 0.50).astype(int)

# Öğretmenin istediği metrikleri ayrı değişkenlerde hesapla.
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)

# Metrikleri tek sözlükte sakla.
metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1
}

print("Model parametreleri:", model_params)
print("Test metrikleri (karar eşiği 0.50):")
for name, value in metrics.items():
    print(f"{name}: {value:.4f}")
